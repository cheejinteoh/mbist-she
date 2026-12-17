"""(a) Uncertainty baselines: Gaussian-process regression and quantile gradient boosting vs SHE's
Mondrian conformal intervals (90% target), on the main split.
(b) Sensitivity of SHE to its design choices.
usage: python run_uncsens.py results {unc|sens}"""
import json, sys, time
import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split, GroupKFold
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel, ConstantKernel
from sklearn.ensemble import GradientBoostingRegressor
from common import *
import hybrid
from hybrid import GatedHybrid, StructuralArea

OUT, PART = sys.argv[1], sys.argv[2]
df = load_area(); idx = np.arange(len(df))
tr, te = train_test_split(idx, test_size=0.2, random_state=SEED)
dtr, dte = df.iloc[tr].reset_index(drop=True), df.iloc[te].reset_index(drop=True)
ytr, yte = dtr["MBIST Area"].values, dte["MBIST Area"].values
def cov(lo, hi, t):
    out = {}
    for ty in ["SRAM", "RF"]:
        m = dte.Type.values == ty
        out[ty] = {"coverage": float(100 * ((yte[m] >= lo[m]) & (yte[m] <= hi[m])).mean()),
                   "median_halfwidth_pct": float(100 * np.median((hi[m] - lo[m]) / 2 / ((hi[m] + lo[m]) / 2)))}
    return out
R = {}
if PART == "unc":
    X = Prep().fit(dtr[ENG_AREA].values.astype(float)); Ztr, Zte = X.transform(dtr[ENG_AREA].values.astype(float)), X.transform(dte[ENG_AREA].values.astype(float))
    lt = np.log(ytr)
    # Gaussian process (ARD RBF + white noise) on log area
    t0 = time.perf_counter()
    k = ConstantKernel(1.0) * RBF(length_scale=np.ones(Ztr.shape[1])) + WhiteKernel(1e-2)
    gp = GaussianProcessRegressor(kernel=k, normalize_y=True, n_restarts_optimizer=1, random_state=SEED).fit(Ztr, lt)
    mu, sd = gp.predict(Zte, return_std=True); z = 1.6449
    R["GP"] = {"acc": acc10(yte, np.exp(mu)), "intervals": cov(np.exp(mu - z * sd), np.exp(mu + z * sd), dte.Type.values),
               "fit_s": time.perf_counter() - t0, "kernel": str(gp.kernel_)}
    print("GP", R["GP"], flush=True)
    # quantile gradient boosting (5%, 50%, 95%) on log area
    t0 = time.perf_counter(); q = {}
    for a in [0.05, 0.5, 0.95]:
        q[a] = GradientBoostingRegressor(loss="quantile", alpha=a, n_estimators=400, max_depth=5, learning_rate=0.05,
                                         subsample=0.8, random_state=SEED).fit(Ztr, lt).predict(Zte)
    R["QGBR"] = {"acc": acc10(yte, np.exp(q[0.5])), "intervals": cov(np.exp(q[0.05]), np.exp(q[0.95]), dte.Type.values),
                 "fit_s": time.perf_counter() - t0}
    print("QGBR", R["QGBR"], flush=True)
    json.dump(R, open(f"{OUT}/unc_baselines.json", "w"), indent=1)
if PART == "sens":
    fam, clk, inc = df.Family.values, df["No. of Clock Domains"].values, df.Included.values
    SPL = {"main": [(tr, te)], "lofo_SRAM-128x16": [(idx[fam != "SRAM-128x16"], idx[fam == "SRAM-128x16"])],
           "lofo_clk3": [(idx[clk != 3], idx[clk == 3])], "extrap_inc40": [(idx[inc <= 40], idx[inc > 40])]}
    variants = {"default (lambda=1)": {}, "lambda=0.1": {"lam": 0.1}, "lambda=10": {"lam": 10.0},
                "regime offsets only (lambda to infinity)": {"lam": 1e9}, "unweighted structural fit": {"unweighted": True}}
    orig_fit = StructuralArea.fit
    for name, opt in variants.items():
        R[name] = {}
        def patched(self, d, _opt=opt):
            if "lam" in _opt: self.lam = _opt["lam"]
            if _opt.get("unweighted"):
                y = d["MBIST Area"].values.astype(float); P = hybrid._phys(d); keep = P.any(axis=0); self.keep = keep
                from sklearn.linear_model import LinearRegression, Ridge
                self.g = LinearRegression(fit_intercept=False).fit(P[:, keep], y)
                rel = y / np.maximum(self._glob(d), 1.0) - 1.0; self.r = {}
                Rr = hybrid._reg(d); regs = np.array([f"{t}{k}" for t, k in hybrid.regimes(d)])
                for key in set(regs):
                    mm = regs == key; self.r[key] = Ridge(alpha=self.lam).fit(Rr[mm], rel[mm])
                self.seen = set(hybrid.regimes(d)); cols = ["Included", "Excluded Memories", "Size of Address", "Data Width"]
                self.boxes = {r: {c: (g[c].min(), g[c].max()) for c in cols} for r, g in d.groupby(["Type", "No. of Clock Domains"])}
                return self
            return orig_fit(self, d)
        StructuralArea.fit = patched
        for k, sp in SPL.items():
            a, b = sp[0]; da, db = df.iloc[a].reset_index(drop=True), df.iloc[b].reset_index(drop=True)
            m = GatedHybrid((0, 1)).fit(da)
            R[name][k] = {"SHE": acc10(db["MBIST Area"].values, m.predict(db)), "struct": acc10(db["MBIST Area"].values, m.st.s.predict(db))}
        StructuralArea.fit = orig_fit
        print(name, R[name], flush=True)
        json.dump(R, open(f"{OUT}/she_sensitivity.json", "w"), indent=1)
    # domain-test variants: box only (no regime check) and regime only (no box)
    for name in ["regime check only", "range check only"]:
        R[name] = {}
        for k, sp in SPL.items():
            a, b = sp[0]; da, db = df.iloc[a].reset_index(drop=True), df.iloc[b].reset_index(drop=True)
            m = GatedHybrid((0, 1)).fit(da)
            if name == "regime check only": ok = m.st.s.regime_seen(db)
            else:
                ok = np.ones(len(db), bool)
                for c in ["Included", "Excluded Memories", "Size of Address", "Data Width"]:
                    ok &= (db[c].values >= da[c].min()) & (db[c].values <= da[c].max())
            p = np.where(ok, m.st.predict_learned(db), m.st.s.predict(db))
            R[name][k] = {"SHE": acc10(db["MBIST Area"].values, p)}
        print(name, R[name], flush=True)
    json.dump(R, open(f"{OUT}/she_sensitivity.json", "w"), indent=1)
print("done", PART)
