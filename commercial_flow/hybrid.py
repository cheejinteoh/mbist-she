"""Structure-aware hybrid estimator for MBIST area (SHE).

Stage 1, global structural model: weighted least squares on physically motivated terms. Each
clock domain instantiates a controller whose cost depends on the memory type and on the address
and data widths it must generate; each tested memory adds an interface whose cost depends on the
same quantities:
    A_g = sum_t I_t [ a_t + b_t K + c_t K w + d_t K log2(D) + e_t n + f_t n w + g_t n log2(D) + h_t x ]
with K the number of clock domains, n the tested and x the excluded memories, w the data width,
D the address depth, and I_t the memory-type indicator. Weights 1/A^2 make the fit minimize
relative error.
Stage 2, regime refinement: for every (type, K) regime seen in training, a ridge-penalized linear
correction in n, n*w, n*log2(D), x is fitted to the relative residual of Stage 1. The penalty
shrinks the correction toward zero, i.e. toward the global structure, when the regime has few
samples.
Stage 3, learned residual: gradient-boosted trees model r = log(A) - log(A_s) on the engineered
features. The correction is applied only inside the applicability domain, i.e. for regimes seen in
training; outside it, the structural prediction is returned unchanged.
"""
import numpy as np, pandas as pd
from sklearn.linear_model import LinearRegression, Ridge
from xgboost import XGBRegressor
from common import ENG_AREA, SEED, Prep

def _phys(df):
    K = df["No. of Clock Domains"].values.astype(float); n = df["Included"].values.astype(float)
    x = df["Excluded Memories"].values.astype(float); w = df["Data Width"].values.astype(float)
    ld = np.log2(df["Size of Address"].values.astype(float))
    base = np.c_[np.ones_like(K), K, K * w, K * ld, n, n * w, n * ld, x]
    s = (df["Type"].values == "SRAM").astype(float)[:, None]
    return np.hstack([s * base, (1 - s) * base])

def _reg(df):
    n = df["Included"].values.astype(float); x = df["Excluded Memories"].values.astype(float)
    w = df["Data Width"].values.astype(float); ld = np.log2(df["Size of Address"].values.astype(float))
    return np.c_[n, n * w, n * ld, x] / 100.0

def regimes(df):
    return list(zip(df["Type"].values, df["No. of Clock Domains"].values))

# ---------------------------------------------------------------------------- structure discovery
# Candidate library: every area term is a hardware unit count (one shared block, K controllers,
# n interfaces, x excluded memories, and two interactions) times a geometry attribute of the memory.
_UNITS = ["1", "K", "n", "x", "K*n", "n*n"]
_ATTRS = ["1", "w", "L", "w*L", "w*w", "L*L"]
def _tname(u, a):
    f = [t for t in u.split("*") + a.split("*") if t != "1"]
    return "*".join(f) if f else "1"
LIBRARY = list(dict.fromkeys(_tname(u, a) for u in _UNITS for a in _ATTRS))
HANDCRAFTED = ["1", "K", "K*w", "K*L", "n", "n*w", "n*L", "x"]

def _prims(df):
    return {"K": df["No. of Clock Domains"].values.astype(float), "n": df["Included"].values.astype(float),
            "x": df["Excluded Memories"].values.astype(float), "w": df["Data Width"].values.astype(float),
            "L": np.log2(df["Size of Address"].values.astype(float))}

def _term(p, name):
    v = np.ones(len(p["K"]))
    for f in name.split("*"):
        if f != "1": v = v * p[f]
    return v

def _wls(X, y):
    """Least squares on relative error: minimize sum ((X b - y) / y)^2."""
    return np.linalg.lstsq(X / y[:, None], np.ones_like(y), rcond=None)[0]

def _cv_err(X, y, groups):
    e = np.empty(len(y))
    for g in np.unique(groups):
        te = groups == g
        e[te] = np.minimum(np.abs(X[te] @ _wls(X[~te], y[~te]) - y[te]) / y[te], 1.0)
    return e.mean()

def discover_terms(d, max_terms=12, tol=0.01):
    """Forward selection over LIBRARY for one memory type. A term enters if it lowers the
    leave-one-regime-out relative error by at least `tol` (relative); regimes are (family, K)."""
    y = d["MBIST Area"].values.astype(float); p = _prims(d)
    groups = np.array([f"{f}|{k}" for f, k in zip(d["Family"].values, d["No. of Clock Domains"].values)])
    if len(np.unique(groups)) < 3:
        groups = np.random.default_rng(SEED).integers(0, 5, len(y)).astype(str)
    lib = sorted(LIBRARY, key=lambda s: (0 if s == "1" else len(s.split("*")), LIBRARY.index(s)))
    cols, kept = {}, []
    for t in lib:                                   # drop terms aliased with simpler ones in these data
        v = _term(p, t); M = np.column_stack([cols[k] for k in kept] + [v])
        M = M / np.maximum(np.abs(M).max(0), 1e-12)
        if np.linalg.matrix_rank(M, tol=1e-8 * np.sqrt(len(y))) == len(kept) + 1:
            kept.append(t); cols[t] = v
    sel, best = [], 1.0
    while len(sel) < max_terms:
        cand = [(t, _cv_err(np.column_stack([cols[k] for k in sel + [t]]), y, groups)) for t in kept if t not in sel]
        if not cand: break
        t, e = min(cand, key=lambda z: z[1])
        if best - e < tol * best: break
        sel.append(t); best = e
    return sel

class StructuralArea:
    def __init__(self, lam=1.0, terms=None):
        self.lam, self.terms = lam, terms          # terms: None (handcrafted form) or "discover"
    def _design(self, df):
        if self.terms is None: return _phys(df)
        p = _prims(df); blocks = []
        for t in sorted(self.sel):
            s = (df["Type"].values == t).astype(float)[:, None]
            blocks.append(s * np.column_stack([_term(p, k) for k in self.sel[t]]))
        return np.hstack(blocks)
    def fit(self, df):
        y = df["MBIST Area"].values.astype(float)
        if self.terms == "discover":
            self.sel = {t: discover_terms(g) for t, g in df.groupby("Type")}
        P = self._design(df); keep = P.any(axis=0); self.keep = keep
        self.g = LinearRegression(fit_intercept=False).fit(P[:, keep], y, sample_weight=1.0 / y ** 2)
        rel = y / np.maximum(self._glob(df), 1.0) - 1.0
        self.r = {}
        R = _reg(df); regs = np.array([f"{t}{k}" for t, k in regimes(df)])
        for key in set(regs):
            m = regs == key
            self.r[key] = Ridge(alpha=self.lam).fit(R[m], rel[m])
        self.seen = set(regimes(df))
        cols = ["Included", "Excluded Memories", "Size of Address", "Data Width"]
        self.boxes = {r: {c: (g[c].min(), g[c].max()) for c in cols}
                      for r, g in df.groupby(["Type", "No. of Clock Domains"])}
        return self
    def _glob(self, df):
        return self.g.predict(self._design(df)[:, self.keep])
    def predict(self, df):
        g = np.maximum(self._glob(df), 1.0); corr = np.zeros(len(df))
        R = _reg(df); regs = np.array([f"{t}{k}" for t, k in regimes(df)])
        for key, mdl in self.r.items():
            m = regs == key
            if m.any(): corr[m] = mdl.predict(R[m])
        return np.maximum(g * (1.0 + corr), 1.0)
    def in_domain(self, df):
        """Applicability domain: the sample's regime (memory type, clock-domain count) was seen in
        training and every input lies inside the range spanned by that regime's training samples."""
        ok = np.zeros(len(df), bool)
        for i, (r, row) in enumerate(zip(regimes(df), df[list(next(iter(self.boxes.values())).keys())].values)):
            box = self.boxes.get(r)
            if box is None: continue
            ok[i] = all(lo <= v <= hi for v, (lo, hi) in zip(row, box.values()))
        return ok
    def regime_seen(self, df):
        return np.array([r in self.seen for r in regimes(df)])

class HybridArea:
    """Structural model x learned multiplicative correction, applied inside seen regimes."""
    def __init__(self, xgb_params=None, lam=1.0):
        self.xp = xgb_params or dict(n_estimators=600, max_depth=6, learning_rate=0.03, subsample=0.8,
                                     colsample_bytree=0.9, reg_lambda=1.0)
        self.lam = lam
    def _X(self, df):
        X = df[ENG_AREA].values.astype(float)
        return np.c_[X, np.log(self.s.predict(df))]
    def fit(self, df):
        self.s = StructuralArea(self.lam).fit(df)
        y = df["MBIST Area"].values.astype(float)
        r = np.log(y) - np.log(self.s.predict(df))
        self.prep = Prep().fit(self._X(df))
        self.m = XGBRegressor(**self.xp, random_state=SEED, n_jobs=4).fit(self.prep.transform(self._X(df)), r)
        return self
    def predict(self, df, use_residual_outside=False):
        base = self.s.predict(df)
        r = self.m.predict(self.prep.transform(self._X(df)))
        ok = self.s.regime_seen(df) if not use_residual_outside else np.ones(len(df), bool)
        return np.where(ok, base * np.exp(r), base)
    def in_domain(self, df):
        return self.s.in_domain(df)


# ----------------------------------------------------------------------------------------------
from sklearn.ensemble import GradientBoostingRegressor
from lightgbm import LGBMRegressor
from common import oof_kfold
from models_area import XGB_P, LGB_P

class StructureAwareStack:
    """Stacked ensemble whose base learners are XGBoost, LightGBM and the structural model,
    combined by a gradient-boosting (median) meta-learner trained on out-of-fold predictions.
    Inputs: engineered features (z-scored, degree-2 expansion) plus log of the structural prediction;
    target: log area. `bases` selects the base learners (0 XGB, 1 LGBM, 2 structural)."""
    def __init__(self, bases=(0, 1, 2), k=5, terms=None):
        self.bases, self.k, self.terms = tuple(bases), k, terms
    def _X(self, df, s):
        return np.c_[df[ENG_AREA].values.astype(float), np.log(s.predict(df))]
    def _mk(self, i):
        if i == 0: return XGBRegressor(**XGB_P, objective="reg:squarederror", random_state=SEED, n_jobs=4)
        return LGBMRegressor(**LGB_P, random_state=SEED, n_jobs=4, verbose=-1)
    def _base_preds(self, df, s, prep, models):
        Z = prep.transform(self._X(df, s)); out = []
        for i in self.bases:
            out.append(np.log(s.predict(df)) if i == 2 else models[i].predict(Z))
        return np.column_stack(out)
    def fit(self, df):
        y = np.log(df["MBIST Area"].values.astype(float))
        oof = np.zeros((len(df), len(self.bases)))
        for a, b in oof_kfold(len(df), self.k):
            da, db = df.iloc[a], df.iloc[b]
            s = StructuralArea(terms=self.terms).fit(da); prep = Prep(poly=True).fit(self._X(da, s))
            Za = prep.transform(self._X(da, s))
            models = {i: self._mk(i).fit(Za, y[a]) for i in self.bases if i != 2}
            oof[b] = self._base_preds(db, s, prep, models)
        self.s = StructuralArea(terms=self.terms).fit(df); self.prep = Prep(poly=True).fit(self._X(df, self.s))
        Z = self.prep.transform(self._X(df, self.s))
        self.models = {i: self._mk(i).fit(Z, y) for i in self.bases if i != 2}
        self.meta = GradientBoostingRegressor(loss="quantile", alpha=0.5, n_estimators=200, random_state=SEED).fit(oof, y)
        self.oof_log_resid = y - self.meta.predict(oof)          # used for conformal calibration
        self.oof_types = df["Type"].values
        return self
    def predict_learned(self, df):
        return np.exp(self.meta.predict(self._base_preds(df, self.s, self.prep, self.models)))

class GatedHybrid:
    """SHE: learned structure-aware stack inside the applicability domain, structural model outside."""
    def __init__(self, bases=(0, 1, 2), terms=None):
        self.st = StructureAwareStack(bases, terms=terms)
    def fit(self, df):
        self.st.fit(df); return self
    def in_domain(self, df):
        return self.st.s.in_domain(df)
    def predict(self, df):
        ok = self.in_domain(df)
        return np.where(ok, self.st.predict_learned(df), self.st.s.predict(df))
