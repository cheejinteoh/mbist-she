"""Experiments for the structure-aware hybrid estimator (SHE).
usage: python run_she.py results {main|robust|rcv|lc}"""
import json, sys, time
import numpy as np, pandas as pd
from scipy import stats
from sklearn.model_selection import train_test_split, KFold, GroupKFold
from common import *
from hybrid import StructuralArea, GatedHybrid, regimes
from models_area import Baseline, StackedArea

set_seeds()
OUT, PART = sys.argv[1], sys.argv[2]
df = load_area(); idx = np.arange(len(df)); Y = df["MBIST Area"].values
P = json.load(open(f"{OUT}/area_main.json"))["params"]
tr, te = train_test_split(idx, test_size=0.2, random_state=SEED)
sub = lambda ix: df.iloc[ix].reset_index(drop=True)

def conformal_q(resid, types, alpha):
    """Mondrian (per memory type) split-conformal quantile of |log residual| from out-of-fold predictions."""
    q = {}
    for t in set(types):
        r = np.sort(np.abs(resid[types == t])); n = len(r)
        k = int(np.ceil((n + 1) * (1 - alpha))) - 1
        q[t] = float(r[min(k, n - 1)])
    rp = np.sort(np.abs(resid)); n = len(rp)
    q["pooled"] = float(rp[min(int(np.ceil((n + 1) * (1 - alpha))) - 1, n - 1)])
    return q

def coverage(y, p, types, q, mondrian=True):
    out = {}
    for t in ["SRAM", "RF"]:
        m = types == t
        if not m.any() or t not in q: continue   # no calibration data for an unseen type
        qq = q[t] if mondrian else q["pooled"]
        inside = (y[m] >= p[m] * np.exp(-qq)) & (y[m] <= p[m] * np.exp(qq))
        out[t] = {"coverage": float(100 * inside.mean()), "halfwidth_pct": float(100 * (np.exp(qq) - 1)), "n": int(m.sum())}
    return out

def rec(d, p, ok=None):
    y = d["MBIST Area"].values; t = d["Type"].values
    r = metrics(y, p)
    r["Acc10_SRAM"] = acc10(y[t == "SRAM"], p[t == "SRAM"]) if (t == "SRAM").any() else None
    r["Acc10_RF"] = acc10(y[t == "RF"], p[t == "RF"]) if (t == "RF").any() else None
    if ok is not None:
        r["in_domain_pct"] = float(100 * ok.mean())
        r["Acc10_in"] = acc10(y[ok], p[ok]) if ok.any() else None
        r["Acc10_out"] = acc10(y[~ok], p[~ok]) if (~ok).any() else None
    return r

R = {}
if PART == "main":
    dtr, dte = sub(tr), sub(te)
    t0 = time.perf_counter(); she = GatedHybrid((0, 1)).fit(dtr); fit_s = time.perf_counter() - t0
    t1 = time.perf_counter(); p_te = she.predict(dte); inf_s = time.perf_counter() - t1
    ok = she.in_domain(dte)
    R["SHE"] = {"train": rec(dtr, she.predict(dtr)), "test": rec(dte, p_te, ok), "fit_s": fit_s, "infer_s": inf_s}
    R["learned_only"] = {"test": rec(dte, she.st.predict_learned(dte))}
    R["struct_only"] = {"test": rec(dte, she.st.s.predict(dte)), "train": rec(dtr, she.st.s.predict(dtr))}
    # conformal intervals (calibrated on out-of-fold residuals of the training partition)
    R["conformal"] = {}
    for a in [0.10, 0.05]:
        q = conformal_q(she.st.oof_log_resid, she.st.oof_types, a)
        R["conformal"][str(a)] = {"q": q, "mondrian": coverage(dte["MBIST Area"].values, p_te, dte.Type.values, q, True),
                                  "pooled": coverage(dte["MBIST Area"].values, p_te, dte.Type.values, q, False)}
    # interpretable structural model fitted on all data
    s = StructuralArea().fit(df)
    base = pd.DataFrame({"No. of SRAM": [3], "No. of RF": [0], "Total Memories": [3], "Excluded Memories": [0],
                         "No. of Clock Domains": [1], "Size of Address": [128], "Data Width": [16], "Included": [3],
                         "Type": ["SRAM"]})
    def A(**kw):
        d = base.copy()
        for k, v in kw.items(): d[k] = v
        return float(s._glob(d)[0])
    R["struct_constants"] = {
        "SRAM_ctrl_per_domain_128x16": A(**{"No. of Clock Domains": 2}) - A(**{"No. of Clock Domains": 1}),
        "SRAM_per_memory_128x16": (A(Included=43, **{"No. of SRAM": 43}) - A()) / 40,
        "SRAM_ctrl_per_domain_128x32": A(**{"No. of Clock Domains": 2, "Data Width": 32}) - A(**{"Data Width": 32}),
        "SRAM_ctrl_per_domain_512x8": A(**{"No. of Clock Domains": 2, "Size of Address": 512, "Data Width": 8}) - A(**{"Size of Address": 512, "Data Width": 8}),
        "SRAM_ctrl_per_domain_64x8": A(**{"No. of Clock Domains": 2, "Size of Address": 64, "Data Width": 8}) - A(**{"Size of Address": 64, "Data Width": 8}),
        "SRAM_per_memory_128x32": (A(Included=43, **{"No. of SRAM": 43, "Data Width": 32}) - A(**{"Data Width": 32})) / 40,
        "SRAM_per_memory_512x8": (A(Included=43, **{"No. of SRAM": 43, "Size of Address": 512, "Data Width": 8}) - A(**{"Size of Address": 512, "Data Width": 8})) / 40,
        "SRAM_per_excluded": (A(**{"Excluded Memories": 50}) - A()) / 50,
        "RF_ctrl_per_domain_128x16": A(Type="RF", **{"No. of SRAM": 0, "No. of RF": 3, "No. of Clock Domains": 2}) - A(Type="RF", **{"No. of SRAM": 0, "No. of RF": 3}),
        "RF_per_memory_128x16": (A(Type="RF", Included=43, **{"No. of SRAM": 0, "No. of RF": 43}) - A(Type="RF", **{"No. of SRAM": 0, "No. of RF": 3})) / 40,
        "n_global_params": int(s.keep.sum()), "n_regimes": len(s.r)}
    pd.DataFrame({"MBIST Area": dte["MBIST Area"].values, "SHE": p_te, "in_domain": ok, "Type": dte.Type.values,
                  "lo90": p_te * np.exp(-np.array([R["conformal"]["0.1"]["q"][t] for t in dte.Type.values])),
                  "hi90": p_te * np.exp(np.array([R["conformal"]["0.1"]["q"][t] for t in dte.Type.values]))}).to_csv(f"{OUT}/she_test_predictions.csv", index=False)
    json.dump(R, open(f"{OUT}/she_main.json", "w"), indent=1)

if PART == "robust":
    fam, clk, inc = df.Family.values, df["No. of Clock Domains"].values, df.Included.values
    SPL = {"random5": list(KFold(5, shuffle=True, random_state=SEED).split(idx)),
           "grouped5": list(GroupKFold(5).split(idx, groups=df.Config)),
           "extrap_inc40": [(idx[inc <= 40], idx[inc > 40])]}
    for f in sorted(set(fam)): SPL[f"lofo_{f}"] = [(idx[fam != f], idx[fam == f])]
    for c in [1, 2, 3]: SPL[f"lofo_clk{c}"] = [(idx[clk != c], idx[clk == c])]
    flag_rows = []
    import os
    if os.path.exists(f"{OUT}/she_robust.json"):
        R = json.load(open(f"{OUT}/she_robust.json")); R.pop("flag", None)
    for k, sp in SPL.items():
        if k in R and k.startswith(("random", "grouped")):
            continue   # resume: interpolation splits already done (they contribute no flag rows)
        folds = {"SHE": [], "learned_only": [], "struct_only": [], "conformal90": []}
        for a, b in sp:
            da, db = sub(a), sub(b); she = GatedHybrid((0, 1)).fit(da); ok = she.in_domain(db)
            pl, ps, ph = she.st.predict_learned(db), she.st.s.predict(db), she.predict(db)
            folds["SHE"].append(rec(db, ph, ok)); folds["learned_only"].append(rec(db, pl)); folds["struct_only"].append(rec(db, ps))
            q = conformal_q(she.st.oof_log_resid, she.st.oof_types, 0.10)
            folds["conformal90"].append({"in_domain": coverage(db["MBIST Area"].values[ok], ph[ok], db.Type.values[ok], q) if ok.any() else None,
                                         "out_domain_if_unflagged": coverage(db["MBIST Area"].values[~ok], pl[~ok], db.Type.values[~ok], q) if (~ok).any() else None})
            if not k.startswith(("random", "grouped")):
                y = db["MBIST Area"].values
                flag_rows.append(pd.DataFrame({"split": k, "flagged": ~ok, "learned_err": np.abs(pl - y) / y, "she_err": np.abs(ph - y) / y}))
        R[k] = {m: {"acc_mean": float(np.mean([f["Acc10"] for f in v])), "acc_std": float(np.std([f["Acc10"] for f in v])), "folds": v}
                for m, v in folds.items() if m != "conformal90"}
        R[k]["conformal90"] = folds["conformal90"]
        print(k, {m: round(R[k][m]["acc_mean"], 1) for m in ["SHE", "learned_only", "struct_only"]}, flush=True)
        json.dump(R, open(f"{OUT}/she_robust.json", "w"), indent=1)
    F = pd.concat(flag_rows)
    bad = F.learned_err > 0.10
    R["flag"] = {"n": int(len(F)), "flagged_pct": float(100 * F.flagged.mean()),
                 "recall_of_learned_failures": float(100 * (F.flagged & bad).sum() / bad.sum()),
                 "precision": float(100 * (F.flagged & bad).sum() / F.flagged.sum()),
                 "learned_acc_unflagged": float(100 * (F.learned_err[~F.flagged] <= 0.1).mean()) if (~F.flagged).any() else None,
                 "learned_acc_flagged": float(100 * (F.learned_err[F.flagged] <= 0.1).mean()),
                 "she_acc_flagged": float(100 * (F.she_err[F.flagged] <= 0.1).mean())}
    print(R["flag"], flush=True)
    json.dump(R, open(f"{OUT}/she_robust.json", "w"), indent=1)

if PART == "rcv":
    # 5 x 5 repeated grouped cross-validation and corrected resampled t-tests (Nadeau & Bengio, 2003)
    cfg = df.Config.values; ucfg = np.unique(cfg)
    models = {"SHE": lambda: GatedHybrid((0, 1)), "GBR": lambda: Baseline("GBR", True, P["GBR|FE"]),
              "RF": lambda: Baseline("RF", True, P["RF|FE"]), "XGBoost": lambda: Baseline("XGBoost", True, P["XGBoost|FE"]),
              "Stack3_NN": lambda: StackedArea(fe=True)}
    acc = {m: [] for m in models}; ntr, nte = [], []
    for rep in range(5):
        perm = dict(zip(ucfg, np.random.default_rng(100 + rep).permutation(len(ucfg))))
        groups = np.array([perm[c] for c in cfg])
        for a, b in GroupKFold(5).split(idx, groups=groups):
            da, db = sub(a), sub(b); ntr.append(len(a)); nte.append(len(b))
            for m, mk in models.items():
                acc[m].append(acc10(db["MBIST Area"].values, mk().fit(da).predict(db)))
            print(rep, {m: round(v[-1], 1) for m, v in acc.items()}, flush=True)
            R["acc"] = acc; json.dump(R, open(f"{OUT}/she_rcv.json", "w"), indent=1)
    J = len(acc["SHE"]); ratio = np.mean(nte) / np.mean(ntr)
    R["summary"] = {m: {"mean": float(np.mean(v)), "std": float(np.std(v, ddof=1))} for m, v in acc.items()}
    R["tests"] = {}
    for m in models:
        if m == "SHE": continue
        d = np.array(acc["SHE"]) - np.array(acc[m]); s2 = np.var(d, ddof=1)
        t = d.mean() / np.sqrt((1 / J + ratio) * s2) if s2 > 0 else np.inf
        p = 2 * stats.t.sf(abs(t), J - 1)
        R["tests"][m] = {"mean_diff": float(d.mean()), "t": float(t), "p": float(p), "wins": int((d > 0).sum()), "ties": int((d == 0).sum()), "J": J}
    print(R["summary"], R["tests"], flush=True)
    json.dump(R, open(f"{OUT}/she_rcv.json", "w"), indent=1)

if PART == "lc":
    dte = sub(te); yte = dte["MBIST Area"].values; sizes = [25, 50, 100, 200, 400, 800, 1600, len(tr)]
    out = {}
    for n in sizes:
        res = {"SHE": [], "learned_only": [], "struct_only": [], "GBR": []}
        for rep in range(5 if n < len(tr) else 1):
            rs = np.random.default_rng(1000 * n + rep).choice(tr, size=n, replace=False) if n < len(tr) else tr
            d = sub(rs)
            try:
                she = GatedHybrid((0, 1)).fit(d)
                res["SHE"].append(acc10(yte, she.predict(dte))); res["learned_only"].append(acc10(yte, she.st.predict_learned(dte)))
                res["struct_only"].append(acc10(yte, she.st.s.predict(dte)))
            except Exception as e:
                print("fail", n, rep, e, flush=True)
            res["GBR"].append(acc10(yte, Baseline("GBR", True, P["GBR|FE"]).fit(d).predict(dte)))
        out[n] = {m: {"mean": float(np.mean(v)), "std": float(np.std(v))} for m, v in res.items() if v}
        print(n, {m: round(v["mean"], 1) for m, v in out[n].items()}, flush=True)
        json.dump({"sizes": sizes, "lc": out}, open(f"{OUT}/she_lc.json", "w"), indent=1)
print("done", PART)
