"""Test time (test-cycle) experiments: original-protocol reproduction, corrected protocol,
equal-budget tuned baselines, closed-form structured regression, ablation, efficiency,
grouped / leave-one-port-configuration-out / extrapolation splits."""
import json, time, sys, os
import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split, KFold, GroupKFold
from common import *
from models_tt import *

OUT = sys.argv[1] if len(sys.argv) > 1 else "results"; os.makedirs(OUT, exist_ok=True)
df = load_tt()
R = {}
R["closed_form_full_data"] = dict(zip(["a_N", "c_mN", "d_m"], ClosedForm().fit(df).m.coef_.tolist()))
R["closed_form_full_data"]["b"] = float(ClosedForm().fit(df).m.intercept_)
t0 = time.perf_counter(); R["original_protocol"] = original_protocol_tt(df)
print("orig", R["original_protocol"], time.perf_counter() - t0, flush=True)

tr, te = train_test_split(np.arange(len(df)), test_size=0.2, random_state=SEED)
dtr, dte = df.iloc[tr].reset_index(drop=True), df.iloc[te].reset_index(drop=True)
ytr, yte = dtr[Y].values, dte[Y].values
R["n_train"], R["n_test"] = len(tr), len(te)
R["test_duplicates_of_train"] = int(dte["Config"].isin(set(dtr["Config"])).sum())
BL = ["LR", "PolyReg", "GBR", "KNN", "RF", "MLP", "XGBoost", "LightGBM"]
R["baselines"], R["params"], preds = {}, {}, {}
for fe in [False, True]:
    for nm in BL:
        p = tune_tt(nm, dtr, fe); b = BaseTT(nm, fe, p).fit(dtr); k = f"{nm}|{'FE' if fe else 'raw'}"
        R["params"][k] = p
        R["baselines"][k] = {"train": metrics(ytr, b.predict(dtr)), "test": metrics(yte, b.predict(dte))}
        preds[k] = b.predict(dte); print(k, R["baselines"][k]["test"], flush=True)
cf = ClosedForm().fit(dtr)
R["baselines"]["ClosedForm|struct"] = {"train": metrics(ytr, cf.predict(dtr)), "test": metrics(yte, cf.predict(dte)),
                                       "coef": cf.m.coef_.tolist(), "intercept": float(cf.m.intercept_)}
preds["ClosedForm|struct"] = cf.predict(dte)

R["proposed"], R["ablation"] = {}, {}
for fe in [False, True]:
    tag = "FE" if fe else "raw"
    m = StackedTT(fe=fe).fit(dtr); Pte = m.P(dte); pte = m.predict(dte, P=Pte)
    R["proposed"][tag] = {"train": metrics(ytr, m.predict(dtr)), "test": metrics(yte, pte),
                          "xgb_params": m.xp, "train_time": m.train_time, "tune_time": m.tune_time}
    R["ablation"][tag] = {"Full": acc10(yte, pte), "No XGBoost": acc10(yte, m.predict(dte, (1,), Pte)),
                          "No LightGBM": acc10(yte, m.predict(dte, (0,), Pte))}
    preds[f"Proposed|{tag}"] = pte
    print("proposed", tag, R["proposed"][tag]["test"], R["ablation"][tag], flush=True)
    if fe:
        Z = m.prep.transform(XY(dte, True)[0])
        def it(f, rep=7):
            ts = []
            for _ in range(rep):
                t1 = time.perf_counter(); f(); ts.append(time.perf_counter() - t1)
            return float(np.median(ts))
        x, l = m.base
        R["efficiency"] = {
            "XGBoost": dict(train=m.btime[0], infer=it(lambda: x.predict(Z)), complexity=m.xp["n_estimators"] * 2 ** m.xp["max_depth"],
                            acc=acc10(yte, np.expm1(x.predict(Z))), size=model_bytes(x)),
            "LightGBM": dict(train=m.btime[1], infer=it(lambda: l.predict(Z)), complexity=LGB_TT["n_estimators"] * l.get_params()["num_leaves"],
                             acc=acc10(yte, np.expm1(l.predict(Z))), size=model_bytes(l)),
            "Ensemble": dict(train=m.train_time - m.tune_time, tune=m.tune_time, infer=it(lambda: m.predict(dte)),
                             complexity=m.xp["n_estimators"] * 2 ** m.xp["max_depth"] + LGB_TT["n_estimators"] * l.get_params()["num_leaves"] + 2,
                             acc=acc10(yte, pte), size=model_bytes(x) + model_bytes(l) + model_bytes(m.meta[(0, 1)])),
            "ClosedForm": dict(train=None, infer=it(lambda: cf.predict(dte)), complexity=4, acc=acc10(yte, cf.predict(dte)), size=model_bytes(cf.m))}
        best_xp = m.xp
    json.dump(R, open(f"{OUT}/tt_main.json", "w"), indent=1)

pd.DataFrame(preds).assign(**{c: dte[c].values for c in RAW_TT + ["Row_x_Col", Y]}).to_csv(f"{OUT}/tt_test_predictions.csv", index=False)

# ---------------- robustness (hyperparameters fixed from the main split)
def evaluate(split_name, splits):
    out = {}
    for name in ["LR|FE", "GBR|FE", "XGBoost|FE", "ClosedForm", "Proposed"]:
        accs, per = [], []
        for a, b in splits:
            da, db = df.iloc[a].reset_index(drop=True), df.iloc[b].reset_index(drop=True)
            if name == "ClosedForm": mdl = ClosedForm().fit(da)
            elif name == "Proposed": mdl = StackedTT(fe=True, xgb_params=best_xp).fit(da)
            else:
                nm = name.split("|")[0]; mdl = BaseTT(nm, True, R["params"][name]).fit(da)
            p = mdl.predict(db); accs.append(acc10(db[Y].values, p)); per.append(metrics(db[Y].values, p))
        out[name] = {"acc_mean": float(np.mean(accs)), "acc_std": float(np.std(accs)), "folds": per}
        print(split_name, name, out[name]["acc_mean"], flush=True)
    return out

idx = np.arange(len(df))
R["robust"] = {}
R["robust"]["random5"] = evaluate("random5", list(KFold(5, shuffle=True, random_state=SEED).split(idx)))
R["robust"]["grouped5"] = evaluate("grouped5", list(GroupKFold(5).split(idx, groups=df["Config"])))
pc = (df["No. of Write Port"].astype(str) + "W" + df["No. of Read Port"].astype(str) + "R").values
R["robust"]["port_lofo"] = {k: evaluate("lofo-" + k, [(idx[pc != k], idx[pc == k])]) for k in sorted(set(pc))}
N = df["Row_x_Col"].values
R["robust"]["extrap_N"] = evaluate("extrapN", [(idx[N <= 4096], idx[N > 4096])])
R["robust"]["extrap_N_counts"] = [int((N <= 4096).sum()), int((N > 4096).sum())]
json.dump(R, open(f"{OUT}/tt_main.json", "w"), indent=1)
print("done", flush=True)
