"""Area: original-protocol reproduction, equal-budget tuned baselines, proposed ensemble,
ablation and efficiency -- all on the same 80/20 split (seed 42) with train-only preprocessing."""
import json, time, sys
import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
from common import *
from models_area import *

set_seeds()
OUT = sys.argv[1] if len(sys.argv) > 1 else "results"
import os; os.makedirs(OUT, exist_ok=True)
df = load_area()
tr, te = train_test_split(np.arange(len(df)), test_size=0.2, random_state=SEED)
dtr, dte = df.iloc[tr].reset_index(drop=True), df.iloc[te].reset_index(drop=True)
ytr, yte = dtr["MBIST Area"].values, dte["MBIST Area"].values
R = {"n_all": df.attrs["n_all"], "n_used": len(df), "n_train": len(tr), "n_test": len(te)}

def regime_acc(d, p):
    return {t: acc10(d["MBIST Area"].values[d["Type"].values == t], p[d["Type"].values == t])
            for t in ["SRAM", "RF"]}

# ---- 1. original protocol (as published code)
t0 = time.perf_counter()
R["original_protocol"] = original_protocol_area(df)
print("orig", R["original_protocol"], time.perf_counter() - t0, flush=True)

# ---- 2. tuned baselines
BL = ["LR", "PolyReg", "LassoCV", "AdaBoost", "GBR", "RF", "KNN", "MLP", "XGBoost", "LightGBM"]
R["baselines"], R["params"], preds = {}, {}, {}
for fe in [False, True]:
    for nm in BL:
        t0 = time.perf_counter()
        p = tune(nm, dtr, fe, n_trials=40)
        b = Baseline(nm, fe, p).fit(dtr)
        ptr, pte = b.predict(dtr), b.predict(dte)
        key = f"{nm}|{'FE' if fe else 'raw'}"
        R["params"][key] = p
        R["baselines"][key] = {"train": metrics(ytr, ptr), "test": metrics(yte, pte),
                               "regime": regime_acc(dte, pte), "secs": time.perf_counter() - t0}
        preds[key] = pte
        print(key, R["baselines"][key]["test"], p, flush=True)
        json.dump(R, open(f"{OUT}/area_main.json", "w"), indent=1)

rl = RegimeLR().fit(dtr)
R["baselines"]["RegimeLR|struct"] = {"train": metrics(ytr, rl.predict(dtr)), "test": metrics(yte, rl.predict(dte)),
                                     "regime": regime_acc(dte, rl.predict(dte))}
preds["RegimeLR|struct"] = rl.predict(dte)

# ---- 3. proposed ensemble (+ ablation, efficiency)
R["proposed"], R["ablation"], R["efficiency"] = {}, {}, {}
for fe in [False, True]:
    tag = "FE" if fe else "raw"
    m = StackedArea(fe=fe).fit(dtr)
    Ptr, Pte = m.base_preds(dtr), m.base_preds(dte)
    pte = m.predict(dte, P=Pte)
    R["proposed"][tag] = {"train": metrics(ytr, m.predict(dtr, P=Ptr)), "test": metrics(yte, pte),
                          "regime": regime_acc(dte, pte), "train_time": m.train_time}
    preds[f"Proposed|{tag}"] = pte
    abl = {"Full": acc10(yte, pte)}
    for j in range(3):
        s = tuple(b for b in (0, 1, 2) if b != j)
        abl["No " + BASE_NAMES[j]] = acc10(yte, m.predict(dte, subset=s, P=Pte))
    for j in range(3):
        abl[BASE_NAMES[j] + " only (internal)"] = acc10(yte, m.predict_base(dte, j, P=Pte))
    R["ablation"][tag] = abl
    print("proposed", tag, R["proposed"][tag]["test"], abl, flush=True)
    if fe:
        # efficiency: base learners as configured inside the ensemble
        Zte = m.prep.transform(dte[ENG_AREA].values.astype(float))
        def inf_time(f, X, rep=7):
            ts = []
            for _ in range(rep):
                t1 = time.perf_counter(); f(X); ts.append(time.perf_counter() - t1)
            return float(np.median(ts))
        x, l, n = m.base[0], m.base[1], m.base[2]
        eff = {}
        eff["XGBoost"] = dict(train=m.btime[0], infer=inf_time(x.predict, Zte),
                              complexity=XGB_P["n_estimators"] * 2 ** XGB_P["max_depth"],
                              acc=acc10(yte, np.expm1(x.predict(Zte))), size=model_bytes(x))
        eff["LightGBM"] = dict(train=m.btime[1], infer=inf_time(l.predict, Zte),
                               complexity=LGB_P["n_estimators"] * l.get_params()["num_leaves"],
                               acc=acc10(yte, np.expm1(l.predict(Zte))), size=model_bytes(l))
        eff["NN"] = dict(train=m.btime[2], infer=inf_time(n.predict, Zte), complexity=n.n_params(),
                         acc=acc10(yte, np.expm1(n.predict(Zte))), size=4 * n.n_params(),
                         epochs=len(n.hist.history["loss"]))
        meta = m.meta[(0, 1, 2)]
        eff["Ensemble"] = dict(train=m.train_time, infer=inf_time(lambda X: m.predict(dte), None),
                               complexity=eff["XGBoost"]["complexity"] + eff["LightGBM"]["complexity"]
                               + eff["NN"]["complexity"] + meta.n_estimators * 2 ** 3,
                               acc=acc10(yte, pte),
                               size=eff["XGBoost"]["size"] + eff["LightGBM"]["size"] + eff["NN"]["size"] + model_bytes(meta))
        R["efficiency"] = eff
        print("eff", eff, flush=True)
    json.dump(R, open(f"{OUT}/area_main.json", "w"), indent=1)

pd.DataFrame({k: v for k, v in preds.items()}).assign(
    **{c: dte[c].values for c in RAW_AREA + ["Type", "Family", "MBIST Area"]}
).to_csv(f"{OUT}/area_test_predictions.csv", index=False)
print("done", flush=True)
