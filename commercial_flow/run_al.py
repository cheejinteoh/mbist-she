"""Pool-based active learning: which design variants should be synthesized next?
Pool = training partition (labels revealed only when selected); evaluation on the fixed test partition.
usage: python run_al.py results {random|uncertainty|domain|coverage}"""
import json, sys
import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
from common import *
from hybrid import GatedHybrid

OUT, STRAT = sys.argv[1], sys.argv[2]
df = load_area(); idx = np.arange(len(df))
tr, te = train_test_split(idx, test_size=0.2, random_state=SEED)
dte = df.iloc[te].reset_index(drop=True); yte = dte["MBIST Area"].values
N0, B, NMAX, SEEDS = 25, 25, 400, [0, 1, 2]

def uncertainty(model, d):
    """Disagreement between the base learners and the structural model (log scale)."""
    st = model.st
    P = st._base_preds(d, st.s, st.prep, st.models)            # columns: XGBoost, LightGBM (log area)
    ls = np.log(st.s.predict(d))
    return np.std(np.c_[P, ls], axis=1)

res = {}
for sd in SEEDS:
    rng = np.random.default_rng(sd)
    lab = list(rng.choice(tr, size=N0, replace=False)); pool = [i for i in tr if i not in set(lab)]
    curve = []
    while True:
        d = df.iloc[lab].reset_index(drop=True); m = GatedHybrid((0, 1)).fit(d)
        curve.append({"n": len(lab), "acc": acc10(yte, m.predict(dte)),
                      "acc_sram": acc10(yte[dte.Type == "SRAM"], m.predict(dte)[dte.Type.values == "SRAM"]),
                      "acc_rf": acc10(yte[dte.Type == "RF"], m.predict(dte)[dte.Type.values == "RF"]),
                      "regimes": len(set(zip(d.Type, d["No. of Clock Domains"])))})
        print(STRAT, sd, curve[-1], flush=True)
        if len(lab) >= NMAX: break
        dp = df.iloc[pool].reset_index(drop=True)
        if STRAT == "random":
            pick = list(rng.choice(len(pool), size=B, replace=False))
        elif STRAT == "coverage":                                 # greedy k-center in standardized configuration space
            Zall = (df[RAW_AREA].values - df[RAW_AREA].values.mean(0)) / df[RAW_AREA].values.std(0)
            Zp, Zl = Zall[pool], Zall[lab]
            dmin = np.min(((Zp[:, None, :] - Zl[None, :, :]) ** 2).sum(-1), axis=1)
            pick = []
            for _ in range(B):
                j = int(np.argmax(dmin)); pick.append(j)
                dmin = np.minimum(dmin, ((Zp - Zp[j]) ** 2).sum(-1)); dmin[pick] = -1

        else:
            score = uncertainty(m, dp)
            if STRAT == "domain":                                # out-of-domain candidates first
                score = score + 10.0 * (~m.in_domain(dp))
            order = np.argsort(-score); pick, seen = [], set()
            for j in order:                                       # one sample per configuration per batch
                c = dp.Config.values[j]
                if c in seen: continue
                pick.append(j); seen.add(c)
                if len(pick) == B: break
        chosen = [pool[j] for j in pick]
        lab += chosen; cs = set(chosen); pool = [i for i in pool if i not in cs]
    res[sd] = curve
    json.dump(res, open(f"{OUT}/al_{STRAT}.json", "w"), indent=1)
print("done", STRAT)
