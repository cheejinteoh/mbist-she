"""Area generalization: random vs duplicate-grouped CV, leave-one-memory-family-out,
leave-one-clock-domain-count-out, and extrapolation in memory count.
Baseline hyperparameters are those tuned on the main training partition."""
import json, sys, numpy as np
from sklearn.model_selection import KFold, GroupKFold
from common import *
from models_area import *

set_seeds()
OUT = sys.argv[1]
P = json.load(open(f"{OUT}/area_main.json"))["params"]
df = load_area(); idx = np.arange(len(df)); y = df["MBIST Area"].values
MODELS = ["LR|FE", "PolyReg|FE", "KNN|FE", "GBR|FE", "RF|FE", "XGBoost|FE", "LightGBM|FE", "MLP|FE",
          "RegimeLR", "Proposed"]
def mk(name):
    if name == "RegimeLR": return RegimeLR()
    if name == "Proposed": return StackedArea(fe=True)
    nm, tag = name.split("|"); return Baseline(nm, tag == "FE", P[name])

def run(tag, splits, models=MODELS):
    out = {}
    def rec(db, p):
        r = metrics(db["MBIST Area"].values, p); t = db["Type"].values
        r["Acc10_SRAM"] = acc10(db["MBIST Area"].values[t == "SRAM"], p[t == "SRAM"]) if (t == "SRAM").any() else None
        r["Acc10_RF"] = acc10(db["MBIST Area"].values[t == "RF"], p[t == "RF"]) if (t == "RF").any() else None
        return r
    for name in models:
        folds, folds2 = [], []
        for a, b in splits:
            m = mk(name).fit(df.iloc[a].reset_index(drop=True)); db = df.iloc[b].reset_index(drop=True)
            if name == "Proposed":
                P = m.base_preds(db)
                folds.append(rec(db, m.predict(db, P=P))); folds2.append(rec(db, m.predict(db, subset=(0, 1), P=P)))
            else:
                folds.append(rec(db, m.predict(db)))
        for nm, fl in [(name, folds)] + ([("Proposed-noNN", folds2)] if folds2 else []):
            acc = [f["Acc10"] for f in fl]
            out[nm] = {"acc_mean": float(np.mean(acc)), "acc_std": float(np.std(acc)),
                       "mape_mean": float(np.mean([f["MAPE"] for f in fl])), "folds": fl}
            print(tag, nm, round(out[nm]["acc_mean"], 2), "+-", round(out[nm]["acc_std"], 2), flush=True)
    return out

PART = sys.argv[2] if len(sys.argv) > 2 else "all"
R = {}
def dump(): json.dump(R, open(f"{OUT}/area_robust_{PART}.json", "w"), indent=1)
fam = df["Family"].values; clk = df["No. of Clock Domains"].values; inc = df["Included"].values
R["family_counts"] = {f: int((fam == f).sum()) for f in sorted(set(fam))}
R["extrap_counts"] = [int((inc <= 40).sum()), int((inc > 40).sum())]
if PART in ("cv", "all"):
    R["random5"] = run("random5", list(KFold(5, shuffle=True, random_state=SEED).split(idx))); dump()
    R["grouped5"] = run("grouped5", list(GroupKFold(5).split(idx, groups=df["Config"]))); dump()
if PART in ("family", "all"):
    R["lofo_family"] = {}
    for f in sorted(set(fam)):
        R["lofo_family"][f] = run("lofo-" + f, [(idx[fam != f], idx[fam == f])]); dump()
if PART in ("clk", "all"):
    R["lofo_clk"] = {}
    for c in [1, 2, 3]:
        R["lofo_clk"][c] = run(f"lofo-clk{c}", [(idx[clk != c], idx[clk == c])]); dump()
    R["extrap_inc40"] = run("extrap-inc>40", [(idx[inc <= 40], idx[inc > 40])]); dump()
print("done")
