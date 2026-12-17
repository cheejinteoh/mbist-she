"""Data-driven structure discovery for the structural model of SHE.
Forward selection over a library of hardware-unit x geometry terms (hybrid.LIBRARY), validated by
leave-one-regime-out error, replaces the handcrafted term set. Evaluated on protocols E1-E5.
usage: python run_discover.py results {terms|e1e2|e3|e4e5}"""
import json, sys, collections, os
import numpy as np
from sklearn.model_selection import train_test_split, GroupKFold
from common import *
from hybrid import GatedHybrid, StructuralArea, discover_terms, LIBRARY, HANDCRAFTED

OUT, PART = sys.argv[1], sys.argv[2]
df = load_area(); idx = np.arange(len(df))
tr, te = train_test_split(idx, test_size=0.2, random_state=SEED)
fam, clk, inc = df.Family.values, df["No. of Clock Domains"].values, df.Included.values
f_out = f"{OUT}/she_disc_{PART}.json"; R = json.load(open(f_out)) if os.path.exists(f_out) else {}

if PART == "terms":
    R["library_size"] = len(LIBRARY); R["handcrafted"] = HANDCRAFTED; R["full"] = {}; R["bootstrap"] = {}
    for t, g in df.groupby("Type"):
        R["full"][t] = discover_terms(g)
        cnt = collections.Counter(); B = 40; rng = np.random.default_rng(0)
        for b in range(B):
            cnt.update(discover_terms(g.iloc[rng.choice(len(g), len(g), replace=True)].reset_index(drop=True)))
        R["bootstrap"][t] = {k: v / B for k, v in cnt.most_common()}
        print(t, R["full"][t], R["bootstrap"][t], flush=True)
    s = StructuralArea(terms="discover").fit(df); h = StructuralArea().fit(df); y = df["MBIST Area"].values
    R["fit_all"] = {"disc_mare": float(np.mean(np.abs(s.predict(df) / y - 1))), "hand_mare": float(np.mean(np.abs(h.predict(df) / y - 1)))}
else:
    SPL = {}
    if PART == "e1e2":
        SPL["main"] = [(tr, te)]; SPL["grouped5"] = list(GroupKFold(5).split(idx, groups=df.Config))
    if PART == "e3":
        for f in sorted(set(fam)):
            if f.startswith("SRAM"): SPL[f"lofo_{f}"] = [(idx[fam != f], idx[fam == f])]
    if PART == "e4e5":
        for c in [1, 2, 3]: SPL[f"lofo_clk{c}"] = [(idx[clk != c], idx[clk == c])]
        SPL["extrap_inc40"] = [(idx[inc <= 40], idx[inc > 40])]
    for k, sp in SPL.items():
        if k in R: continue
        acc = {"SHE-D": [], "struct-D": [], "struct-hand": [], "terms": []}
        for a, b in sp:
            da, db = df.iloc[a].reset_index(drop=True), df.iloc[b].reset_index(drop=True); y = db["MBIST Area"].values
            m = GatedHybrid((0, 1), terms="discover").fit(da)
            acc["SHE-D"].append(acc10(y, m.predict(db))); acc["struct-D"].append(acc10(y, m.st.s.predict(db)))
            acc["struct-hand"].append(acc10(y, StructuralArea().fit(da).predict(db))); acc["terms"].append(m.st.s.sel)
        R[k] = {m_: (float(np.mean(v)) if m_ != "terms" else v) for m_, v in acc.items()}
        print(k, {m_: v for m_, v in R[k].items() if m_ != "terms"}, flush=True)
        json.dump(R, open(f_out, "w"), indent=1)
json.dump(R, open(f_out, "w"), indent=1)
print("done", PART)
