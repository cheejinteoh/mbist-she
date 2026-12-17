"""Leave-one-out evaluation of the semantic port classifier (character 1-3-gram counts + class-balanced
logistic regression, Section 4.6) vs. substring name heuristics.
Inputs (not released, see DATA_SCHEMA.md), in MBIST_DATA_DIR (default: data/):
  verilog_signals.json  list of {"code": <port name>, "label": <role>}
  macro_ports.json      list of the port names declared in the memory macro's library view (TCD)
The output reports only counts, scores, and (true role, predicted role) pairs; no port names are written."""
import json, sys, numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_fscore_support, confusion_matrix, accuracy_score
import os
DATA = os.environ.get("MBIST_DATA_DIR", "data")
d = json.load(open(os.path.join(DATA, "verilog_signals.json"))); X = [x["code"].lower() for x in d]; y = [x["label"] for x in d]
macro = {n.lower() for n in json.load(open(os.path.join(DATA, "macro_ports.json")))}
L = ["clock", "address", "data_in", "data_out", "other"]
pred = []
for i in range(len(X)):
    tr = [j for j in range(len(X)) if j != i]
    v = CountVectorizer(analyzer="char", ngram_range=(1, 3)).fit([X[j] for j in tr])
    m = LogisticRegression(class_weight="balanced", random_state=42, max_iter=1000).fit(v.transform([X[j] for j in tr]), [y[j] for j in tr])
    pred.append(m.predict(v.transform([X[i]]))[0])
def rule(n):  # substring heuristics previously used for bit-width extraction
    if "clk" in n: return "clock"
    if "addr" in n or "address" in n or n == "a": return "address"
    if "data_in" in n or n == "d": return "data_in"
    if "data_out" in n or n == "q": return "data_out"
    return "other"
rp = [rule(n) for n in X]
out = {"n": len(X), "support": {l: y.count(l) for l in L}}
for nm, p in [("classifier_loocv", pred), ("name_heuristics", rp)]:
    P, Rr, F, S = precision_recall_fscore_support(y, p, labels=L, zero_division=0)
    out[nm] = {"accuracy": accuracy_score(y, p), "macroF1": float(np.mean(F)),
               "per_class": {l: dict(P=float(P[k]), R=float(Rr[k]), F1=float(F[k]), n=int(S[k])) for k, l in enumerate(L)},
               "confusion": confusion_matrix(y, p, labels=L).tolist(),
               "errors": [dict(true=y[i], pred=p[i], macro_port=X[i] in macro) for i in range(len(X)) if y[i] != p[i]]}
# subsets: ports declared in the memory macro's TCD (library view exists) vs. all other names
for nm, p in [("classifier_loocv", pred), ("name_heuristics", rp)]:
    for sub, sel in [("macro_ports", [i for i in range(len(X)) if X[i] in macro]),
                     ("non_macro_ports", [i for i in range(len(X)) if X[i] not in macro])]:
        out[nm][sub] = {"n": len(sel), "accuracy": float(np.mean([p[i] == y[i] for i in sel]))}
json.dump(out, open(sys.argv[1] + "/ports.json", "w"), indent=1)
print(json.dumps({nm: {k: out[nm][k] for k in ["accuracy", "macroF1", "macro_ports", "non_macro_ports"]} for nm in ["classifier_loocv", "name_heuristics"]}, indent=1))
