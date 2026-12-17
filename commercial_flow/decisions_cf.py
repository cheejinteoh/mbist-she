"""Decision-level evaluation of SHE on the commercial-flow test partition (Section 5.5 of the article).
Input : results/she_test_predictions.csv written by `run_she.py results main` (measured area, SHE estimate,
        applicability-domain flag, memory type, and the 90% Mondrian conformal interval).
Output: results/decisions_cf.json
(1) Keep-out reservation: share of designs whose measured MBIST area exceeds the reserved area when the
    reservation is the point estimate or the upper end of the 90% interval, and the over-reservation.
(2) Estimate-or-synthesize: accept an estimate when it is inside the applicability domain and its 90%
    interval half-width is at most tau; otherwise synthesize. Share of synthesis runs avoided and accuracy."""
import json, sys
import numpy as np, pandas as pd
src = sys.argv[1] if len(sys.argv) > 1 else "results/she_test_predictions.csv"
d = pd.read_csv(src); y = d["MBIST Area"].values; p = d["SHE"].values; lo = d["lo90"].values; hi = d["hi90"].values
out = {"n": int(len(d)), "reserve": {}, "select": {}}
for t in ["SRAM", "RF", "all"]:
    k = np.ones(len(d), bool) if t == "all" else (d.Type == t).values
    out["reserve"][t] = dict(n=int(k.sum()), under_point=100 * float((y[k] > p[k]).mean()), under_hi90=100 * float((y[k] > hi[k]).mean()),
                             over_med_pct=100 * float(np.median(hi[k] / y[k] - 1)), over_med_um2=float(np.median(hi[k] - y[k])),
                             over_p90_um2=float(np.percentile(hi[k] - y[k], 90)))
hw = (hi - lo) / 2 / p; ok = np.abs(p - y) / y <= 0.10
for tau in (0.02, 0.05, 0.10):
    a = d.in_domain.values.astype(bool) & (hw <= tau)
    out["select"][str(tau)] = dict(accepted=100 * float(a.mean()), acc_accepted=100 * float(ok[a].mean()), acc_routed_if_estimated=100 * float(ok[~a].mean()),
                                   workflow_acc=100 * float((ok & a).sum() + (~a).sum()) / len(d))
json.dump(out, open("results/decisions_cf.json", "w"), indent=1); print(json.dumps(out, indent=1))
