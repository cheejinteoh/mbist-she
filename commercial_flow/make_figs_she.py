"""SHE figures of the supplement (conformal intervals, learning curves and generalization, active learning), at final
print size in the shared style (paperstyle.py). usage: python make_figs_she.py results <figure dir>"""
import json, sys, os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("pdf")
import matplotlib.pyplot as plt
import paperstyle as ps
from paperstyle import W, MODEL, INK, MUTED

RES, FIG = sys.argv[1], sys.argv[2]; os.makedirs(FIG, exist_ok=True)
ps.setup()
def save(fig, name): ps.save(fig, f"{FIG}/{name}.pdf")

# ------------------------------------------------------------------ Fig. S5: conformal intervals
P = pd.read_csv(f"{RES}/she_test_predictions.csv")
fig, ax = plt.subplots(1, 2, figsize=(W, 2.5))
for a, (t, col, step) in zip(ax, [("SRAM", MODEL["Stack"][0], 2), ("RF", MODEL["SHE"][0], 1)]):
    dall = P[P.Type == t]
    cov = 100 * ((dall["MBIST Area"] >= dall.lo90) & (dall["MBIST Area"] <= dall.hi90)).mean()
    d = dall.sort_values("MBIST Area").reset_index(drop=True).iloc[::step]
    x = np.arange(len(d)); y = d["MBIST Area"].values; p = d["SHE"].values
    a.fill_between(x, d.lo90, d.hi90, color=col, alpha=0.16, lw=0, step="mid", label="90% interval")
    a.vlines(x, d.lo90, d.hi90, color=col, alpha=0.35, lw=0.6)
    a.plot(x, p, "o", ms=1.8, color=col, mec="none", label="SHE estimate")
    out = (y < d.lo90) | (y > d.hi90)
    a.plot(x[~out], y[~out], "_", ms=3, color=MUTED, mew=0.6, label="measured (inside)")
    a.plot(x[out], y[out], "x", ms=3.2, color=INK, mew=0.9, label="measured (outside)")
    a.set_yscale("log"); a.set_xlabel(f"{t}-based test samples (sorted)"); a.set_ylabel(r"MBIST area ($\mu$m$^2$)")
    ps.grid(a, axis="y"); ps.title(a, f"({'a' if t == 'SRAM' else 'b'}) {t}: coverage {cov:.1f}%")
ax[1].legend(loc="upper left", fontsize=6.6, markerscale=2)
fig.tight_layout(w_pad=1.5); save(fig, "fig_intervals")

# ------------------------------------------------------------------ Fig. S6: learning curves + generalization
L = json.load(open(f"{RES}/she_lc.json")); S = json.load(open(f"{RES}/she_robust.json"))
fig, ax = plt.subplots(1, 2, figsize=(W, 2.6), gridspec_kw={"width_ratios": [1, 1.25]})
sizes = [int(s) for s in L["lc"].keys()]
for m, key, lab in [("SHE", "SHE", "SHE"), ("learned_only", "Stack", "learned stack"), ("struct_only", "Struct", "structural model"), ("GBR", "GBR", "tuned GBR")]:
    mu = np.array([L["lc"][str(n)][m]["mean"] for n in sizes]); sd = np.array([L["lc"][str(n)][m]["std"] for n in sizes])
    col, mk, _ = MODEL[key]
    ax[0].fill_between(sizes, mu - sd, mu + sd, color=col, alpha=0.12, lw=0)
    ps.model_line(ax[0], sizes, mu, key, label=lab, hollow=(key == "GBR"))
ax[0].set_xscale("log"); ax[0].set_xlabel("Labeled training variants"); ax[0].set_ylabel(r"Test accuracy within $\pm$10% (%)")
ax[0].set_ylim(20, 102); ps.grid(ax[0]); ax[0].legend(loc="lower right", fontsize=6.6, ncol=2, columnspacing=0.8)
ps.title(ax[0], "(a) Data efficiency")
conds = [("grouped5", "grouped CV"), ("extrap_inc40", "> 40 memories"), ("lofo_clk1", "1 clock domain"), ("lofo_clk2", "2 clock domains"),
         ("lofo_clk3", "3 clock domains"), ("lofo_SRAM-128x16", "128×16 family"), ("lofo_SRAM-128x32", "128×32 family"), ("lofo_SRAM-512x8", "512×8 family")]
x = np.arange(len(conds)); w = 0.38
for j, (m, key, lab) in enumerate([("learned_only", "Stack", "learned stack only"), ("SHE", "SHE", "SHE")]):
    v = [S[c][m]["acc_mean"] for c, _ in conds]; col = MODEL[key][0]
    ps.gradient_bar(ax[1], x + (j - 0.5) * (w + 0.02), v, w, col, label=lab)
    for xi, vi in zip(x, v):
        if vi < 3: ax[1].text(xi + (j - 0.5) * (w + 0.02), vi + 1.5, f"{vi:.0f}", ha="center", va="bottom", fontsize=6, color=MUTED)
ax[1].set_xticks(x); ax[1].set_xticklabels([l for _, l in conds], fontsize=6.5, rotation=35, ha="right", rotation_mode="anchor"); ax[1].tick_params(axis="x", length=0)
ax[1].set_xlabel("Held-out condition", fontsize=7.5); ax[1].set_xlim(-0.6, len(conds) - 0.4)
ax[1].set_ylabel(r"Accuracy within $\pm$10% (%)"); ax[1].set_ylim(0, 105); ps.grid(ax[1], axis="y")
ax[1].legend(loc="upper center", ncol=2, fontsize=6.8, bbox_to_anchor=(0.5, 1.15)); ax[1].set_title("(b) Generalization", fontsize=8, pad=18, loc="left")
fig.tight_layout(w_pad=1.2); save(fig, "fig_learning_cf")
print("she figures written")

# ------------------------------------------------------------------ Fig. S7: active learning
if all(os.path.exists(f"{RES}/al_{s}.json") for s in ["random", "uncertainty", "domain", "coverage"]):
    fig, ax = plt.subplots(1, 2, figsize=(W, 2.5))
    for s, col, mk, lab in [("random", "#3A3F47", "o", "random"), ("uncertainty", MODEL["Stack"][0], "s", "uncertainty"),
                            ("domain", MODEL["GBR"][0], "v", "domain-first"), ("coverage", MODEL["SHE"][0], "^", "coverage (k-center)")]:
        A = json.load(open(f"{RES}/al_{s}.json")); curves = list(A.values()); ns = [c["n"] for c in curves[0]]
        for a_, key in zip(ax, ["acc", "acc_rf"]):
            M = np.array([[c[key] for c in cv] for cv in curves]); mu, sd = M.mean(0), M.std(0)
            a_.fill_between(ns, mu - sd, mu + sd, color=col, alpha=0.10, lw=0)
            a_.plot(ns, mu, marker=mk, ms=3.2, color=col, lw=1.2, mec="white", mew=0.5, label=lab)
    for a_, t in zip(ax, ["(a) All test samples", "(b) RF-based test samples"]):
        a_.set_xlabel("Labeled (synthesized) variants"); a_.set_ylabel(r"Accuracy within $\pm$10% (%)"); ps.title(a_, t); ps.grid(a_)
    ax[0].legend(loc="lower right", fontsize=6.8)
    fig.tight_layout(w_pad=1.5); save(fig, "fig_al")
    print("al figure written")
