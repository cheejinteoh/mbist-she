"""Commercial-flow data figures of the article and supplement, at final print size (8 pt text), in the shared style
(paperstyle.py). usage: python make_figs.py results <figure dir>"""
import json, sys, os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("pdf")
import matplotlib.pyplot as plt
from common import *
import paperstyle as ps
from paperstyle import W, MODEL, CLK, CAT, INK, MUTED, SPINE

RES, FIG = sys.argv[1], sys.argv[2]; os.makedirs(FIG, exist_ok=True)
ps.setup()
def save(fig, name): ps.save(fig, f"{FIG}/{name}.pdf")

df = load_area(); tt = load_tt()

# ------------------------------------------------------------------ Fig. 4: regime structure
fig, ax = plt.subplots(1, 2, figsize=(W, 3.05))
m = (df["Family"].str.endswith("128x16")) & (df["Included"] > 3)
for t, ls, mk in [("SRAM", "-", "o"), ("RF", (0, (3, 1.6)), "s")]:
    for c in [1, 2, 3]:
        g = df[m & (df.Type == t) & (df["No. of Clock Domains"] == c)].sort_values("Included")
        ax[0].plot(g["Included"], g["MBIST Area"], ls=ls, marker=mk, ms=2.6, lw=1.0, color=CLK[c], mec="white", mew=0.3, label=f"{t}, {c} clk")
ax[0].set_yscale("log"); ax[0].set_xlabel("MBIST-included memories"); ax[0].set_ylabel(r"MBIST area ($\mu$m$^2$)")
ax[0].legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.2), columnspacing=0.8, handlelength=2.2, fontsize=6.6)
ps.grid(ax[0]); ps.title(ax[0], r"(a) $128\times16$ family, all regimes")
fams = ["SRAM-64x8", "SRAM-64x16", "SRAM-128x8", "SRAM-128x16", "SRAM-128x32", "SRAM-512x8"]
for k, f in enumerate(fams):
    g = df[(df.Family == f) & (df["No. of Clock Domains"] == 1) & (df["Included"] > 3)]
    g = g[g["Excluded Memories"] == g["Excluded Memories"].min()].sort_values("Included")
    b = np.polyfit(g["Included"], g["MBIST Area"], 1)
    r2 = 1 - np.sum((np.polyval(b, g["Included"]) - g["MBIST Area"]) ** 2) / np.sum((g["MBIST Area"] - g["MBIST Area"].mean()) ** 2)
    ps.soft_scatter(ax[1], g["Included"], g["MBIST Area"] / 1e3, CAT[k], s=8)
    ax[1].plot(g["Included"], np.polyval(b, g["Included"]) / 1e3, "-", lw=1.0, color=CAT[k],
               label=f"{f.split('-')[1].replace('x', chr(215))}: {b[0]:.1f}, $R^2$={r2:.4f}")
ax[1].set_xlabel("MBIST-included SRAMs"); ax[1].set_ylabel(r"MBIST area ($10^3\,\mu$m$^2$)")
ax[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, handlelength=1.4, fontsize=6.5, columnspacing=0.8,
             title=r"family: slope ($\mu$m$^2$ per memory), $R^2$", title_fontsize=6.5)
ps.grid(ax[1]); ps.title(ax[1], "(b) SRAM families, one clock domain")
fig.tight_layout(w_pad=1.5); save(fig, "fig_regimes")

# ------------------------------------------------------------------ Fig. 5: global-linear residuals + H^2
NL = json.load(open(f"{RES}/nonlin.json"))
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold
P = np.zeros(len(df)); y = df["MBIST Area"].values
for a, b in KFold(5, shuffle=True, random_state=SEED).split(df):
    P[b] = LinearRegression().fit(df.iloc[a][RAW_AREA], y[a]).predict(df.iloc[b][RAW_AREA])
fig, ax = plt.subplots(1, 2, figsize=(W, 2.75), gridspec_kw={"width_ratios": [1, 1.15]})
lo, hi = 5, 6e4; xx = np.logspace(np.log10(120), np.log10(hi), 60)   # band only where the symlog axis is logarithmic
ps.gradient_band(ax[0], xx, xx * 0.9, xx * 1.1)
ax[0].plot([lo, hi], [lo, hi], color=MUTED, lw=0.7, zorder=1)
for t, mk in [("SRAM", "o"), ("RF", "s")]:
    for c in [1, 2, 3]:
        s = (df.Type == t) & (df["No. of Clock Domains"] == c)
        ps.soft_scatter(ax[0], y[s], P[s], CLK[c], marker=mk, s=5, alpha=0.7, label=f"{t}, {c} clk")
ax[0].set_xscale("log"); ax[0].set_yscale("symlog", linthresh=100); ax[0].set_xlim(lo, hi)
ax[0].set_xlabel(r"Measured MBIST area ($\mu$m$^2$)"); ax[0].set_ylabel(r"Global linear fit ($\mu$m$^2$)")
ax[0].legend(ncol=3, fontsize=6.5, loc="upper center", bbox_to_anchor=(0.45, -0.27), markerscale=1.8, handletextpad=0.2, columnspacing=0.6)
ps.title(ax[0], "(a) Global linear model (5-fold CV)")
H = list(NL["H2_pairwise"].items())[:8]
lab = [k.replace("No. of ", "").replace("Size of Address", "Address depth").replace("Total Memories", "Total mem.")
        .replace("Excluded Memories", "Excluded").replace("Clock Domains", "Clock domains").replace("Data Width", "Data width").replace(" x ", " × ") for k, _ in H][::-1]
vals = [v for _, v in H][::-1]
ps.gradient_bar(ax[1], np.arange(len(H)), vals, 0.66, MODEL["Stack"][0], horizontal=True)
ax[1].set_yticks(range(len(H))); ax[1].set_yticklabels(lab, fontsize=7); ax[1].tick_params(axis="y", length=0)
ax[1].set_xlabel(r"Pairwise interaction strength $H^2_{jk}$")
for i, v in enumerate(vals): ax[1].text(v + 0.001, i, f"{v:.3f}", va="center", fontsize=6.8, color=INK)
ax[1].set_xlim(0, max(vals) * 1.22); ax[1].set_ylim(-0.6, len(H) - 0.4); ps.grid(ax[1], axis="x"); ps.title(ax[1], "(b) Pairwise interactions")
fig.tight_layout(w_pad=1.2); save(fig, "fig_nonlin")

# ------------------------------------------------------------------ Fig. S2: correlation matrices (with targets)
def heat(ax, M, labels, title):
    im = ax.imshow(M, cmap=ps.DIVERGING, vmin=-1, vmax=1)
    ax.set_xticks(range(len(labels))); ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=7); ax.set_yticklabels(labels, fontsize=7)
    ax.tick_params(length=0)
    for i in range(len(labels)):
        for j in range(len(labels)):
            v = round(float(M[i, j]), 1); v = 0.0 if v == 0 else v
            ax.text(j, i, f"{v:.1f}".replace("-", "−"), ha="center", va="center", fontsize=6.2, color="white" if abs(M[i, j]) > 0.62 else INK)
    ax.set_xticks(np.arange(-0.5, len(labels)), minor=True); ax.set_yticks(np.arange(-0.5, len(labels)), minor=True)
    ax.grid(which="minor", color="white", lw=1.2); ax.tick_params(which="minor", length=0)
    ps.title(ax, title); ax.spines[:].set_visible(False)
    return im
A = df[RAW_AREA].assign(**{"log area": np.log1p(df["MBIST Area"])})
la = ["SRAM", "RF", "Total mem.", "Excluded", "Clock dom.", "Addr. depth", "Data width", "log area"]
T = tt[RAW_TT].assign(**{"N = rows x cols": tt["Row_x_Col"], "log cycles": np.log1p(tt["Test Cycle"])})
lt = ["Rows", "Columns", "Write ports", "Read ports", r"$N$", "log cycles"]
fig, ax = plt.subplots(1, 2, figsize=(W, 3.1), gridspec_kw={"width_ratios": [8, 6], "wspace": 0.62})
heat(ax[0], A.corr(method="spearman").values, la, "(a) Area dataset")
im = heat(ax[1], T.corr(method="spearman").values, lt, "(b) Test-time dataset")
cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02, ticks=[-1, -0.5, 0, 0.5, 1]); cb.ax.tick_params(labelsize=7, length=2, color=SPINE); cb.outline.set_visible(False)
save(fig, "fig_corr")

# ------------------------------------------------------------------ Fig. 7: test-cycle law + extrapolation
TTR = json.load(open(f"{RES}/tt_main.json"))
fig, ax = plt.subplots(1, 2, figsize=(W, 2.35))
n = np.logspace(np.log10(3), np.log10(8e4), 50)
for mp, mk, col, lab, k in [(0, "o", MODEL["Stack"][0], "single-port (1W/1R)", 1), (1, "^", MODEL["SHE"][0], "multi-port (2W or 2R)", 2)]:
    g = tt[tt.MultiPort == mp].drop_duplicates(["Row", "Column", "No. of Write Port", "No. of Read Port"])
    ps.soft_scatter(ax[0], g["Row_x_Col"], g["Test Cycle"], col, marker=mk, s=12, label=lab)
    ax[0].plot(n, k * (13 * n + 36), ls="-" if k == 1 else (0, (4, 2)), color=col, lw=0.9, zorder=2, label=r"$C=13N+36$" if k == 1 else r"$C=2(13N+36)$")
ax[0].set_xscale("log"); ax[0].set_yscale("log"); ax[0].set_xlabel(r"Addressable words $N$ = rows $\times$ columns")
ax[0].set_ylabel("Test cycles $C$"); ax[0].legend(loc="upper left", fontsize=6.8); ps.grid(ax[0]); ps.title(ax[0], "(a)")
from run_tt_helpers import fit_extrapolation
ext = fit_extrapolation(tt, TTR["proposed"]["FE"]["xgb_params"], TTR["params"]["GBR|FE"])
xs = np.logspace(np.log10(3000), np.log10(9e4), 40)
ps.gradient_band(ax[1], xs, np.full_like(xs, 0.9), np.full_like(xs, 1.1))
for nm, key, lab in [("ClosedForm", "Struct", "structured linear (OLS)"), ("GBR", "GBR", "tuned GBR"), ("Proposed", "Stack", "stacked ensemble")]:
    d = ext[nm]; col, mk, _ = MODEL[key]
    ps.soft_scatter(ax[1], d["N"], d["ratio"], col, marker=mk, s=34 if nm == "GBR" else 12, hollow=(nm == "GBR"), label=lab, zorder=4 if nm == "GBR" else 3)
ax[1].axvline(4096, color=MUTED, lw=0.7, ls=(0, (1, 1.5)))
ax[1].text(4096 * 1.08, 1.45, r"$\leftarrow$ training range ($N\leq$4096)", fontsize=6.6, va="center", color=MUTED)
ax[1].set_xscale("log"); ax[1].set_yscale("log"); ax[1].set_ylim(0.03, 2.2); ax[1].set_xlim(3000, 9e4)
from matplotlib.ticker import FixedLocator, FixedFormatter, NullFormatter
ax[1].xaxis.set_major_locator(FixedLocator([4096, 1e4, 3e4, 6e4])); ax[1].xaxis.set_major_formatter(FixedFormatter(["4,096", "10,000", "30,000", "60,000"])); ax[1].xaxis.set_minor_formatter(NullFormatter())
ax[1].set_xlabel(r"Addressable words $N$ (held out: $N>4096$)"); ax[1].set_ylabel("Predicted / measured cycles")
ax[1].legend(loc="lower left", fontsize=6.6, bbox_to_anchor=(0.12, 0.0)); ps.grid(ax[1]); ps.title(ax[1], "(b)")
fig.tight_layout(w_pad=1.5); save(fig, "fig_testcycles")

# ------------------------------------------------------------------ Fig. S3: ablation
AR = json.load(open(f"{RES}/area_main.json"))
fig, ax = plt.subplots(1, 2, figsize=(W, 2.45), gridspec_kw={"width_ratios": [4, 3]})
def bars(a, abl, keys, labels, title):
    x = np.arange(len(keys)); w = 0.36
    for j, (tag, col, lab) in enumerate([("FE", MODEL["Stack"][0], "with feature engineering"), ("raw", MODEL["XGBoost"][0], "without feature engineering")]):
        v = [abl[tag][k] for k in keys]
        ps.gradient_bar(a, x + (j - 0.5) * (w + 0.03), v, w, col, label=lab)
        for xi, vi in zip(x + (j - 0.5) * (w + 0.03), v):
            if vi > 25: a.text(xi, vi - 3, f"{vi:.1f}", ha="center", va="top", rotation=90, fontsize=6.5, color=ps.ON_BAR, fontweight="bold")
            else: a.text(xi, vi + 2, f"{vi:.1f}", ha="center", va="bottom", rotation=90, fontsize=6.5, color=INK)
    a.set_xticks(x); a.set_xticklabels(labels, fontsize=7); a.tick_params(axis="x", length=0); a.set_ylim(0, 108); a.set_xlim(-0.6, len(keys) - 0.4)
    a.set_ylabel(r"Test accuracy within $\pm$10% (%)"); ps.grid(a, axis="y"); ps.title(a, title)
bars(ax[0], AR["ablation"], ["Full", "No XGBoost", "No LightGBM", "No NN"], ["Full", "w/o\nXGBoost", "w/o\nLightGBM", "w/o\nNN"], "(a) MBIST area")
bars(ax[1], TTR["ablation"], ["Full", "No XGBoost", "No LightGBM"], ["Full", "w/o\nXGBoost", "w/o\nLightGBM"], "(b) MBIST test cycles")
h_, l_ = ax[0].get_legend_handles_labels()
fig.legend(h_, l_, loc="upper center", ncol=2, fontsize=7, bbox_to_anchor=(0.5, 1.02))
fig.tight_layout(w_pad=1.2, rect=(0, 0, 1, 0.92)); save(fig, "fig_ablation")

# ------------------------------------------------------------------ Fig. 6: predicted vs measured (test partition)
pa = pd.read_csv(f"{RES}/area_test_predictions.csv"); pt = pd.read_csv(f"{RES}/tt_test_predictions.csv")
pa["SHE"] = pd.read_csv(f"{RES}/she_test_predictions.csv")["SHE"].values
fig, ax = plt.subplots(1, 2, figsize=(W, 2.45))
lo, hi = 8, 6e4; xx = np.logspace(np.log10(lo), np.log10(hi), 60)
ps.gradient_band(ax[0], xx, xx * 0.9, xx * 1.1, label=r"$\pm$10%")
ax[0].plot([lo, hi], [lo, hi], color=MUTED, lw=0.7, zorder=1)
for t, mk, col in [("SRAM", "o", MODEL["Stack"][0]), ("RF", "s", MODEL["SHE"][0])]:
    s = pa.Type == t
    ps.soft_scatter(ax[0], pa["MBIST Area"][s], pa["SHE"][s], col, marker=mk, s=9, alpha=0.8, label=f"{t}-based variants")
ax[0].set_xscale("log"); ax[0].set_yscale("log"); ax[0].set_xlim(lo, hi); ax[0].set_ylim(lo, hi)
ax[0].set_xlabel(r"Measured MBIST area ($\mu$m$^2$)"); ax[0].set_ylabel(r"SHE estimate ($\mu$m$^2$)")
ax[0].legend(loc="upper left", markerscale=1.6); ps.grid(ax[0]); ps.title(ax[0], "(a)")
lo, hi = 50, 3e6; xx = np.logspace(np.log10(lo), np.log10(hi), 60)
ps.gradient_band(ax[1], xx, xx * 0.9, xx * 1.1)
ax[1].plot([lo, hi], [lo, hi], color=MUTED, lw=0.7, zorder=1)
ps.soft_scatter(ax[1], pt["Test Cycle"], pt["Proposed|FE"], MODEL["Stack"][0], marker="s", s=12, label="stacked ensemble")
ps.soft_scatter(ax[1], pt["Test Cycle"], pt["ClosedForm|struct"], MODEL["Struct"][0], marker="^", s=18, hollow=True, label="structured linear (OLS)")
ax[1].set_xscale("log"); ax[1].set_yscale("log"); ax[1].set_xlim(lo, hi); ax[1].set_ylim(lo, hi)
ax[1].set_xlabel("Measured test cycles"); ax[1].set_ylabel("Predicted test cycles"); ax[1].legend(loc="upper left"); ps.grid(ax[1]); ps.title(ax[1], "(b)")
fig.tight_layout(w_pad=1.5); save(fig, "fig_pred")
print("figures written")
