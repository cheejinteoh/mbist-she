"""Open-flow v3 figures in the house style of the article (5.47 in text width, 8 pt text, Okabe-Ito palette,
fixed model colours: SHE vermillion circles, stacked ensemble blue squares, structural model green triangles,
GBR pink down-triangles). Also writes per-design predictions and the v3 Pareto F1 scores (E7 in paper_values.json).
usage: python make_figures.py <output figure dir>"""
import json, sys, os, random
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("pdf"); import matplotlib.pyplot as plt
import analysis_lib
from analysis_lib import SHE, Generic, to_c, NAND
FIG = sys.argv[1]; W = 5.47
import paperstyle as ps
from paperstyle import MODEL, INK, MUTED, SPINE
ps.setup()
STY = {k: dict(color=v[0], marker=v[1], label=v[2]) for k, v in MODEL.items()}
def save(fig, name): ps.save(fig, f"{FIG}/{name}.pdf")
OUT = json.load(open("paper_values.json"))
def load(name, node="nangate45"):
    d = pd.read_csv(f"data/{name}_{node}.csv"); d["fz"] = d.get("fz", 0); return d, [to_c(r) for r in d.to_dict("records")]

# ---------------------------------------------------------------- per-design predictions beyond the training range
rows = []
core, cc = load("core"); ya = core.area.values / NAND["nangate45"]
M = {"SHE": SHE("area").fit(cc, ya)}
for g in ("GBR", "XGBoost", "Stack"): M[g] = Generic(g).fit(cc, ya)
sc, cs = load("scale"); ys = sc.area.values / NAND["nangate45"]; nram = (sc.n_sram + sc.n_rf).values
for m, mod in M.items():
    for i, p in enumerate(mod.predict(cs)): rows.append(dict(set="scale", model=m, id=int(sc.id[i]), n_ram=int(nram[i]), true_ge=ys[i], pred_ge=float(p)))
cI, ccI = load("core", "ihp130"); yI = cI.area.values / NAND["ihp130"]
MI = {"SHE": SHE("area").fit(ccI, yI)}
for g in ("GBR", "XGBoost", "Stack"): MI[g] = Generic(g).fit(ccI, yI)
R = pd.read_csv("data/real_ihp130.csv"); RC = [json.loads(x) for x in R.design]; yR = R.area.values / NAND["ihp130"]
for m, mod in MI.items():
    for i, p in enumerate(mod.predict(RC)): rows.append(dict(set="cva6_ihp130", model=m, id=int(R.id[i]), n_ram=int(R.n_macros[i]), true_ge=yR[i], pred_ge=float(p), org=R.org[i]))
P = pd.DataFrame(rows); os.makedirs("results", exist_ok=True); P.to_csv("results/predictions_beyond_range.csv", index=False)

# ---------------------------------------------------------------- Fig. 10: beyond the training range
fig, ax = plt.subplots(1, 2, figsize=(W, 2.45), gridspec_kw={"width_ratios": [1.15, 1]})
a = ax[0]
xs = np.array([8, 700]); ps.gradient_band(a, xs, [0.9, 0.9], [1.1, 1.1])
tmax = int((core.n_sram + core.n_rf).max())
a.axvspan(8, tmax, color="#EEF2F7", lw=0, zorder=0)
for m in ("GBR", "Stack", "SHE"):
    d = P[(P.set == "scale") & (P.model == m)].sort_values("n_ram"); st = STY[m]
    ps.soft_scatter(a, d.n_ram, d.pred_ge / d.true_ge, st["color"], marker=st["marker"], s=22 if m == "GBR" else 13, hollow=(m == "GBR"), label=st["label"], zorder=4 if m == "SHE" else 3)
a.axvline(tmax, color=MUTED, lw=0.7, ls=(0, (1, 1.5)))
a.text(tmax * 0.92, 0.06, "training range", rotation=90, ha="right", va="bottom", fontsize=6.4, color=MUTED)
a.set_xscale("log"); a.set_xlim(8, 700); a.set_ylim(0, 1.75); a.set_xticks([10, 24, 50, 100, 200, 491]); a.set_xticklabels(["10", "24", "50", "100", "200", "491"]); a.minorticks_off()
a.set_xlabel("Memories per design"); a.set_ylabel("Predicted / measured area"); ps.grid(a, axis="y")
ps.title(a, "(a) Designs with 24\u2013491 memories (45 nm)")
a.legend(loc="upper right", bbox_to_anchor=(1.0, 1.0), ncol=3, fontsize=6.6, handletextpad=0.2, columnspacing=0.8, borderaxespad=0.1)
a = ax[1]
dd = P[P.set == "cva6_ihp130"]; lo, hi = min(dd.true_ge.min(), dd.pred_ge.min()) / 1e3 * 0.8, max(dd.true_ge.max(), dd.pred_ge.max()) / 1e3 * 1.25
xx = np.logspace(np.log10(lo), np.log10(hi), 50); ps.gradient_band(a, xx, xx * 0.9, xx * 1.1)
a.plot([lo, hi], [lo, hi], color=MUTED, lw=0.7, zorder=1)
for m in ("GBR", "Stack", "SHE"):
    d = dd[dd.model == m]; st = STY[m]
    ps.soft_scatter(a, d.true_ge / 1e3, d.pred_ge / 1e3, st["color"], marker=st["marker"], s=22 if m == "GBR" else 14, hollow=(m == "GBR"), label=st["label"], zorder=4 if m == "SHE" else 3)
a.set_xscale("log"); a.set_yscale("log"); a.set_xlim(lo, hi); a.set_ylim(lo, hi)
from matplotlib.ticker import NullFormatter, FixedLocator, FixedFormatter
tk = [t for t in (2, 3, 5, 10, 20, 30, 50) if lo <= t <= hi]
for axis in (a.xaxis, a.yaxis): axis.set_major_locator(FixedLocator(tk)); axis.set_major_formatter(FixedFormatter([str(t) for t in tk])); axis.set_minor_formatter(NullFormatter())
a.set_xlabel("Measured MBIST area (kGE)"); a.set_ylabel("Predicted area (kGE)"); ps.grid(a)
ps.title(a, "(b) CVA6 caches on IHP macros (130 nm)")
fig.tight_layout(w_pad=1.5); save(fig, "fig_beyond")

# ---------------------------------------------------------------- Fig. 9: learning curves
L = OUT["E6"]
fig, ax = plt.subplots(1, 2, figsize=(W, 2.3), sharey=True)
order = [("SHE", "SHE, random designs", False, "-"), ("SHE_dopt", "SHE, D-optimal designs", True, (0, (4, 2))), ("GBR", "GBR", True, "-"),
         ("XGBoost", "XGBoost", False, "-"), ("Stack", "stacked ensemble", False, "-")]
for a, task, ttl in ((ax[0], "area", "(a) Area"), (ax[1], "time", "(b) Test cycles")):
    for m, lab, hollow, ls in order:
        if m not in L[task]: continue
        xs = sorted(int(k) for k in L[task][m]); ys_ = [L[task][m][str(k)] for k in xs]
        key = "SHE" if m.startswith("SHE") else m
        if m == "SHE": ps.gradient_under(a, xs, ys_, np.maximum(np.array(ys_) - 28, 0), MODEL["SHE"][0], peak=0.20)   # soft glow under the curve
        ps.model_line(a, xs, ys_, key, label=lab, hollow=hollow, ls=ls, ms=3.4, lw=1.2, zorder=5 if m.startswith("SHE") else 4)
    a.set_xscale("log"); a.set_xticks([8, 16, 40, 80, 160, 272]); a.set_xticklabels(["8", "16", "40", "80", "160", "272"]); a.minorticks_off()
    a.set_xlabel("Training designs"); ps.title(a, ttl); ps.grid(a); a.set_ylim(0, 104)
ax[0].set_ylabel("Accuracy within $\\pm$10% (%)")
h, l = ax[0].get_legend_handles_labels(); fig.legend(h, l, loc="lower center", ncol=5, fontsize=6.6, bbox_to_anchor=(0.5, -0.04), columnspacing=1.0, handlelength=2.2)
fig.tight_layout(rect=(0, 0.08, 1, 1)); save(fig, "fig_learning_of")

# ---------------------------------------------------------------- Fig. S8: Pareto selection (v3 data, 12-class coverage)
cov = json.load(open("fault_coverage.json")); import mbist_generator as g
covmap = {a: cov[g.ALGOS[a][0]]["c8"]["mean_all"] for a in g.ALGOS}
sw = (core.kind == "sweep").values; Csw = [c for c, k in zip(cc, sw) if k]; Crd = [c for c, k in zip(cc, sw) if not k]
RD = core[~sw].reset_index(drop=True); yt = core.cycles.values.astype(float)
she_a = SHE("area").fit(Csw, ya[sw]); she_t = SHE("time").fit(Csw, yt[sw]); gb_a = Generic("GBR").fit(Csw, ya[sw]); gb_t = Generic("GBR").fit(Csw, yt[sw])
A_true, T_true, Cv = ya[~sw], yt[~sw], RD.algo.map(covmap).values
pred = {"SHE": (she_a.predict(Crd), she_t.predict(Crd)), "GBR": (gb_a.predict(Crd), gb_t.predict(Crd))}
def pareto(a, t, c):
    idx = []
    for i in range(len(a)):
        dom = (a <= a[i]) & (t <= t[i]) & (c >= c[i]) & ((a < a[i]) | (t < t[i]) | (c > c[i]))
        if not dom.any(): idx.append(i)
    return set(idx)
rnd = np.random.default_rng(0); f1 = {"SHE": [], "GBR": []}
for _ in range(300):
    s = rnd.choice(len(A_true), 30, replace=False); tp = pareto(A_true[s], T_true[s], Cv[s])
    for m, (pa, pt) in pred.items():
        pp = pareto(pa[s], pt[s], Cv[s]); inter = len(tp & pp); f1[m].append(2 * inter / (len(tp) + len(pp)))
OUT["E7"] = dict(pareto_f1={m: float(np.mean(v)) for m, v in f1.items()}, n_sets=300, set_size=30)
json.dump(OUT, open("paper_values.json", "w"), indent=1)
fig, ax = plt.subplots(figsize=(W * 0.62, 2.55))
tf = sorted(pareto(A_true, T_true, Cv)); pf = sorted(pareto(*pred["SHE"], Cv))
sc_ = ax.scatter(T_true, A_true, c=Cv, cmap=ps.SEQUENTIAL, s=12, edgecolor="white", lw=0.3, zorder=2)
ax.scatter(T_true[tf], A_true[tf], s=52, facecolors="none", edgecolors=MODEL["SHE"][0], lw=1.2, zorder=3, label="true Pareto set")
ax.scatter(pred["SHE"][1][pf], pred["SHE"][0][pf], marker="x", s=20, color=INK, lw=0.9, zorder=4, label="Pareto set predicted by SHE")
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("Test cycles"); ax.set_ylabel("MBIST area (GE)"); ps.grid(ax)
cb = fig.colorbar(sc_, ax=ax, pad=0.02); cb.set_label("Fault coverage (%)", fontsize=7.5); cb.ax.tick_params(labelsize=7, length=2); cb.outline.set_visible(False)
ax.legend(loc="lower right", fontsize=6.6); fig.tight_layout(); save(fig, "fig_pareto")
print("ok", OUT["E7"])
