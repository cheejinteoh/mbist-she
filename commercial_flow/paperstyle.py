"""Shared figure style for the article and supplement (final print size, 8 pt text).

Every palette here passes work/style/validate_palette.py: all pairs at least 15 apart (OKLab x100) under normal
vision and at least 8 apart under simulated protanopia, deuteranopia, and tritanopia. Every model also keeps its own
marker, so identity never rests on color alone.

Gradients follow the conventions of journal figure designers: one hue per gradient, a small lightness range, and
smooth steps. Each gradient is drawn as overlapping vector strips pre-blended with the white background, so it stays
sharp in print, has no visible bands or seams, and works on log axes. The palette is chosen with the PAPERSTYLE
environment variable (default below).
"""
import os
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, to_rgb

W = 5.47   # text width of the acmart acmsmall (TODAES) format, inches

PALETTES = {
    # Nature-family (NPG) journal palette, tuned for color-vision deficiency
    "npg": dict(SHE="#E7560D", Stack="#134D8A", Struct="#2A936F", GBR="#8B8CC3", XGBoost="#CCAF93",
                div=["#134D8A", "#8AA6C8", "#F5F6F8", "#F2A27A", "#C8460B"],
                seq=["#E6F2EC", "#9FD0B9", "#2A936F", "#1D6A50", "#123F30"]),
    # Morandi: muted, gray-tinged hues
    "morandi": dict(SHE="#C75741", Stack="#4E6982", Struct="#6DAE93", GBR="#A282B4", XGBoost="#DFB863",
                    div=["#4E6982", "#9DB0C2", "#F6F4F1", "#E3A796", "#B04A36"],
                    seq=["#EEF5F1", "#B9DACB", "#6DAE93", "#477D67", "#2B4D40"]),
    # Light sunset family (pink, purple, orange): pastel gradient fills, medium strokes of the same hue for legibility
    "sunset": dict(SHE="#E13885", Stack="#8D63DA", Struct="#809FDD", GBR="#F2783C", XGBoost="#DCBB55",
                   div=["#7A4FCB", "#C7B4EE", "#F8F7FA", "#F8C09F", "#E8692E"],
                   seq=["#F7C9AE", "#F4A58F", "#EC7A98", "#B9549F", "#6A3594"],
                   light=True),
    # One accent for the proposed method; baselines in graded neutrals (Economist / FT practice)
    "hero": dict(SHE="#F05A2E", Stack="#222F45", Struct="#2E7778", GBR="#8F9BB0", XGBoost="#C9CED5",
                 div=["#222F45", "#8C98AE", "#F5F6F8", "#F6A98E", "#D24A1F"],
                 seq=["#EEF1F5", "#BCC6D4", "#7F8FA8", "#46597A", "#222F45"]),
}
STYLE = os.environ.get("PAPERSTYLE", "sunset")
P = PALETTES[STYLE]

INK, MUTED, SPINE, GRID = "#1F2328", "#5B6270", "#A3AAB5", "#E9ECF0"
MODEL = {   # name: (color, marker, legend label)
    "SHE": (P["SHE"], "o", "SHE"),
    "Stack": (P["Stack"], "s", "stacked ensemble"),
    "Struct": (P["Struct"], "^", "structural model"),
    "GBR": (P["GBR"], "v", "GBR"),
    "XGBoost": (P["XGBoost"], "D", "XGBoost"),
}
CAT = [P["Stack"], P["SHE"], P["Struct"], P["GBR"], P["XGBoost"], MUTED]   # fixed order for other categories
CLK = {1: P["Stack"], 2: P["SHE"], 3: P["Struct"]}                          # clock-domain count
LIGHT = P.get("light", False)
BAR_TINT = (0.30, 0.80) if LIGHT else (0.0, 0.42)   # white share at the data end and at the base of a bar
ON_BAR = INK if LIGHT else "white"                  # value labels printed inside bars
DIVERGING = LinearSegmentedColormap.from_list("div_" + STYLE, P["div"])
SEQUENTIAL = LinearSegmentedColormap.from_list("seq_" + STYLE, P["seq"])


def setup():
    mpl.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "mathtext.fontset": "custom",
        "mathtext.rm": "Arial", "mathtext.it": "Arial:italic", "mathtext.bf": "Arial:bold", "mathtext.cal": "Arial", "mathtext.sf": "Arial",
        "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
        "axes.titleweight": "normal", "axes.titlepad": 5, "axes.labelcolor": INK, "text.color": INK,
        "axes.edgecolor": SPINE, "axes.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
        "xtick.color": MUTED, "ytick.color": MUTED, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.8, "ytick.major.size": 2.8,
        "xtick.minor.width": 0.4, "ytick.minor.width": 0.4, "xtick.minor.size": 1.6, "ytick.minor.size": 1.6,
        "axes.grid": False, "grid.color": GRID, "grid.linewidth": 0.6, "grid.linestyle": "-",
        "lines.linewidth": 1.4, "lines.markersize": 4, "lines.markeredgewidth": 0.6, "patch.linewidth": 0.6,
        "legend.frameon": False, "legend.handlelength": 1.6, "legend.handletextpad": 0.4, "legend.borderaxespad": 0.3,
        "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 600, "figure.dpi": 150,
    })


def grid(ax, axis="both", which="major"):
    ax.grid(True, axis=axis, which=which, color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def title(ax, s):
    ax.set_title(s, fontsize=8, color=INK, loc="left", pad=5)


def save(fig, path):
    fig.savefig(path, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


def _mix(c, w, t):   # blend color c toward color w by t (0 = c, 1 = w)
    c, w = np.array(to_rgb(c)), np.array(to_rgb(w))
    return tuple(c * (1 - t) + w * t)


def shade(c, t):     # darker shade of c (t = share of black)
    return _mix(c, "#000000", t)


def tint(c, t):      # lighter tint of c (t = share of white)
    return _mix(c, "#FFFFFF", t)


def gradient_band(ax, x, lo, hi, color=SPINE, peak=0.26, n=40, zorder=0, label=None, bg="#FFFFFF"):
    """Tolerance band whose tint peaks on its center line and fades smoothly to its edges."""
    x, lo, hi = map(np.asarray, (x, lo, hi))
    mid = (lo + hi) / 2
    for k in range(n):
        f0, f1 = k / n, min(1.0, (k + 1.6) / n)
        a = peak * (1 - (k + 0.5) / n) ** 1.2
        col = _mix(color, bg, 1 - a)
        for sgn in (+1, -1):
            y0 = mid + sgn * f0 * (hi - mid); y1 = mid + sgn * f1 * (hi - mid)
            ax.fill_between(x, y0, y1, color=col, lw=0, zorder=zorder - k * 1e-4)
    if label:
        ax.fill_between([], [], [], color=_mix(color, bg, 1 - peak * 0.7), lw=0, label=label)


def gradient_under(ax, x, y, base, color, peak=0.24, n=48, zorder=1, log=False, bg="#FFFFFF"):
    """Area between a curve and a baseline that fades smoothly from the curve toward the baseline."""
    x, y = np.asarray(x, float), np.asarray(y, float); base = np.broadcast_to(np.asarray(base, float), y.shape)
    for k in range(n):
        f0, f1 = k / n, min(1.0, (k + 1.6) / n)
        if log:
            y0 = np.exp(np.log(y) + f0 * (np.log(base) - np.log(y))); y1 = np.exp(np.log(y) + f1 * (np.log(base) - np.log(y)))
        else:
            y0 = y + f0 * (base - y); y1 = y + f1 * (base - y)
        ax.fill_between(x, y0, y1, color=_mix(color, bg, 1 - peak * (1 - (k + 0.5) / n) ** 1.5), lw=0, zorder=zorder - k * 1e-4)


def gradient_bar(ax, x, h, width, color, base=0.0, n=40, horizontal=False, edge=True, zorder=2, label=None):
    """Bar with a smooth one-hue gradient: a light tint at the base rising to the full color at the data end, which
    carries a solid cap so the value reads exactly."""
    for xi, hi in zip(np.atleast_1d(x), np.atleast_1d(h)):
        if not np.isfinite(hi) or hi == base:
            continue
        for k in range(n):
            t0, t1 = k / n, min(1.0, (k + 1.6) / n)
            col = tint(color, BAR_TINT[0] + (BAR_TINT[1] - BAR_TINT[0]) * (1 - (k + 0.5) / n) ** 1.1)
            span = (base + t0 * (hi - base), base + t1 * (hi - base))
            if horizontal:
                ax.fill_betweenx([xi - width / 2, xi + width / 2], *span, color=col, lw=0, zorder=zorder)
            else:
                ax.fill_between([xi - width / 2, xi + width / 2], *span, color=col, lw=0, zorder=zorder)
        if edge:
            cap = color if LIGHT else shade(color, 0.18)
            if horizontal:
                ax.plot([hi, hi], [xi - width / 2, xi + width / 2], color=cap, lw=1.1, solid_capstyle="butt", zorder=zorder + 0.1)
            else:
                ax.plot([xi - width / 2, xi + width / 2], [hi, hi], color=cap, lw=1.1, solid_capstyle="butt", zorder=zorder + 0.1)
    if label:
        ax.bar([np.nan], [np.nan], color=tint(color, BAR_TINT[0] + 0.12), edgecolor=color if LIGHT else "none", lw=0.6, label=label)


def soft_scatter(ax, x, y, color, marker="o", s=10, alpha=0.88, hollow=False, zorder=3, label=None, **kw):
    """Markers with a thin white rim, so overlapping points stay distinct."""
    if hollow:
        return ax.scatter(x, y, s=s, marker=marker, facecolor="none", edgecolor=color, lw=0.8, alpha=alpha, zorder=zorder, label=label, **kw)
    return ax.scatter(x, y, s=s, marker=marker, color=color, edgecolor="white", lw=0.35, alpha=alpha, zorder=zorder, label=label, **kw)


def model_line(ax, x, y, name, under=None, ms=3.6, lw=1.4, ls="-", label=None, hollow=False, zorder=4, **kw):
    """A model's curve in its fixed color and marker. SHE gets a soft halo; an optional gradient fills under it."""
    col, mk, lab = MODEL[name]
    if under is not None:
        gradient_under(ax, x, y, under, col)
    if name == "SHE":
        ax.plot(x, y, ls="-", color=tint(col, 0.72), lw=lw + 3.2, solid_capstyle="round", zorder=zorder - 0.5)
    return ax.plot(x, y, ls=ls, color=col, lw=lw, marker=mk, ms=ms, mfc="white" if hollow else col, mec=col if hollow else "white", mew=0.6 if not hollow else 0.9,
                   label=label if label is not None else lab, zorder=zorder, **kw)
