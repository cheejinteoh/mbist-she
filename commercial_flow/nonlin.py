"""Where does the non-linearity in the MBIST area data come from? (Reviewer 1)"""
import json, sys, os
import numpy as np, pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.feature_selection import mutual_info_regression
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.preprocessing import SplineTransformer, StandardScaler, OneHotEncoder
from sklearn.pipeline import make_pipeline
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import KFold
from xgboost import XGBRegressor
from common import *
from models_area import RegimeLR

set_seeds()
OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True)
df = load_area(); y = df["MBIST Area"].values; ly = np.log1p(y)
R = {}

# 1. linearity inside each regime (one sweep = one memory family, one clock-domain count)
rows = []
for (fam, clk, sweep), g in df.assign(Sweep=np.where(df["Included"] == 3, "excluded-sweep", "included-sweep")) \
        .groupby(["Family", "No. of Clock Domains", "Sweep"]):
    xcol = "Excluded Memories" if sweep == "excluded-sweep" else "Included"
    if sweep == "included-sweep":
        g = g[g["Excluded Memories"] == g["Excluded Memories"].min()]
    if g[xcol].nunique() < 5: continue
    lr = LinearRegression().fit(g[[xcol]], g["MBIST Area"])
    rows.append(dict(family=fam, clk=int(clk), sweep=sweep, n=len(g), x=xcol,
                     slope=float(lr.coef_[0]), intercept=float(lr.intercept_),
                     r2=float(lr.score(g[[xcol]], g["MBIST Area"])),
                     area_min=float(g["MBIST Area"].min()), area_max=float(g["MBIST Area"].max())))
R["within_regime"] = rows

# 2. regime structure: variance explained by (type x clock-domain) means alone
reg = df["Type"] + "-" + df["No. of Clock Domains"].astype(str)
means = df.groupby(reg)["MBIST Area"].transform("mean").values
R["regime_mean_only"] = metrics(y, means)
R["regime_counts"] = df.groupby(reg).size().to_dict()
R["regime_stats"] = df.groupby(reg)["MBIST Area"].describe().round(2).to_dict(orient="index")
R["share_total_area_SRAM"] = float(y[df["Type"] == "SRAM"].sum() / y.sum())

# 3. additive vs interaction models (5-fold CV, log target, original-scale metrics)
num = RAW_AREA
def additive_spline():
    return make_pipeline(ColumnTransformer([("s", SplineTransformer(n_knots=6, degree=3), num)]), Ridge(alpha=1e-3))
def additive_regime():
    return make_pipeline(ColumnTransformer([("s", SplineTransformer(n_knots=6, degree=3), num),
                                            ("r", OneHotEncoder(handle_unknown="ignore"), ["Regime"])]), Ridge(alpha=1e-3))
cands = {
    "Global linear (raw target)": ("raw", lambda: make_pipeline(ColumnTransformer([("p", StandardScaler(), num)]), LinearRegression())),
    "Global linear (log target)": ("log", lambda: make_pipeline(ColumnTransformer([("p", StandardScaler(), num)]), LinearRegression())),
    "Additive splines, no interactions (log)": ("log", additive_spline),
    "Additive splines + regime offsets (log)": ("log", additive_regime),
    "Regime-wise linear (raw)": ("regime", None),
    "Gradient-boosted trees, interactions (log)": ("log", lambda: make_pipeline(ColumnTransformer([("p", "passthrough", num)]),
                                                     XGBRegressor(n_estimators=600, max_depth=6, learning_rate=0.05, random_state=SEED, n_jobs=4))),
}
d2 = df.assign(Regime=reg)
R["model_family_cv"] = {}
for nm, (tgt, mk) in cands.items():
    P = np.zeros(len(df))
    for a, b in KFold(5, shuffle=True, random_state=SEED).split(df):
        if tgt == "regime":
            P[b] = RegimeLR().fit(df.iloc[a]).predict(df.iloc[b]); continue
        m = mk().fit(d2.iloc[a], ly[a] if tgt == "log" else y[a]); p = m.predict(d2.iloc[b])
        P[b] = np.expm1(p) if tgt == "log" else p
    P = np.maximum(P, 1e-3)
    r = metrics(y, P); r["R2_log"] = float(1 - np.sum((np.log1p(P) - ly) ** 2) / np.sum((ly - ly.mean()) ** 2))
    r["Acc10_SRAM"] = acc10(y[df.Type == "SRAM"], P[df.Type == "SRAM"]); r["Acc10_RF"] = acc10(y[df.Type == "RF"], P[df.Type == "RF"])
    R["model_family_cv"][nm] = r; print(nm, r, flush=True)

# 4. marginal association: Pearson (linear) vs Spearman (monotone) vs mutual information
assoc = {}
mi = mutual_info_regression(df[num].values, ly, discrete_features=False, random_state=SEED)
for j, c in enumerate(num):
    assoc[c] = dict(pearson=float(pearsonr(df[c], y)[0]), spearman=float(spearmanr(df[c], y)[0]),
                    pearson_log=float(pearsonr(df[c], ly)[0]), mi=float(mi[j]))
R["association"] = assoc

# 5. Friedman-Popescu H-statistics from a boosted model on raw features (log target)
m = XGBRegressor(n_estimators=600, max_depth=6, learning_rate=0.05, random_state=SEED, n_jobs=8).fit(df[num].values, ly)
rng = np.random.default_rng(SEED); S = df[num].values[rng.choice(len(df), 300, replace=False)].astype(float)
def pd_fun(cols):
    """Centered partial dependence of model on columns `cols`, evaluated at the sample points."""
    out = np.zeros(len(S))
    for i in range(len(S)):
        X = S.copy(); X[:, cols] = S[i, cols]; out[i] = m.predict(X).mean()
    return out - out.mean()
pd1 = {j: pd_fun([j]) for j in range(len(num))}
H = {}
for j in range(len(num)):
    for k in range(j + 1, len(num)):
        pjk = pd_fun([j, k]); num_ = np.sum((pjk - pd1[j] - pd1[k]) ** 2); den = np.sum(pjk ** 2)
        H[f"{num[j]} x {num[k]}"] = float(num_ / den) if den > 0 else 0.0
R["H2_pairwise"] = dict(sorted(H.items(), key=lambda kv: -kv[1]))
f = m.predict(S); f = f - f.mean(); Hj = {}
for j in range(len(num)):
    rest = [k for k in range(len(num)) if k != j]
    Hj[num[j]] = float(np.sum((f - pd1[j] - pd_fun(rest)) ** 2) / np.sum(f ** 2))
R["H2_total"] = dict(sorted(Hj.items(), key=lambda kv: -kv[1]))
print(json.dumps({"H2_top": list(R["H2_pairwise"].items())[:8], "H2_total": R["H2_total"]}, indent=1))
json.dump(R, open(f"{OUT}/nonlin.json", "w"), indent=1)
print("done")
