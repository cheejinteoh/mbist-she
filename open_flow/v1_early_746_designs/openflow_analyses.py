"""
openflow_analyses.py -- all reviewer-requested analyses, run on the OPEN-FLOW dataset
(yosys + Nangate45 area, RTL-simulated test schedule).  Every number written to of_out/ is
computed here from openflow_designs.csv; nothing is typed in by hand.

Protocols (same sweep data, only the split differs):
  P1  random 5-fold CV on sweep designs            (what the paper's 80/20 split measures)
  P2  grouped 5-fold CV, groups = sweep base       (whole sweeps unseen)
  P3  train on all sweep designs -> test on independent random designs (never neighbours)
  P4  extrapolation: largest memory-count quintile / deepest / widest memories held out

Stages cache to of_out/*.pkl so the script can be re-run and resumed.
    OF_QUICK=1 python openflow_analyses.py    # tiny smoke run (numbers meaningless)
"""
import os, sys, json, time, math, pickle, warnings
import numpy as np, pandas as pd
from scipy import stats
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.linear_model import LinearRegression, LassoCV, Ridge
from sklearn.ensemble import GradientBoostingRegressor, AdaBoostRegressor, StackingRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.model_selection import KFold, RandomizedSearchCV
from sklearn.metrics import r2_score
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")
QUICK = os.environ.get("OF_QUICK") == "1"
SEED = 42
OUT = "of_out"
CSV = os.environ.get("OF_CSV", "openflow_designs.csv")
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "legend.fontsize": 7, "figure.dpi": 300, "savefig.bbox": "tight"})

# ---- hyperparameters of the paper's Table II, transferred WITHOUT retuning -------------------
AREA_XGB = dict(max_depth=7, learning_rate=0.0135, n_estimators=850, subsample=0.92, colsample_bytree=0.87, reg_alpha=0.15, reg_lambda=0.35)
AREA_LGBM = dict(max_depth=7, learning_rate=0.0130, n_estimators=850, subsample=0.92, colsample_bytree=0.87, reg_alpha=0.15, reg_lambda=0.35)
TT_XGB = dict(max_depth=4, learning_rate=0.0278, n_estimators=719, subsample=0.65, colsample_bytree=0.85, gamma=1.083e-4, reg_alpha=7.397e-4, reg_lambda=1.400e-4)
TT_LGBM = dict(max_depth=10, learning_rate=0.015, n_estimators=1500, subsample=0.80, colsample_bytree=0.85, reg_alpha=0.05, reg_lambda=0.5)
NN_KW = dict(hidden_layer_sizes=(128, 64), activation="relu", solver="adam", learning_rate_init=0.0015, batch_size=128,
             early_stopping=True, n_iter_no_change=20, max_iter=500)
RIDGE_ALPHA = 1.0
if QUICK:
    for d in (AREA_XGB, AREA_LGBM, TT_XGB, TT_LGBM): d["n_estimators"] = 30
    NN_KW["max_iter"] = 40
STACK_CV = 3
N_FOLDS = 5
REPS_GROUPED = 1 if QUICK else 2
OPTUNA_TRIALS = 6 if QUICK else 50
RAND_SEARCH = 4 if QUICK else 30
N_SEEDS = {"area": 2 if QUICK else 3, "time": 2 if QUICK else 5}
N_BOOT = 200 if QUICK else 2000

RAW = ["n_sram", "n_rf", "n_excl", "G", "D", "W", "wp", "rp"]

def features(df):
    X = df[RAW].copy().astype(float)
    inc = X.n_sram + X.n_rf
    X["included"] = inc
    X["total"] = inc + X.n_excl
    X["included_ratio"] = inc / X.total
    X["per_ctrl"] = inc / X.G
    X["n_max"] = np.ceil(inc / X.G)
    X["total_bits"] = inc * X.D * X.W
    X["bits_per_mem"] = X.D * X.W
    X["rf_frac"] = X.n_rf / inc
    X["port_ratio"] = X.wp / (X.rp + 1)
    X["work"] = X.n_max * X.D                    # address sweeps the slowest controller must perform
    return X

ENG = {"area": ["n_sram", "n_rf", "n_excl", "G", "D", "W", "wp", "rp", "included", "total", "included_ratio",
                "per_ctrl", "total_bits", "bits_per_mem", "rf_frac", "port_ratio"],
       "time": ["n_sram", "n_rf", "n_excl", "G", "D", "W", "wp", "rp", "included", "n_max", "port_ratio", "work"]}
POLY = {"area": True, "time": False}
TARGET = {"area": "area_um2", "time": "cycles"}

# ------------------------------------------------------------------------------------------
def metrics(y_log, p_log):
    y, p = np.exp(y_log), np.exp(p_log)
    ape = np.abs(y - p) / np.abs(y)
    return dict(acc=float(np.mean(ape <= 0.10) * 100), mape=float(np.mean(ape) * 100),
                r2=float(r2_score(y, p)), log_mae=float(np.mean(np.abs(y_log - p_log))), n=int(len(y)))

class InSampleStack(RegressorMixin, BaseEstimator):
    """Meta-learner fitted on base predictions for the SAME training rows (leaky variant)."""
    def __init__(self, bases, meta):
        self.bases, self.meta = bases, meta
    def fit(self, X, y):
        self.f_ = [clone(b).fit(X, y) for _, b in self.bases]
        self.m_ = clone(self.meta).fit(np.column_stack([m.predict(X) for m in self.f_]), y)
        return self
    def predict(self, X):
        return self.m_.predict(np.column_stack([m.predict(X) for m in self.f_]))

def xgb(task, seed):  return XGBRegressor(**(AREA_XGB if task == "area" else TT_XGB), random_state=seed, n_jobs=1, tree_method="hist", max_bin=128)
def lgbm(task, seed): return LGBMRegressor(**(AREA_LGBM if task == "area" else TT_LGBM), subsample_freq=1, random_state=seed, verbose=-1, n_jobs=1)
def nn(seed):         return MLPRegressor(**NN_KW, random_state=seed)

def stack(task, seed=SEED, mode="oof", drop=None):
    b = [("xgb", xgb(task, seed)), ("lgbm", lgbm(task, seed))] + ([("nn", Pipeline([("sc", StandardScaler()), ("m", nn(seed))]))] if task == "area" else [])
    b = [x for x in b if x[0] != drop]
    meta = GradientBoostingRegressor(random_state=seed) if task == "area" else Ridge(alpha=RIDGE_ALPHA)
    if len(b) == 1: return clone(b[0][1])
    return InSampleStack(b, meta) if mode == "insample" else StackingRegressor(b, meta, cv=STACK_CV, n_jobs=1)

def pipe(model, poly=False):
    return Pipeline(([("poly", PolynomialFeatures(2, include_bias=False))] if poly else []) + [("sc", StandardScaler()), ("m", model)])

def zoo(task, feats="eng", seed=SEED):
    poly = POLY[task] and feats == "eng"
    z = {"LR": pipe(LinearRegression()),
         "PolyReg": Pipeline([("p", PolynomialFeatures(2, include_bias=False)), ("sc", StandardScaler()), ("l", LinearRegression())]),
         "LassoCV": pipe(LassoCV(cv=3, random_state=seed)),
         "AdaBoost": pipe(AdaBoostRegressor(random_state=seed)),
         "GBR": pipe(GradientBoostingRegressor(random_state=seed)),
         "KNN": pipe(KNeighborsRegressor()),
         "NN": pipe(nn(seed)),
         "XGBoost": pipe(xgb(task, seed)),
         "LightGBM": pipe(lgbm(task, seed)),
         "Proposed": pipe(stack(task, seed), poly)}
    return z

def cols(task, feats): return ENG[task] if feats == "eng" else RAW

def holm(p):
    p = np.asarray(p); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0.0
    for r, i in enumerate(o):
        run = max(run, (m - r) * p[i]); adj[i] = min(1.0, run)
    return adj

def significance(folds):
    """folds: DataFrame(fold, model, acc).  Friedman over all models; Holm-corrected one-sided Wilcoxon vs Proposed."""
    piv = folds.pivot(index="fold", columns="model", values="acc")
    fr = stats.friedmanchisquare(*[piv[c].values for c in piv.columns])
    others = [c for c in piv.columns if c != "Proposed"]
    ps = [stats.wilcoxon(piv["Proposed"], piv[c], alternative="greater").pvalue if np.any(piv["Proposed"].values != piv[c].values) else 1.0 for c in others]
    ranks = piv.rank(axis=1, ascending=False).mean()
    return dict(friedman_stat=float(fr.statistic), friedman_p=float(fr.pvalue), n_folds=int(len(piv)),
                wilcoxon_holm={c: float(a) for c, a in zip(others, holm(ps))}, wilcoxon_raw={c: float(a) for c, a in zip(others, ps)},
                mean_rank={c: float(v) for c, v in ranks.items()})

def cached(name, fn):
    f = f"{OUT}/{name}.pkl"
    if os.path.exists(f) and not QUICK:
        return pickle.load(open(f, "rb"))
    t = time.time(); r = fn(); pickle.dump(r, open(f, "wb"))
    print(f"[stage {name}] {time.time()-t:.0f}s", flush=True); return r

class Budget(Exception): pass
T0 = time.time(); BUDGET = float(os.environ.get("OF_BUDGET", "1e9"))
def unit(name, fn):
    """Fine-grained checkpoint: resumes across tool calls; stops cleanly when the time budget is used up."""
    f = f"{OUT}/u_{name}.pkl"
    if os.path.exists(f): return pickle.load(open(f, "rb"))
    if time.time() - T0 > BUDGET: raise Budget(name)
    r = fn(); pickle.dump(r, open(f, "wb")); return r

# ------------------------------------------------------------------------------------------
def load():
    df = pd.read_csv(CSV)
    SW, RD = df[df.kind == "sweep"].reset_index(drop=True), df[df.kind == "random"].reset_index(drop=True)
    if QUICK:
        SW = SW[SW.base_id < int(os.environ.get("OF_QB", 12))].reset_index(drop=True); RD = RD.head(40)
    return df, SW, RD

def fit_eval(model, Xtr, ytr, Xte, yte):
    m = clone(model).fit(Xtr, ytr); p = m.predict(Xte); return metrics(yte, p), p

def cv_stage(task, SW, kind):
    """kind='random' (P1) or 'grouped' (P2). Returns per-fold metrics + OOF predictions of Proposed/GBR/XGBoost."""
    X, y = features(SW)[ENG[task]], np.log(SW[TARGET[task]].values)
    splits = []
    if kind == "random":
        for tr, te in KFold(N_FOLDS, shuffle=True, random_state=SEED).split(X): splits.append((0, tr, te))
    else:
        gids = SW.base_id.values; ug = np.unique(gids)
        for rep in range(REPS_GROUPED):
            rng = np.random.default_rng(SEED + rep); perm = rng.permutation(ug)
            fold_of = {g: i % N_FOLDS for i, g in enumerate(perm)}
            f = np.array([fold_of[g] for g in gids])
            for k in range(N_FOLDS): splits.append((rep, np.where(f != k)[0], np.where(f == k)[0]))
    rows, oof = [], {m: np.full(len(y), np.nan) for m in ("Proposed", "GBR", "XGBoost")}
    for i, (rep, tr, te) in enumerate(splits):
        def run(i=i, rep=rep, tr=tr, te=te):
            r_, pr_ = [], {}
            for name, mdl in zoo(task).items():
                met, p = fit_eval(mdl, X.iloc[tr], y[tr], X.iloc[te], y[te])
                r_.append(dict(fold=i, rep=rep, model=name, **met)); pr_[name] = p
            print(f"  [{task}/{kind}] fold {i+1}/{len(splits)}", flush=True)
            return r_, pr_
        r_, pr_ = unit(f"{task}_{kind}_fold{i}", run)
        rows += r_
        for name in oof:
            if rep == 0: oof[name][te] = pr_[name]
    d = pd.DataFrame(rows)
    summ = d.groupby("model")[["acc", "mape", "r2", "log_mae"]].agg(["mean", "std"])
    return dict(folds=d, summary=summ, sig=significance(d), oof=oof)

def indep_stage(task, SW, RD):
    """P3: train on all sweep designs, test on independent random designs; also raw-input and tuned baselines."""
    Xa, Xr = features(SW), features(RD)
    y, yt = np.log(SW[TARGET[task]].values), np.log(RD[TARGET[task]].values)
    res, preds = {}, {}
    for feats in ("eng", "raw"):
        c = cols(task, feats)
        def run(feats=feats, c=c):
            o = {}
            for name, mdl in zoo(task, feats).items():
                o[name] = fit_eval(mdl, Xa[c], y, Xr[c], yt)
            return o
        for name, (met, p) in unit(f"{task}_indep_{feats}", run).items():
            res[(feats, name)] = met; preds[(feats, name)] = p
        print(f"  [{task}/indep] {feats} done", flush=True)
    # equal-effort tuned baselines (tuned on sweep designs only, 3-fold inner CV, grouped by sweep base)
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    c = ENG[task]; Xtr = Xa[c]
    gk = list(__import__("sklearn.model_selection", fromlist=["GroupKFold"]).GroupKFold(3).split(Xtr, y, SW.base_id.values))
    def objective(trial):
        prm = dict(max_depth=trial.suggest_int("max_depth", 3, 12), learning_rate=trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
                   n_estimators=trial.suggest_int("n_estimators", 100 if not QUICK else 10, 400 if not QUICK else 40), subsample=trial.suggest_float("subsample", 0.5, 1.0),
                   colsample_bytree=trial.suggest_float("colsample_bytree", 0.5, 1.0), reg_alpha=trial.suggest_float("reg_alpha", 1e-4, 10, log=True),
                   reg_lambda=trial.suggest_float("reg_lambda", 1e-4, 10, log=True))
        e = []
        for tr, te in gk:
            m = XGBRegressor(**prm, random_state=SEED, n_jobs=1, tree_method="hist", max_bin=128).fit(Xtr.iloc[tr], y[tr])
            e.append(np.mean(np.abs(m.predict(Xtr.iloc[te]) - y[te])))
        return float(np.mean(e))
    def run_opt():
        st_ = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=SEED))
        st_.optimize(objective, n_trials=OPTUNA_TRIALS)
        return dict(best_params=st_.best_params, hist=[t.value for t in st_.trials])
    class _S: pass
    st = _S(); o = unit(f"{task}_optuna", run_opt); st.best_params = o["best_params"]; st.trials = [type("T", (), {"value": v}) for v in o["hist"]]
    best = XGBRegressor(**st.best_params, random_state=SEED, n_jobs=1, tree_method="hist", max_bin=128).fit(Xtr, y)
    p = best.predict(Xr[c]); res[("eng", "XGBoost-Optuna")] = metrics(yt, p); preds[("eng", "XGBoost-Optuna")] = p
    gs = RandomizedSearchCV(GradientBoostingRegressor(random_state=SEED),
                            dict(n_estimators=[100, 200, 300, 400], max_depth=[2, 3, 4, 5, 6, 8], learning_rate=[0.02, 0.05, 0.1, 0.2],
                                 subsample=[0.6, 0.8, 1.0], min_samples_leaf=[1, 2, 5]), n_iter=RAND_SEARCH, cv=gk,
                            scoring="neg_mean_absolute_error", random_state=SEED, n_jobs=1).fit(Xtr, y)
    p = gs.predict(Xr[c]); res[("eng", "GBR-Tuned")] = metrics(yt, p); preds[("eng", "GBR-Tuned")] = p
    hist = [t.value for t in st.trials]
    return dict(res=res, preds=preds, optuna_hist=hist, optuna_best=st.best_params, yt=yt, X_rd=Xr)

def boot_ci(y_log, p_a, p_b):
    """95% bootstrap CI of accuracy for model a, and of the accuracy difference a-b."""
    y = np.exp(y_log); acc = lambda p: (np.abs(y - np.exp(p)) / y <= 0.10).astype(float)
    A, B = acc(p_a), acc(p_b); rng = np.random.default_rng(SEED); n = len(y)
    idx = rng.integers(0, n, (N_BOOT, n))
    a, d = A[idx].mean(1) * 100, (A[idx].mean(1) - B[idx].mean(1)) * 100
    return dict(acc=float(A.mean() * 100), lo=float(np.percentile(a, 2.5)), hi=float(np.percentile(a, 97.5)),
                diff=float((A.mean() - B.mean()) * 100), dlo=float(np.percentile(d, 2.5)), dhi=float(np.percentile(d, 97.5)))

def extrap_stage(task, SW):
    Xa = features(SW); X, y = Xa[ENG[task]], np.log(SW[TARGET[task]].values)
    inc = (SW.n_sram + SW.n_rf).values
    schemes = {"largest_count_q5": inc > np.quantile(inc, 0.8), "deepest_D512": SW.D.values == 512,
               "widest_W64": SW.W.values == 64, "most_controllers_G4": SW.G.values == 4}
    out = {}
    for s, mask in schemes.items():
        te, tr = np.where(mask)[0], np.where(~mask)[0]
        if len(te) < 20: continue
        def run(tr=tr, te=te):
            return {name: fit_eval(zoo(task)[name], X.iloc[tr], y[tr], X.iloc[te], y[te])[0] for name in ("Proposed", "GBR", "XGBoost", "LR")}
        r = unit(f"{task}_extrap_{s}", run)
        out[s] = dict(n_test=int(len(te)), **r)
        print(f"  [{task}/extrap] {s}", flush=True)
    return out

def ablation_stage(task, SW, RD):
    Xa, Xr = features(SW), features(RD); y, yt = np.log(SW[TARGET[task]].values), np.log(RD[TARGET[task]].values)
    rows = []
    for feats in ("eng", "raw"):
        c = cols(task, feats)
        for drop in (None, "xgb", "lgbm", "nn"):
            if drop == "nn" and task != "area": continue
            def run(feats=feats, c=c, drop=drop):
                m = pipe(stack(task, SEED, "oof", drop), POLY[task] and feats == "eng")
                return fit_eval(m, Xa[c], y, Xr[c], yt)[0]
            met = unit(f"{task}_abl_{feats}_{drop}", run)
            rows.append(dict(features=feats, removed=drop or "none", **met))
        print(f"  [{task}/ablation] {feats}", flush=True)
    return pd.DataFrame(rows)

def stacking_mode_stage(task, SW, RD):
    Xa, Xr = features(SW), features(RD); c = ENG[task]; y, yt = np.log(SW[TARGET[task]].values), np.log(RD[TARGET[task]].values)
    out = {}
    for mode in ("oof", "insample"):
        def run(mode=mode):
            m = pipe(stack(task, SEED, mode), POLY[task]).fit(Xa[c], y)
            return dict(train=metrics(y, m.predict(Xa[c])), test=metrics(yt, m.predict(Xr[c])))
        out[mode] = unit(f"{task}_stk_{mode}", run)
    return out

def seed_stage(task, SW, RD):
    Xa, Xr = features(SW), features(RD); c = ENG[task]; y, yt = np.log(SW[TARGET[task]].values), np.log(RD[TARGET[task]].values)
    accs = []
    for s in range(N_SEEDS[task]):
        def run(s=s):
            m = pipe(stack(task, SEED + 100 + s), POLY[task]).fit(Xa[c], y); return metrics(yt, m.predict(Xr[c]))["acc"]
        accs.append(unit(f"{task}_seed{s}", run))
    return dict(accs=accs, mean=float(np.mean(accs)), sd=float(np.std(accs, ddof=1)))

def convergence_stage(task, SW, RD, optuna_hist):
    Xa, Xr = features(SW), features(RD); c = ENG[task]; y, yt = np.log(SW[TARGET[task]].values), np.log(RD[TARGET[task]].values)
    pre = pipe(xgb(task, SEED), POLY[task]).fit(Xa[c], y)
    Xtr, Xte = pre[:-1].transform(Xa[c]), pre[:-1].transform(Xr[c])
    xg = xgb(task, SEED).set_params(eval_metric="rmse").fit(Xtr, y, eval_set=[(Xtr, y), (Xte, yt)], verbose=False)
    ev = xg.evals_result(); tr_c, te_c = ev["validation_0"]["rmse"], ev["validation_1"]["rmse"]
    best_round = int(np.argmin(te_c)) + 1
    m = nn(SEED).fit(StandardScaler().fit_transform(Xtr), y)
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 1.9))
    ax[0].plot(tr_c, label="train"); ax[0].plot(te_c, label="test"); ax[0].axvline(len(te_c), color="k", lw=.5, ls=":")
    ax[0].set_xlabel("boosting round"); ax[0].set_ylabel("RMSE (log target)"); ax[0].set_yscale("log"); ax[0].legend(); ax[0].set_title("XGBoost")
    ax[1].plot(m.loss_curve_, label="train loss"); ax[1].plot(1 - np.array(m.validation_scores_), label="1-R$^2$ (val)")
    ax[1].set_xlabel("epoch"); ax[1].set_yscale("log"); ax[1].legend(); ax[1].set_title("Neural network")
    bs = np.minimum.accumulate(optuna_hist); ax[2].plot(optuna_hist, ".", ms=3, label="trial"); ax[2].plot(bs, label="best so far")
    ax[2].set_xlabel("Optuna trial"); ax[2].set_ylabel("CV MAE (log)"); ax[2].set_yscale("log"); ax[2].legend(); ax[2].set_title("Search")
    fig.tight_layout(); fig.savefig(f"{OUT}/convergence_{task}.pdf"); plt.close(fig)
    return dict(best_round=best_round, n_rounds=len(te_c), train_rmse_end=float(tr_c[-1]), test_rmse_end=float(te_c[-1]),
                test_rmse_min=float(min(te_c)), optuna_first=float(optuna_hist[0]), optuna_best=float(min(optuna_hist)),
                optuna_best_trial=int(np.argmin(optuna_hist)) + 1, nn_epochs=int(m.n_iter_,))

def ranking_stage(task, SW, oof, indep):
    """Rank quality: per-sweep Spearman (grouped OOF), random candidate sets + close-pair ordering on independent designs."""
    y = SW[TARGET[task]].values; p = np.exp(oof["Proposed"]); rng = np.random.default_rng(SEED)
    per_base = []
    for b, g in SW.groupby("base_id"):
        if len(g) >= 5: per_base.append(stats.spearmanr(y[g.index], p[g.index]).statistic)
    ytest = np.exp(indep["yt"]); ptest = np.exp(indep["preds"][("eng", "Proposed")]); n = len(ytest)
    sp, kt, hit = [], [], []
    for _ in range(2000):
        s = rng.choice(n, 8, replace=False)
        sp.append(stats.spearmanr(ytest[s], ptest[s]).statistic); kt.append(stats.kendalltau(ytest[s], ptest[s]).statistic)
        hit.append(int(np.argmin(ptest[s]) in np.argsort(ytest[s])[:2]))
    # close pairs: true values within 10-30% of each other -> is the order right?
    ok = tot = 0
    for i in range(n):
        for j in range(i + 1, n):
            r = max(ytest[i], ytest[j]) / min(ytest[i], ytest[j])
            if 1.10 <= r <= 1.30:
                tot += 1; ok += int((ytest[i] < ytest[j]) == (ptest[i] < ptest[j]))
    return dict(sweep_spearman_mean=float(np.nanmean(per_base)), sweep_spearman_min=float(np.nanmin(per_base)), n_sweeps=len(per_base),
                set8_spearman_mean=float(np.nanmean(sp)), set8_spearman_p5=float(np.nanpercentile(sp, 5)), set8_kendall_mean=float(np.nanmean(kt)),
                top1_in_top2=float(np.mean(hit) * 100), close_pair_acc=float(ok / max(tot, 1) * 100), close_pairs=tot)

def tradeoff_stage(SW, oof_area, oof_time):
    """Controller-count sweeps: does the estimator recover area-up / time-down as G grows (held-out sweeps)?"""
    rows = []
    for b, g in SW.groupby("base_id"):
        h = g.copy(); h["G_"] = h.G
        base = h.iloc[0]
        gg = g[(g.n_sram == base.n_sram) & (g.n_rf == base.n_rf) & (g.n_excl == base.n_excl) & (g.D == base.D) & (g.W == base.W) & (g.wp == base.wp) & (g.rp == base.rp)].sort_values("G")
        if gg.G.nunique() < 3: continue
        ia = gg.index.values
        ya, yt = SW.area_um2.values[ia], SW.cycles.values[ia]; pa, pt = np.exp(oof_area["Proposed"][ia]), np.exp(oof_time["Proposed"][ia])
        rows.append(dict(base=b, n_G=len(ia), area_dir_ok=bool(np.all(np.diff(pa) >= -1e-9) == np.all(np.diff(ya) >= -1e-9)),
                         time_dir_ok=bool(np.all(np.diff(pt) <= 1e-9) == np.all(np.diff(yt) <= 1e-9)),
                         sp_area=stats.spearmanr(ya, pa).statistic, sp_time=stats.spearmanr(yt, pt).statistic,
                         pareto_agree=bool(set(np.argsort(ya * yt)[:1]) == set(np.argsort(pa * pt)[:1]))))
    d = pd.DataFrame(rows); return d

def size_stage(task, SW, oof, RD, indep):
    out = {}
    key = (SW.n_sram + SW.n_rf).values if task == "area" else (np.ceil((SW.n_sram + SW.n_rf) / SW.G) * SW.D).values
    for tag, y, p, k in (("grouped", SW[TARGET[task]].values, np.exp(oof["Proposed"]), key),
                         ("indep", RD[TARGET[task]].values, np.exp(indep["preds"][("eng", "Proposed")]),
                          (RD.n_sram + RD.n_rf).values if task == "area" else (np.ceil((RD.n_sram + RD.n_rf) / RD.G) * RD.D).values)):
        ape = np.abs(y - p) / y * 100; q = pd.qcut(pd.Series(k).rank(method="first"), 5, labels=False)
        t = pd.DataFrame({"q": q, "ape": ape, "hit": ape <= 10, "key": k}).groupby("q").agg(key_lo=("key", "min"), key_hi=("key", "max"), mape=("ape", "mean"),
                                                                                    acc=("hit", lambda s: s.mean() * 100), n=("ape", "size"))
        t.to_csv(f"{OUT}/error_by_size_{task}_{tag}.csv"); out[tag] = t
    return out

def divergence_stage(task, RD, indep):
    """Why R^2 and MAPE diverge: share of MAPE from the worst 1% samples and APE vs target magnitude."""
    y = RD[TARGET[task]].values; out = {}
    for feats in ("eng", "raw"):
        p = np.exp(indep["preds"][(feats, "Proposed")]); ape = np.abs(y - p) / y
        srt = np.sort(ape)[::-1]; k = max(1, int(round(0.01 * len(ape))))
        sm = y <= np.quantile(y, 0.25)
        out[feats] = dict(mape=float(ape.mean() * 100), share_worst1pct=float(srt[:k].sum() / ape.sum() * 100),
                          mape_small_q1=float(ape[sm].mean() * 100), mape_rest=float(ape[~sm].mean() * 100),
                          r2_lin=float(r2_score(y, p)), r2_log=float(r2_score(np.log(y), np.log(p))),
                          spearman_ape_y=float(stats.spearmanr(ape, y).statistic))
    return out

# ------------------------------------------------------------------------------------------
def main():
    df, SW, RD = load()
    print(f"sweep designs {len(SW)} (bases {SW.base_id.nunique()}), random designs {len(RD)}", flush=True)
    R = {}
    for task in ("time", "area"):
        print(f"===== {task} =====", flush=True)
        t = {}
        t["p1"] = cached(f"{task}_p1_random_cv", lambda: cv_stage(task, SW, "random"))
        t["p2"] = cached(f"{task}_p2_grouped_cv", lambda: cv_stage(task, SW, "grouped"))
        t["p3"] = cached(f"{task}_p3_indep", lambda: indep_stage(task, SW, RD))
        t["p4"] = cached(f"{task}_p4_extrap", lambda: extrap_stage(task, SW))
        t["abl"] = cached(f"{task}_ablation", lambda: ablation_stage(task, SW, RD))
        t["stk"] = cached(f"{task}_stacking_modes", lambda: stacking_mode_stage(task, SW, RD))
        t["seed"] = cached(f"{task}_seeds", lambda: seed_stage(task, SW, RD))
        t["conv"] = cached(f"{task}_convergence", lambda: convergence_stage(task, SW, RD, t["p3"]["optuna_hist"]))
        t["rank"] = ranking_stage(task, SW, t["p2"]["oof"], t["p3"])
        t["size"] = size_stage(task, SW, t["p2"]["oof"], RD, t["p3"])
        t["div"] = divergence_stage(task, RD, t["p3"])
        pm, gm = t["p3"]["preds"][("eng", "Proposed")], t["p3"]["preds"][("eng", "GBR")]
        t["ci"] = {"vs_GBR": boot_ci(t["p3"]["yt"], pm, gm), "vs_XGB-Optuna": boot_ci(t["p3"]["yt"], pm, t["p3"]["preds"][("eng", "XGBoost-Optuna")]),
                   "vs_GBR-Tuned": boot_ci(t["p3"]["yt"], pm, t["p3"]["preds"][("eng", "GBR-Tuned")])}
        R[task] = t
    R["tradeoff"] = tradeoff_stage(SW, R["area"]["p2"]["oof"], R["time"]["p2"]["oof"])
    R["meta"] = dict(n_sweep=len(SW), n_bases=int(SW.base_id.nunique()), n_random=len(RD), quick=QUICK)
    pickle.dump(R, open(f"{OUT}/ALL_RESULTS{'_QUICK' if QUICK else ''}.pkl", "wb"))
    write_outputs(R)

# ------------------------------------------------------------------------------------------
def fmt(x, d=1): return f"{x:.{d}f}"

def write_outputs(R):
    """CSV/Markdown summaries and a LaTeX macro file (of_numbers.tex) so the paper never retypes a number."""
    M = {}
    def put(k, v): M[k] = v
    md = ["# Open-flow replication results (auto-generated)\n", f"Dataset: {R['meta']}\n"]
    for task in ("area", "time"):
        t = R[task]; T = task[0].upper() + task[1:]
        for key, nm in (("p1", "RandomCV"), ("p2", "GroupedCV")):
            s = t[key]["summary"]
            md.append(f"\n## {task} - {nm} (mean+-SD over folds, accuracy within 10%)\n\n{s.round(2).to_string()}\n")
            for m_ in ("Proposed", "GBR", "XGBoost", "LightGBM", "NN", "PolyReg"):
                put(f"{task}{nm}{m_}", f"{s.loc[m_, ('acc','mean')]:.1f}\\,$\\pm$\\,{s.loc[m_, ('acc','std')]:.1f}")
            put(f"{task}{nm}Mape", f"{s.loc['Proposed', ('mape','mean')]:.1f}")
            put(f"{task}{nm}Rsq", f"{s.loc['Proposed', ('r2','mean')]:.4f}")
            best = s.drop("Proposed")[("acc", "mean")].idxmax(); put(f"{task}{nm}BestName", best)
            put(f"{task}{nm}BestAcc", f"{s.loc[best, ('acc','mean')]:.1f}\\,$\\pm$\\,{s.loc[best, ('acc','std')]:.1f}")
            sg = t[key]["sig"]
            put(f"{task}{nm}FriedmanP", pfmt(sg["friedman_p"])); put(f"{task}{nm}WilcoxP", pfmt(max(sg["wilcoxon_holm"].values())))
            put(f"{task}{nm}NFolds", str(sg["n_folds"]))
            t[key]["folds"].to_csv(f"{OUT}/{task}_{nm}_folds.csv", index=False)
            json.dump(sg, open(f"{OUT}/{task}_{nm}_significance.json", "w"), indent=1)
        p3 = t["p3"]["res"]; rows = [dict(feats=k[0], model=k[1], **v) for k, v in p3.items()]
        pd.DataFrame(rows).to_csv(f"{OUT}/{task}_indep_results.csv", index=False)
        md.append(f"\n## {task} - independent random designs\n\n{pd.DataFrame(rows).round(2).to_string(index=False)}\n")
        for m_ in ("Proposed", "GBR", "XGBoost", "LightGBM", "NN", "PolyReg", "XGBoost-Optuna", "GBR-Tuned"):
            r = p3[("eng", m_)]; put(f"{task}Indep{m_.replace('-', '')}", fmt(r["acc"]))
        put(f"{task}IndepMape", fmt(p3[("eng", "Proposed")]["mape"])); put(f"{task}IndepRsq", f"{p3[('eng','Proposed')]['r2']:.4f}")
        put(f"{task}IndepLogMae", f"{p3[('eng','Proposed')]['log_mae']:.3f}")
        put(f"{task}IndepRawProposed", fmt(p3[("raw", "Proposed")]["acc"])); put(f"{task}IndepRawGBR", fmt(p3[("raw", "GBR")]["acc"]))
        put(f"{task}IndepN", str(p3[("eng", "Proposed")]["n"]))
        ci = t["ci"]["vs_GBR"]; put(f"{task}IndepCI", f"{ci['lo']:.1f}--{ci['hi']:.1f}")
        for k, tag in (("vs_XGB-Optuna", "XgbOpt"), ("vs_GBR-Tuned", "GbrTuned"), ("vs_GBR", "Gbr")):
            c = t["ci"][k]; put(f"{task}Diff{tag}", f"{c['diff']:+.1f}"); put(f"{task}Diff{tag}CI", f"{c['dlo']:+.1f}, {c['dhi']:+.1f}")
        for s, v in t["p4"].items():
            md.append(f"\n- extrapolation {task} {s}: n={v['n_test']}  Proposed acc {v['Proposed']['acc']:.1f}  GBR {v['GBR']['acc']:.1f}  XGB {v['XGBoost']['acc']:.1f}  LR {v['LR']['acc']:.1f}  (MAPE P {v['Proposed']['mape']:.1f})\n")
            tag = {"largest_count_q5": "Big", "deepest_D512": "Deep", "widest_W64": "Wide", "most_controllers_G4": "GFour"}[s]
            put(f"{task}Ext{tag}Prop", fmt(v["Proposed"]["acc"])); put(f"{task}Ext{tag}Gbr", fmt(v["GBR"]["acc"])); put(f"{task}Ext{tag}N", str(v["n_test"]))
        ab = t["abl"]; ab.to_csv(f"{OUT}/{task}_ablation.csv", index=False); md.append(f"\n## {task} ablation (independent designs)\n\n{ab.round(2).to_string(index=False)}\n")
        g = lambda f, r: float(ab[(ab.features == f) & (ab.removed == r)].acc.iloc[0])
        put(f"{task}AblFull", fmt(g("eng", "none"))); put(f"{task}AblNoXgb", fmt(g("eng", "xgb"))); put(f"{task}AblNoLgbm", fmt(g("eng", "lgbm")))
        if task == "area": put("areaAblNoNn", fmt(g("eng", "nn")))
        put(f"{task}AblRaw", fmt(g("raw", "none")))
        sk = t["stk"]; md.append(f"\n## {task} stacking modes\n\n{json.dumps(sk, indent=1)}\n")
        for md_ in ("oof", "insample"):
            put(f"{task}Stk{md_}Train", fmt(sk[md_]["train"]["acc"])); put(f"{task}Stk{md_}Test", fmt(sk[md_]["test"]["acc"]))
        put(f"{task}SeedSd", fmt(t["seed"]["sd"])); put(f"{task}SeedMean", fmt(t["seed"]["mean"])); put(f"{task}SeedN", str(len(t["seed"]["accs"])))
        c = t["conv"]; put(f"{task}BestRound", str(c["best_round"])); put(f"{task}NRounds", str(c["n_rounds"]))
        put(f"{task}OptBestTrial", str(c["optuna_best_trial"])); md.append(f"\n## {task} convergence\n\n{json.dumps(c, indent=1)}\n")
        r = t["rank"]; md.append(f"\n## {task} ranking\n\n{json.dumps(r, indent=1)}\n")
        put(f"{task}SweepSpearman", f"{r['sweep_spearman_mean']:.3f}"); put(f"{task}SweepSpearmanMin", f"{r['sweep_spearman_min']:.2f}")
        put(f"{task}SetSpearman", f"{r['set8_spearman_mean']:.3f}"); put(f"{task}SetKendall", f"{r['set8_kendall_mean']:.3f}")
        put(f"{task}TopTwo", f"{r['top1_in_top2']:.0f}"); put(f"{task}ClosePair", f"{r['close_pair_acc']:.0f}"); put(f"{task}ClosePairN", str(r["close_pairs"]))
        for tag, tb in t["size"].items():
            md.append(f"\n## {task} error by size ({tag})\n\n{tb.round(2).to_string()}\n")
        sg = t["size"]["indep"]; put(f"{task}SizeSmallAcc", fmt(sg.acc.iloc[0])); put(f"{task}SizeLargeAcc", fmt(sg.acc.iloc[-1]))
        sg2 = t["size"]["grouped"]; put(f"{task}SizeSmallMape", fmt(sg2.mape.iloc[0])); put(f"{task}SizeLargeMape", fmt(sg2.mape.iloc[-1]))
        dv = t["div"]; md.append(f"\n## {task} R2-vs-MAPE diagnosis\n\n{json.dumps(dv, indent=1)}\n")
        put(f"{task}DivRawMape", fmt(dv["raw"]["mape"])); put(f"{task}DivRawShare", fmt(dv["raw"]["share_worst1pct"], 0))
        put(f"{task}DivRawRsq", f"{dv['raw']['r2_lin']:.4f}"); put(f"{task}DivRawRsqLog", f"{dv['raw']['r2_log']:.4f}")
        put(f"{task}DivEngShare", fmt(dv["eng"]["share_worst1pct"], 0))
    td = R["tradeoff"]; td.to_csv(f"{OUT}/tradeoff_G_sweeps.csv", index=False)
    md.append(f"\n## Area/time trade-off over controller count\n\n{td.round(3).to_string(index=False)}\n")
    put("tradeN", str(len(td))); put("tradeAreaDir", fmt(td.area_dir_ok.mean() * 100, 0)); put("tradeTimeDir", fmt(td.time_dir_ok.mean() * 100, 0))
    put("tradeSpArea", f"{td.sp_area.mean():.2f}"); put("tradeSpTime", f"{td.sp_time.mean():.2f}"); put("tradePareto", fmt(td.pareto_agree.mean() * 100, 0))
    put("areaOptTrials", str(OPTUNA_TRIALS)); put("nSweep", f"{R['meta']['n_sweep']:,}"); put("nBases", str(R["meta"]["n_bases"])); put("nRandom", str(R["meta"]["n_random"]))
    open(f"{OUT}/RESULTS.md", "w").write("\n".join(md))
    with open(f"{OUT}/of_numbers.tex", "w") as f:
        f.write("% auto-generated by openflow_analyses.py -- do not edit by hand\n")
        for k, v in M.items():
            f.write("\\newcommand{\\of%s}{%s}\n" % (k, v))
    print("wrote", f"{OUT}/of_numbers.tex", len(M), "macros", flush=True)

def pfmt(p):
    if p >= 0.001: return f"{p:.3f}"
    m, e = f"{p:.1e}".split("e"); return f"{m}\\times10^{{{int(e)}}}"

if __name__ == "__main__":
    try:
        main()
    except Budget as b:
        print(f"BUDGET REACHED before unit {b}; re-run to continue", flush=True); sys.exit(3)
