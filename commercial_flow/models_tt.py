"""Model definitions for MBIST test-cycle prediction (proposed ensemble, closed form, baselines)."""
import json, time, sys, os, io, joblib
import numpy as np, pandas as pd, optuna
from sklearn.model_selection import train_test_split, KFold, GroupKFold
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.neighbors import KNeighborsRegressor
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from common import *
from models_area import SPACES, build, model_bytes

optuna.logging.set_verbosity(optuna.logging.WARNING)
set_seeds()
Y = "Test Cycle"
LGB_TT = dict(n_estimators=1500, learning_rate=0.015, max_depth=10, subsample=0.8,
              colsample_bytree=0.85, reg_alpha=0.05, reg_lambda=0.5)

def xgb_space(t):
    return dict(n_estimators=t.suggest_int("n_estimators", 500, 2000),
                learning_rate=t.suggest_float("learning_rate", 0.005, 0.03, log=True),
                max_depth=t.suggest_int("max_depth", 4, 12),
                subsample=t.suggest_float("subsample", 0.6, 1.0),
                colsample_bytree=t.suggest_float("colsample_bytree", 0.6, 1.0),
                gamma=t.suggest_float("gamma", 1e-4, 1.0, log=True),
                reg_alpha=t.suggest_float("reg_alpha", 1e-4, 1.0, log=True),
                reg_lambda=t.suggest_float("reg_lambda", 1e-4, 1.0, log=True))

def XY(d, fe):
    X = d[ENG_TT if fe else RAW_TT].values.astype(float)
    y = d[Y].values.astype(float)
    return X, (np.log1p(y) if fe else y)

class StackedTT:
    """XGBoost (Optuna, 100 trials, 3-fold CV MAE on the training partition) + LightGBM,
    Ridge meta-learner on 5-fold out-of-fold predictions."""
    def __init__(self, fe=True, n_trials=100, xgb_params=None):
        self.fe, self.n_trials, self.xp = fe, n_trials, xgb_params
    def fit(self, d):
        t0 = time.perf_counter()
        X, y = XY(d, self.fe)
        self.prep = Prep().fit(X); Z = self.prep.transform(X)
        if self.xp is None:
            folds = list(KFold(3, shuffle=True, random_state=SEED).split(Z))
            def obj(t):
                p = xgb_space(t); e = []
                for a, b in folds:
                    m = XGBRegressor(**p, random_state=SEED, n_jobs=2, tree_method="hist").fit(Z[a], y[a])
                    e.append(np.mean(np.abs(m.predict(Z[b]) - y[b])))
                return float(np.mean(e))
            st = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=SEED))
            st.optimize(obj, n_trials=self.n_trials, n_jobs=4)
            self.xp = st.best_params
        self.tune_time = time.perf_counter() - t0
        mk = [lambda: XGBRegressor(**self.xp, random_state=SEED, n_jobs=2, tree_method="hist"),
              lambda: LGBMRegressor(**LGB_TT, random_state=SEED, n_jobs=2, verbose=-1)]
        oof = np.zeros((len(y), 2))
        for a, b in oof_kfold(len(y)):
            pp = Prep().fit(X[a])
            for i in range(2):
                oof[b, i] = mk[i]().fit(pp.transform(X[a]), y[a]).predict(pp.transform(X[b]))
        self.base, self.btime = [], []
        for i in range(2):
            t1 = time.perf_counter(); self.base.append(mk[i]().fit(Z, y)); self.btime.append(time.perf_counter() - t1)
        self.meta = {s: Ridge(alpha=1.0).fit(oof[:, list(s)], y) for s in [(0, 1), (0,), (1,)]}
        self.train_time = time.perf_counter() - t0
        return self
    def inv(self, p): return np.expm1(p) if self.fe else p
    def P(self, d):
        Z = self.prep.transform(XY(d, self.fe)[0]); return np.column_stack([b.predict(Z) for b in self.base])
    def predict(self, d, s=(0, 1), P=None):
        P = self.P(d) if P is None else P
        return self.inv(self.meta[s].predict(P[:, list(s)]))

class ClosedForm:
    """Structured linear regression on the address-space size N = rows x columns and the
    number of port passes: cycles = a*N + b + m*(c*N + d), m = 1 for multi-port memories.
    Coefficients are fitted by OLS on the training partition (not hard-coded)."""
    def f(self, d):
        N = d["Row_x_Col"].values.astype(float); m = d["MultiPort"].values.astype(float)
        return np.c_[N, m * N, m]
    def fit(self, d):
        self.m = LinearRegression().fit(self.f(d), d[Y].values); return self
    def predict(self, d): return self.m.predict(self.f(d))

class BaseTT:
    def __init__(self, name, fe, p=None): self.name, self.fe, self.p = name, fe, p or {}
    def fit(self, d):
        X, y = XY(d, self.fe); self.prep = Prep().fit(X)
        self.m = build(self.name, self.p, self.fe).fit(self.prep.transform(X), y); return self
    def predict(self, d):
        p = self.m.predict(self.prep.transform(XY(d, self.fe)[0]))
        return np.expm1(p) if self.fe else p

def tune_tt(name, d, fe, n_trials=100):
    if name not in SPACES: return {}
    folds = list(KFold(3, shuffle=True, random_state=SEED).split(np.arange(len(d))))
    def obj(t):
        p = SPACES[name](t); e = []
        for a, b in folds:
            pr = BaseTT(name, fe, p).fit(d.iloc[a]).predict(d.iloc[b]); y = d[Y].values[b]
            pr = np.where(np.isfinite(pr), pr, 1e15); e.append(np.mean(np.abs(pr - y) / y))
        return float(np.mean(e))
    st = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=SEED))
    st.optimize(obj, n_trials=n_trials, n_jobs=4)
    return st.best_params

def original_protocol_tt(d):
    """As in MBIST_testTimePrediction.py: Optuna objective = MAE on the TEST split; meta on
    in-sample predictions; accuracy thresholds 2% (XGB), 5% (LGBM), 10% (ensemble)."""
    X, y = d[ENG_TT].values.astype(float), np.log1p(d[Y].values)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=SEED)
    sc = Prep().fit(Xtr); Ztr, Zte = sc.transform(Xtr), sc.transform(Xte)
    def obj(t):
        m = XGBRegressor(**xgb_space(t), random_state=SEED, n_jobs=1, tree_method="hist").fit(Ztr, ytr)
        return float(np.mean(np.abs(m.predict(Zte) - yte)))
    st = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=SEED))
    st.optimize(obj, n_trials=100)
    x = XGBRegressor(**st.best_params, random_state=SEED, n_jobs=1, tree_method="hist").fit(Ztr, ytr)
    l = LGBMRegressor(**LGB_TT, random_state=SEED, n_jobs=1, verbose=-1).fit(Ztr, ytr)
    r = Ridge(alpha=1.0).fit(np.c_[x.predict(Ztr), l.predict(Ztr)], ytr)
    yt = np.expm1(yte); pe = np.expm1(r.predict(np.c_[x.predict(Zte), l.predict(Zte)]))
    px, pl = np.expm1(x.predict(Zte)), np.expm1(l.predict(Zte))
    rel = lambda p: np.abs(p - yt) / yt
    return {"ensemble_le10": float(100 * (rel(pe) <= .1).mean()),
            "XGB_at_2pct": float(100 * (rel(px) < .02).mean()), "XGB_at_10pct": float(100 * (rel(px) <= .1).mean()),
            "LGBM_at_5pct": float(100 * (rel(pl) < .05).mean()), "LGBM_at_10pct": float(100 * (rel(pl) <= .1).mean()),
            "xgb_params": st.best_params}
