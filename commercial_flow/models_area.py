"""Model definitions for MBIST area prediction (proposed stacked ensemble + baselines)."""
import io, time, joblib
import numpy as np, pandas as pd
import optuna
from sklearn.linear_model import LinearRegression, Ridge, LassoCV
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import (AdaBoostRegressor, GradientBoostingRegressor,
                              RandomForestRegressor)
from sklearn.tree import DecisionTreeRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.compose import TransformedTargetRegressor
from sklearn.model_selection import KFold
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from common import SEED, RAW_AREA, ENG_AREA, Prep, oof_kfold, acc10

optuna.logging.set_verbosity(optuna.logging.WARNING)

# --------------------------------------------------------------- proposed ensemble
XGB_P = dict(max_depth=7, learning_rate=0.0135, n_estimators=850, subsample=0.92,
             colsample_bytree=0.87, reg_alpha=0.15, reg_lambda=0.35)
LGB_P = dict(max_depth=7, learning_rate=0.013, n_estimators=850, subsample=0.92,
             colsample_bytree=0.87, reg_alpha=0.15, reg_lambda=0.35)

def keras_nn(input_dim):
    import tensorflow as tf
    from tensorflow.keras import Sequential
    from tensorflow.keras.layers import Dense, BatchNormalization, Dropout, Input
    m = Sequential([Input((input_dim,)),
                    Dense(512, activation="swish"), BatchNormalization(), Dropout(0.3),
                    Dense(256, activation="swish"), BatchNormalization(),
                    Dense(128, activation="swish"), Dropout(0.2),
                    Dense(1, activation="linear")])
    m.compile(loss="huber", optimizer=tf.keras.optimizers.Adam(learning_rate=5e-4))
    return m

class KerasReg:
    """Feed-forward NN of the paper (512-256-128, Swish, BN, dropout, Huber loss).
    Target is z-scored internally; early stopping on a 20% validation split."""
    def __init__(self, epochs=300, early_stop=True, seed=SEED):
        self.epochs, self.early_stop, self.seed = epochs, early_stop, seed
    def fit(self, X, y):
        import tensorflow as tf
        tf.keras.utils.set_random_seed(self.seed)
        self.mu, self.sd = float(np.mean(y)), float(np.std(y)) or 1.0
        self.m = keras_nn(X.shape[1])
        cb = [tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=30,
                                               restore_best_weights=True)] if self.early_stop else []
        self.hist = self.m.fit(X, (np.asarray(y) - self.mu) / self.sd, validation_split=0.2,
                               epochs=self.epochs, batch_size=128, verbose=0, callbacks=cb)
        return self
    def predict(self, X):
        return self.m.predict(X, verbose=0, batch_size=1024).ravel() * self.sd + self.mu
    def n_params(self):
        return int(self.m.count_params())

BASE_NAMES = ["XGBoost", "LightGBM", "NN"]

def make_base(i):
    if i == 0: return XGBRegressor(**XGB_P, objective="reg:squarederror", random_state=SEED, n_jobs=4)
    if i == 1: return LGBMRegressor(**LGB_P, random_state=SEED, n_jobs=4, verbose=-1)
    return KerasReg()

def make_meta():
    return GradientBoostingRegressor(loss="quantile", alpha=0.5, n_estimators=200, random_state=SEED)

class StackedArea:
    """XGBoost + LightGBM + NN base learners, Gradient Boosting (median) meta-learner.
    fe=True : 12 engineered features -> standardize -> degree-2 polynomial; log1p target.
    fe=False: 7 raw features -> standardize; raw target."""
    def __init__(self, fe=True, k=5, bases=(0, 1, 2)):
        self.fe, self.k, self.bases = fe, k, tuple(bases)
    def _xy(self, df):
        X = df[ENG_AREA if self.fe else RAW_AREA].values.astype(float)
        y = df["MBIST Area"].values.astype(float)
        return X, (np.log1p(y) if self.fe else y)
    def fit(self, df):
        t0 = time.perf_counter()
        X, y = self._xy(df)
        self.prep = Prep(poly=self.fe).fit(X); Z = self.prep.transform(X)
        oof = np.zeros((len(y), 3))
        for tr, va in oof_kfold(len(y), self.k):
            Zp = Prep(poly=self.fe).fit(X[tr]); Ztr, Zva = Zp.transform(X[tr]), Zp.transform(X[va])
            for i in self.bases:
                oof[va, i] = make_base(i).fit(Ztr, y[tr]).predict(Zva)
        self.base, self.btime = {}, {}
        for i in self.bases:
            t1 = time.perf_counter(); self.base[i] = make_base(i).fit(Z, y)
            self.btime[i] = time.perf_counter() - t1
        self.oof = oof
        self.meta = {}
        subsets = [self.bases] + ([tuple(b for b in self.bases if b != j) for j in self.bases]
                                  if len(self.bases) == 3 else [])
        for s in subsets:
            self.meta[s] = make_meta().fit(oof[:, list(s)], y)
        self.train_time = time.perf_counter() - t0
        return self
    def _inv(self, p):
        return np.expm1(p) if self.fe else p
    def base_preds(self, df):
        X, _ = self._xy(df); Z = self.prep.transform(X)
        P = np.zeros((len(X), 3))
        for i in self.bases: P[:, i] = self.base[i].predict(Z)
        return P
    def predict(self, df, subset=None, P=None):
        s = tuple(subset) if subset is not None else self.bases
        P = self.base_preds(df) if P is None else P
        return self._inv(self.meta[s].predict(P[:, list(s)]))
    def predict_base(self, df, i, P=None):
        P = self.base_preds(df) if P is None else P
        return self._inv(P[:, i])

# --------------------------------------------------------------- original (as-published) protocol
def original_protocol_area(df):
    """Reproduces MBIST_areaPrediction.py: scaler fit on ALL rows before the split,
    meta-learner trained on in-sample base predictions, NN without early stopping,
    accuracy with strict '<' 0.10."""
    from sklearn.model_selection import train_test_split
    X = StandardScaler().fit_transform(df[ENG_AREA].values.astype(float))
    y = np.log1p(df["MBIST Area"].values)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=SEED)
    pf = PolynomialFeatures(2, include_bias=False).fit(Xtr)
    Ptr, Pte = pf.transform(Xtr), pf.transform(Xte)
    m = [make_base(0).fit(Ptr, ytr), make_base(1).fit(Ptr, ytr), KerasReg(early_stop=False).fit(Ptr, ytr)]
    Ztr = np.column_stack([b.predict(Ptr) for b in m]); Zte = np.column_stack([b.predict(Pte) for b in m])
    meta = make_meta().fit(Ztr, ytr)
    yt, pt = np.expm1(yte), np.expm1(meta.predict(Zte))
    out = {"ensemble_strict": float(100 * np.mean(np.abs(pt - yt) / yt < 0.10)),
           "ensemble_le": acc10(yt, pt)}
    for nm, b, thr in zip(BASE_NAMES, m, [0.05, 0.05, 0.10]):
        pb = np.expm1(b.predict(Pte))
        out[nm + "_at_code_threshold"] = float(100 * np.mean(np.abs(pb - yt) / yt < thr))
        out[nm + "_at_10pct"] = acc10(yt, pb)
    return out

# --------------------------------------------------------------- baselines (equal tuning budget)
def _mlp(p, fe):
    layers = tuple([p["width"]] * p["n_layers"])
    m = MLPRegressor(hidden_layer_sizes=layers, alpha=p["alpha"], learning_rate_init=p["lr"],
                     batch_size=p["batch"], max_iter=1000, early_stopping=True,
                     n_iter_no_change=30, random_state=SEED)
    return TransformedTargetRegressor(regressor=m, transformer=StandardScaler())

SPACES = {
    "PolyReg": lambda t: dict(degree=t.suggest_int("degree", 2, 3),
                              alpha=t.suggest_float("alpha", 1e-8, 10, log=True)),
    "AdaBoost": lambda t: dict(n_estimators=t.suggest_int("n_estimators", 50, 500),
                               learning_rate=t.suggest_float("learning_rate", 0.01, 1.0, log=True),
                               max_depth=t.suggest_int("max_depth", 2, 10),
                               loss=t.suggest_categorical("loss", ["linear", "square"])),
    "GBR": lambda t: dict(n_estimators=t.suggest_int("n_estimators", 100, 1000),
                          learning_rate=t.suggest_float("learning_rate", 0.01, 0.3, log=True),
                          max_depth=t.suggest_int("max_depth", 2, 8),
                          subsample=t.suggest_float("subsample", 0.5, 1.0),
                          min_samples_leaf=t.suggest_int("min_samples_leaf", 1, 20)),
    "RF": lambda t: dict(n_estimators=t.suggest_int("n_estimators", 100, 500),
                         max_depth=t.suggest_int("max_depth", 4, 30),
                         min_samples_leaf=t.suggest_int("min_samples_leaf", 1, 10),
                         max_features=t.suggest_categorical("max_features", [1.0, 0.5, "sqrt"])),
    "KNN": lambda t: dict(n_neighbors=t.suggest_int("n_neighbors", 1, 30),
                          weights=t.suggest_categorical("weights", ["uniform", "distance"]),
                          p=t.suggest_int("p", 1, 2)),
    "MLP": lambda t: dict(n_layers=t.suggest_int("n_layers", 1, 3),
                          width=t.suggest_categorical("width", [32, 64, 128, 256, 512]),
                          alpha=t.suggest_float("alpha", 1e-6, 1e-2, log=True),
                          lr=t.suggest_float("lr", 1e-4, 1e-2, log=True),
                          batch=t.suggest_categorical("batch", [64, 128, 256])),
    "XGBoost": lambda t: dict(n_estimators=t.suggest_int("n_estimators", 200, 1500),
                              learning_rate=t.suggest_float("learning_rate", 0.005, 0.3, log=True),
                              max_depth=t.suggest_int("max_depth", 3, 10),
                              subsample=t.suggest_float("subsample", 0.5, 1.0),
                              colsample_bytree=t.suggest_float("colsample_bytree", 0.5, 1.0),
                              reg_alpha=t.suggest_float("reg_alpha", 1e-4, 1.0, log=True),
                              reg_lambda=t.suggest_float("reg_lambda", 1e-4, 1.0, log=True)),
    "LightGBM": lambda t: dict(n_estimators=t.suggest_int("n_estimators", 200, 1500),
                               learning_rate=t.suggest_float("learning_rate", 0.005, 0.3, log=True),
                               num_leaves=t.suggest_int("num_leaves", 8, 128),
                               min_child_samples=t.suggest_int("min_child_samples", 5, 50),
                               subsample=t.suggest_float("subsample", 0.5, 1.0),
                               colsample_bytree=t.suggest_float("colsample_bytree", 0.5, 1.0),
                               reg_alpha=t.suggest_float("reg_alpha", 1e-4, 1.0, log=True),
                               reg_lambda=t.suggest_float("reg_lambda", 1e-4, 1.0, log=True)),
}

def build(name, p, fe):
    if name == "LR": return LinearRegression()
    if name == "LassoCV": return LassoCV(cv=5, n_alphas=100, max_iter=50000, random_state=SEED)
    if name == "PolyReg": return make_pipeline(PolynomialFeatures(p["degree"], include_bias=False), Ridge(alpha=p["alpha"]))
    if name == "AdaBoost":
        return AdaBoostRegressor(estimator=DecisionTreeRegressor(max_depth=p["max_depth"]),
                                 n_estimators=p["n_estimators"], learning_rate=p["learning_rate"],
                                 loss=p["loss"], random_state=SEED)
    if name == "GBR": return GradientBoostingRegressor(**p, random_state=SEED)
    if name == "RF": return RandomForestRegressor(**p, random_state=SEED, n_jobs=4)
    if name == "KNN": return KNeighborsRegressor(**p)
    if name == "MLP": return _mlp(p, fe)
    if name == "XGBoost": return XGBRegressor(**p, random_state=SEED, n_jobs=4)
    if name == "LightGBM": return LGBMRegressor(**p, subsample_freq=1, random_state=SEED, n_jobs=4, verbose=-1)
    raise KeyError(name)

class Baseline:
    """Wraps a baseline with the shared preprocessing (train-only scaling) and target handling."""
    def __init__(self, name, fe, params=None):
        self.name, self.fe, self.p = name, fe, params or {}
    def _xy(self, df):
        X = df[ENG_AREA if self.fe else RAW_AREA].values.astype(float)
        y = df["MBIST Area"].values.astype(float)
        return X, y
    def fit(self, df):
        X, y = self._xy(df)
        self.prep = Prep(poly=False).fit(X)
        self.m = build(self.name, self.p, self.fe).fit(self.prep.transform(X), np.log1p(y) if self.fe else y)
        return self
    def predict(self, df):
        X, _ = self._xy(df)
        p = self.m.predict(self.prep.transform(X))
        # log predictions are clipped to a physical range so that extrapolating models
        # produce large (but finite) errors instead of overflowing
        return np.expm1(np.clip(p, 0.0, 20.0)) if self.fe else p

def tune(name, df, fe, n_trials=40, cv=3):
    """Optuna TPE search, objective = mean K-fold CV MAPE (original scale) on the TRAINING partition."""
    if name not in SPACES: return {}
    folds = list(KFold(cv, shuffle=True, random_state=SEED).split(np.arange(len(df))))
    def obj(t):
        p = SPACES[name](t); errs = []
        for tr, va in folds:
            b = Baseline(name, fe, p).fit(df.iloc[tr]); pr = b.predict(df.iloc[va])
            y = df["MBIST Area"].values[va]
            pr = np.where(np.isfinite(pr), pr, 1e12)
            errs.append(np.mean(np.abs(pr - y) / y))
        return float(np.mean(errs))
    st = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=SEED))
    st.optimize(obj, n_trials=n_trials, n_jobs=2)
    return st.best_params

class RegimeLR:
    """Domain-structured linear model: one ordinary least-squares fit per regime
    (memory type x clock-domain count) on included/excluded count and macro geometry.
    Encodes the controller-per-clock-domain structure explicitly; no learned non-linearity."""
    def fit(self, df):
        self.m = {}
        cols = ["Included", "Excluded Memories", "Size of Address", "Data Width"]
        self.cols = cols
        for k, g in df.groupby(["Type", "No. of Clock Domains"]):
            X = g[cols].values.astype(float)
            X = np.c_[X, X[:, 0] * X[:, 2] * X[:, 3] / 1e3]
            self.m[k] = LinearRegression().fit(X, g["MBIST Area"].values)
        self.glob = LinearRegression().fit(df[RAW_AREA].values, df["MBIST Area"].values)
        return self
    def predict(self, df):
        out = np.zeros(len(df))
        for k, idx in df.groupby(["Type", "No. of Clock Domains"]).indices.items():
            g = df.iloc[idx]
            X = g[self.cols].values.astype(float); X = np.c_[X, X[:, 0] * X[:, 2] * X[:, 3] / 1e3]
            out[idx] = self.m[k].predict(X) if k in self.m else self.glob.predict(g[RAW_AREA].values)
        return np.maximum(out, 1.0)

def model_bytes(obj):
    b = io.BytesIO(); joblib.dump(obj, b); return b.getbuffer().nbytes
