"""Open-flow v3 analysis library: features, structural cost drivers (uniform, mixed-size and real designs),
SHE (structural NNLS model x boosted residual), and generic baselines."""
import json, math, warnings
import numpy as np, pandas as pd
from scipy.optimize import nnls
from sklearn.ensemble import GradientBoostingRegressor, StackingRegressor
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
import mbist_generator as g
from synthesize import nand_area, NODES
warnings.filterwarnings("ignore"); SEED = 42
NAND = {n: nand_area(n) for n in NODES}
clog = lambda x: float(max(1, math.ceil(math.log2(x))))
def to_c(r):
    r = {k: int(r[k]) for k in g.KEYS if k in r}; r.setdefault('fz', 0)
    return dict(rams=[('S', r['D'], r['W'])] * r['n_sram'] + [('R', r['D'], r['W'])] * r['n_rf'], roms=[(r['D'], r['W'])] * r['n_rom'],
                G=r['G'] if r['n_sram'] + r['n_rf'] else 0, wp=r['wp'], rp=r['rp'], algo=r['algo'], sr=r['sr'], sc=r['sc'], fz=r['fz'] if (r['sr'] or r['sc']) else 0, n_excl=r['n_excl'])
NAMES = ['const', 'ctrl', 'ctrl_AW', 'ctrl_algo', 'addr_mux', 'data_mux', 'mask', 'cmp', 'flags', 'rr_regs', 'rr_cmp', 'rr_alloc', 'rc_regs', 'rc_dec', 'rc_pri',
         'rom_misr', 'rom_mux', 'rom_ctrl', 'rom_n', 'fz_bits', 'fz_steer', 'fz_ctrl']
def drv(c):
    """Structural cost drivers of a design (sums over memories), shared by uniform, mixed-size and real designs."""
    R, O = c['rams'], c['roms']; wp, rp, sr, sc, G, fz = c['wp'], c['rp'], c['sr'], c['sc'], c['G'], c.get('fz', 0)
    pw = g.per_word(c['algo'], wp); f = dict.fromkeys(NAMES, 0.0); f['const'] = 1.0
    groups = [[] for _ in range(G)]
    for k, r in enumerate(R): groups[k % G].append(r)
    f['ctrl'] = float(G); f['ctrl_AW'] = sum(max(clog(r[1]) for r in grp) for grp in groups if grp); f['ctrl_algo'] = G * pw
    fb = 0.0
    for t, D, W in R:
        AW, CW = clog(D), clog(W); f['addr_mux'] += AW * (wp + rp); f['data_mux'] += W * wp; f['mask'] += W * wp if t == 'R' else 0; f['cmp'] += W * rp; f['flags'] += 1
        f['rr_regs'] += sr * (AW + 1); f['rr_cmp'] += sr * AW * (wp + rp); f['rr_alloc'] += sr; f['rc_regs'] += sc * (CW + 1); f['rc_dec'] += sc * W; f['rc_pri'] += W * (sc > 0)
        fb += sr * (AW + 1) + sc * (CW + 1)
        if fz: f['fz_steer'] += sc * W * rp
    if fz: f['fz_bits'] = fb; f['fz_ctrl'] = clog(fb + 1)
    for D, W in O: f['rom_misr'] += W; f['rom_mux'] += clog(D); f['rom_n'] += 1
    if O: f['rom_ctrl'] = max(clog(D) for D, W in O) + 1
    return f
def tdrv(c):
    pw = g.per_word(c['algo'], c['wp']); G = c['G']; R, O = c['rams'], c['roms']
    if R:
        groups = [[] for _ in range(G)]
        for k, r in enumerate(R): groups[k % G].append(r)
        work = max(sum(r[1] for r in grp) * pw for grp in groups); nmax = max(len(grp) for grp in groups)
    else: work = nmax = 0
    return dict(rw=work, rn=nmax, rc=1.0 if R else 0.0, ow=sum(D for D, W in O), on=len(O), oc=1.0 if O else 0.0)
def gfeats(cs):
    """Generic (engineered) features for any design: counts, mean/max geometry, algorithm, ports, repair, fuse."""
    rows = []
    for c in cs:
        R, O = c['rams'], c['roms']; allm = [(r[1], r[2]) for r in R] + list(O); nW, nR = g.algo_counts(c['algo'])
        D = np.mean([m[0] for m in allm]); W = np.mean([m[1] for m in allm]); n_ram = len(R)
        x = dict(n_sram=sum(r[0] == 'S' for r in R), n_rf=sum(r[0] == 'R' for r in R), n_rom=len(O), n_excl=c.get('n_excl', 0), G=c['G'], D=D, W=W, Dmax=max(m[0] for m in allm),
                 wp=c['wp'], rp=c['rp'], algo=c['algo'], nW=nW, nR=nR, per_word=nW * c['wp'] + nR, sr=c['sr'], sc=c['sc'], fz=c.get('fz', 0), n_ram=n_ram)
        x['AW'] = clog(D); x['CW'] = clog(W); x['n_max'] = math.ceil(n_ram / max(c['G'], 1)) if n_ram else 0
        x['work'] = x['n_max'] * D * x['per_word']; x['rom_work'] = len(O) * D; x['collar'] = n_ram * (x['AW'] + W) * (c['wp'] + c['rp']); x['cmpb'] = n_ram * W * c['rp']
        x['repair_bits'] = n_ram * (c['sr'] * (x['AW'] + 1) + c['sc'] * (x['CW'] + 1)); x['total_bits'] = sum(m[0] * m[1] for m in allm)
        rows.append(x)
    return pd.DataFrame(rows)
class SHE:
    """Structure-aware hybrid estimator (open-flow instance): NNLS on cost drivers (relative-error weights), times a boosted
    model of the log residual. task='area' (gate equivalents) or 'time' (cycles: max of RAM and ROM schedules)."""
    def __init__(self, task='area', resid=True): self.task, self.resid = task, resid
    def _X(self, cs): return pd.DataFrame([drv(c) for c in cs])[NAMES] if self.task == 'area' else pd.DataFrame([tdrv(c) for c in cs])
    def _base(self, X):
        if self.task == 'area': return np.maximum(X.values @ self.coef_, 1e-6)
        r = X[['rw', 'rn', 'rc']].values @ self.cr_ * (X.rc.values > 0); o = X[['ow', 'on', 'oc']].values @ self.co_ * (X.oc.values > 0)
        return np.maximum(np.maximum(r, o), 1.0)
    def fit(self, cs, y):
        X = self._X(cs); w = 1.0 / np.maximum(y, 1e-9)
        if self.task == 'area': self.coef_, _ = nnls(X.values * w[:, None], np.ones(len(y)))
        else:
            ri = ((X.rc > 0) & (X.oc == 0)).values; oi = ((X.oc > 0) & (X.rc == 0)).values
            self.cr_, _ = nnls(X[['rw', 'rn', 'rc']].values[ri] * w[ri, None], np.ones(ri.sum()))
            self.co_, _ = nnls(X[['ow', 'on', 'oc']].values[oi] * w[oi, None], np.ones(oi.sum())) if oi.sum() >= 3 else (np.array([1.0, 0.0, 4.0]), 0)
        self.rm_ = None
        if self.resid:
            self.rm_ = GradientBoostingRegressor(n_estimators=150, max_depth=3, learning_rate=0.05, subsample=0.8, random_state=SEED).fit(gfeats(cs), np.log(y / self._base(X)))
        return self
    def predict(self, cs, struct_only=False):
        b = self._base(self._X(cs))
        return b if (struct_only or self.rm_ is None) else b * np.exp(self.rm_.predict(gfeats(cs)))
AX = dict(max_depth=7, learning_rate=0.0135, n_estimators=850, subsample=0.92, colsample_bytree=0.87, reg_alpha=0.15, reg_lambda=0.35)
def generic(name):
    if name == 'GBR': return GradientBoostingRegressor(random_state=SEED)
    if name == 'XGBoost': return XGBRegressor(**AX, random_state=SEED, n_jobs=1, tree_method='hist')
    if name == 'Stack':
        base = [('xgb', XGBRegressor(**AX, random_state=SEED, n_jobs=1, tree_method='hist')), ('lgbm', LGBMRegressor(**AX, random_state=SEED, verbose=-1, n_jobs=1)),
                ('nn', Pipeline([('sc', StandardScaler()), ('m', MLPRegressor((128, 64), early_stopping=True, max_iter=500, random_state=SEED))]))]
        return StackingRegressor(base, GradientBoostingRegressor(random_state=SEED), cv=3)
class Generic:
    """Generic learner on engineered features with a log target (as in Section 5)."""
    def __init__(self, name): self.name = name
    def fit(self, cs, y): self.m_ = generic(self.name).fit(gfeats(cs), np.log(y)); return self
    def predict(self, cs): return np.exp(self.m_.predict(gfeats(cs)))
def acc(y, p): ape = np.abs(p - y) / y; return float((ape <= .1).mean() * 100), float(ape.mean() * 100)
