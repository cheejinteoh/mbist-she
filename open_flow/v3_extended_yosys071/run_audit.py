"""E9 counterfactual attribution and E10 falsification search (see gen_audit.py). Models are trained on the base
designs plus the paired fuse designs (so every hardware block occurs in training). Writes OUT['E9'], OUT['E10'].
E9: for each base design and each removed block, the measured marginal area A(base) - A(without block) is compared
    with each model's predicted marginal area pred(base) - pred(without block).
E10: accuracy on the 50 designs selected to be hardest for SHE, and whether the range flag marks the failures."""
import json
import numpy as np, pandas as pd
from sklearn.neighbors import NearestNeighbors
import analysis_lib
from analysis_lib import SHE, Generic, to_c, NAND
MOD = ['SHE', 'Struct', 'GBR', 'XGBoost', 'Stack']
def load(name):
    d = pd.read_csv(f'data/{name}_nangate45.csv'); d['fz'] = d.get('fz', 0); return d
tr = pd.concat([load('core'), load('fuse')], ignore_index=True); ct = [to_c(r) for r in tr.to_dict('records')]; yt = tr.area.values / NAND['nangate45']
M = {'SHE': SHE('area').fit(ct, yt), 'GBR': Generic('GBR').fit(ct, yt), 'XGBoost': Generic('XGBoost').fit(ct, yt), 'Stack': Generic('Stack').fit(ct, yt)}
def pred(m, cs): return M['SHE'].predict(cs, struct_only=True) if m == 'Struct' else M[m].predict(cs)
OUT = json.load(open('paper_values.json'))
# ---------------------------------------------------------------- E9
A = load('attr'); A['gq'] = A.area / NAND['nangate45']; ca = [to_c(r) for r in A.to_dict('records')]
P = {m: pred(m, ca) for m in MOD}
rows = []
for b, d in A.groupby('base_id'):
    i0 = d.index[d.kind == 'base'][0]
    for i in d.index[d.kind != 'base']:
        meas = A.gq[i0] - A.gq[i]
        r = dict(base=int(b), block=A.kind[i], meas=float(meas))
        for m in MOD: r[m] = float(P[m][i0] - P[m][i])
        rows.append(r)
R = pd.DataFrame(rows); R.to_csv('results/attr_marginals.csv', index=False)
E9 = {'n_bases': int(A.base_id.nunique()), 'blocks': {}}
for blk, x in R.groupby('block'):
    e = {'meas_med_ge': float(x.meas.median())}
    for m in MOD:
        rel = (x[m] - x.meas).abs() / x.meas.abs()
        e[m] = dict(within20=100 * float((rel <= 0.20).mean()), medrel=100 * float(rel.median()), wrong_sign=100 * float((np.sign(x[m]) != np.sign(x.meas)).mean()))
    E9['blocks'][blk] = e
for m in MOD:
    rel = (R[m] - R.meas).abs() / R.meas.abs()
    E9[m] = dict(within20=100 * float((rel <= 0.20).mean()), medrel=100 * float(rel.median()), wrong_sign=100 * float((np.sign(R[m]) != np.sign(R.meas)).mean()))
OUT['E9'] = E9
# ---------------------------------------------------------------- E10
F = load('falsify'); F['gq'] = F.area / NAND['nangate45']; cf = [to_c(r) for r in F.to_dict('records')]
Xt = analysis_lib.gfeats(ct); mu, sd = Xt.mean(), Xt.std().replace(0, 1); Zt = ((Xt - mu) / sd).values
grp = np.where(tr.kind == 'sweep', tr.base_id, 10000 + np.arange(len(tr)))
nn = NearestNeighbors(n_neighbors=40).fit(Zt); dd, ii = nn.kneighbors(Zt)
own = [np.mean([dd[k][j] for j in range(1, 40) if grp[ii[k][j]] != grp[k]][:5]) for k in range(len(tr))]
thr = float(np.percentile(own, 95))
Zf = ((analysis_lib.gfeats(cf) - mu) / sd).values; dist = NearestNeighbors(n_neighbors=5).fit(Zt).kneighbors(Zf)[0].mean(1); flag = dist > thr
E10 = {'n': int(len(F)), 'n_pool': 20000, 'thr': thr, 'flagged': 100 * float(flag.mean()), 'by_kind': {}}
for m in MOD:
    p = pred(m, cf); ape = np.abs(p - F.gq.values) / F.gq.values
    E10[m] = dict(acc=100 * float((ape <= .1).mean()), mape=100 * float(ape.mean()), worst=100 * float(ape.max()))
    for k in ('corr', 'dist'):
        kk = (F.kind == k).values; E10['by_kind'].setdefault(k, {})[m] = 100 * float((ape[kk] <= .1).mean())
    if m == 'SHE':
        E10['SHE_flagged_acc'] = 100 * float((ape[flag] <= .1).mean()) if flag.any() else None
        E10['SHE_unflagged_acc'] = 100 * float((ape[~flag] <= .1).mean()) if (~flag).any() else None
        F['she_ape'] = ape
F['flag'] = flag; F.to_csv('results/falsify_predictions.csv', index=False)
E10['n_ram_range'] = [int((F.n_sram + F.n_rf).min()), int((F.n_sram + F.n_rf).max())]
OUT['E10'] = E10; json.dump(OUT, open('paper_values.json', 'w'), indent=1)
print(json.dumps({'E9': {m: E9[m] for m in MOD}, 'blocks': {b: {m: round(v[m]['within20'], 1) for m in MOD} | {'meas': round(v['meas_med_ge'], 1)} for b, v in E9['blocks'].items()}}, indent=1))
print(json.dumps({k: v for k, v in E10.items() if k != 'by_kind'}, indent=1)); print(E10['by_kind'])
print(F.sort_values('she_ape', ascending=False).head(5)[['kind', 'n_sram', 'n_rf', 'n_rom', 'G', 'wp', 'rp', 'algo', 'sr', 'sc', 'fz', 'gq', 'she_ape', 'flag']].to_string())
