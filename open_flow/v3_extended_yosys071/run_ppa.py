"""E11: leakage power and critical-path delay of the MBIST logic (labels from ppa_labels.py, NanGate45).
SHE from the mbist-she package (structural drivers: additive hardware units for leakage, logic-depth terms for
delay; boosted residual; grouped conformal bounds) against generic learners on the same features.
Protocols as for area: (a) train on the 272 sweep designs, test on the 90 independent designs; (b) train on all
362 base designs, test on the stress sets beyond the training range. Writes OUT['E11']."""
import json, os, sys
import numpy as np, pandas as pd
_H = os.path.dirname(os.path.abspath(__file__))
for _p in (os.path.join(_H, '..', 'framework', 'mbist-she', 'src'), os.path.join(_H, '..', '..', 'framework', 'mbist-she', 'src')):   # working tree / release archive
    if os.path.isdir(_p): sys.path.insert(0, _p); break
from mbist_she import SHE as PSHE, Design
import analysis_lib
from analysis_lib import Generic, to_c
def load(s):
    d = pd.read_csv(f'data/{s}_nangate45.csv'); d['fz'] = d.get('fz', 0)
    p = pd.read_csv(f'data/ppa_{s}_nangate45.csv').drop_duplicates('id')
    return d.merge(p[['id', 'leakage', 'delay']], on='id', how='inner').sort_values('id').reset_index(drop=True)
def designs(d): return [Design.from_flat(r) for r in d.to_dict('records')]
def acc(y, p): a = np.abs(p / y - 1); return 100 * float((a <= .1).mean()), 100 * float(a.mean())
core = load('core'); sw = core.kind == 'sweep'
OUT = json.load(open('paper_values.json')); E = {'ratio_leak_area': {}, 'range': {}}
r = core.leakage / (core.area / 0.798); E['ratio_leak_area'] = dict(cv=100 * float(r.std() / r.mean()), mean_nw_per_ge=float(r.mean()))
E['range'] = dict(delay_ps=[float(core.delay.min()), float(core.delay.max())], leakage_uw=[float(core.leakage.min() / 1e3), float(core.leakage.max() / 1e3)])
grp = np.where(core.kind == 'sweep', core.base_id.astype(str), 'r' + core.id.astype(str))
def run(tr, te, tgt, groups):
    out = {}
    m = PSHE().fit(designs(tr), {tgt: tr[tgt].values}, groups=groups)
    est = m.predict(designs(te)); p = np.array([getattr(e, tgt) for e in est]); ub = np.array([getattr(e, tgt + '_ub') for e in est])
    out['n'] = int(len(te)); out['SHE'] = acc(te[tgt].values, p); out['SHE_ub_cover'] = 100 * float((te[tgt].values <= ub).mean())
    ms = PSHE(residual=False).fit(designs(tr), {tgt: tr[tgt].values}, groups=groups); out['Struct'] = acc(te[tgt].values, np.array([getattr(e, tgt) for e in ms.predict(designs(te))]))
    ct = [to_c(x) for x in tr.to_dict('records')]; ce = [to_c(x) for x in te.to_dict('records')]
    for gname in ('GBR', 'XGBoost', 'Stack'):
        out[gname] = acc(te[tgt].values, Generic(gname).fit(ct, tr[tgt].values).predict(ce))
    return out
for tgt in ('leakage', 'delay'):
    E[tgt] = {'independent': run(core[sw], core[~sw], tgt, grp[sw.values])}
    for s in ('scale', 'ports3', 'algo', 'combo'):
        try: E[tgt][s] = run(core, load(s), tgt, grp)
        except Exception as ex: print('skip', s, ex)
    st = [k for k in ('scale', 'ports3', 'algo', 'combo') if k in E[tgt]]; nn = sum(E[tgt][k]['n'] for k in st)
    E[tgt]['beyond'] = {m: sum(E[tgt][k][m][0] * E[tgt][k]['n'] for k in st) / nn for m in ('SHE', 'Struct', 'GBR', 'XGBoost', 'Stack')}
    E[tgt]['beyond']['SHE_ub_cover'] = sum(E[tgt][k]['SHE_ub_cover'] * E[tgt][k]['n'] for k in st) / nn; E[tgt]['beyond']['n'] = nn
    print(tgt, 'beyond', {k: round(v, 1) for k, v in E[tgt]['beyond'].items()})
    print(tgt, json.dumps({k: {m: (round(v[0], 1) if isinstance(v, (list, tuple)) else round(v, 1)) for m, v in d.items()} for k, d in E[tgt].items() if k != 'beyond'}))
OUT['E11'] = E; json.dump(OUT, open('paper_values.json', 'w'), indent=1)
print('leak/area', E['ratio_leak_area'], E['range'])
