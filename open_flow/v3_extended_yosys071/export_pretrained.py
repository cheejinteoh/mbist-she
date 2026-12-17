"""Export the open-flow NanGate45 data as the training set of the pretrained model shipped with mbist-she
(framework/mbist-she/src/mbist_she/data/open_nangate45.csv): configuration columns, area in gate equivalents,
test cycles, and leakage (nW) and delay (ps) where ppa_<set>_nangate45.csv exists. Groups keep near-duplicate
designs (sweeps around one base, counterfactual variants, planning candidates) in one cross-validation fold."""
import os
import numpy as np, pandas as pd
import mbist_generator as g
from synthesize import nand_area
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'framework', 'mbist-she', 'src', 'mbist_she', 'data', 'open_nangate45.csv')
SETS = ['core', 'fuse', 'algo', 'ports3', 'scale', 'combo', 'plan', 'attr', 'falsify']
rows = []
for s in SETS:
    d = pd.read_csv(f'data/{s}_nangate45.csv'); d['fz'] = d.get('fz', 0)
    f = f'data/ppa_{s}_nangate45.csv'
    if os.path.exists(f):
        p = pd.read_csv(f).drop_duplicates('id')[['id', 'leakage', 'delay']]; d = d.merge(p, on='id', how='left')
    else:
        d['leakage'] = np.nan; d['delay'] = np.nan
    grp = np.where(d.kind.isin(['sweep']) | (s in ('attr', 'plan', 'fuse')), s + ':' + d.base_id.astype(str), s + ':' + d.id.astype(str))
    if s == 'fuse': grp = s + ':' + (d.id // 2).astype(str)   # each fuse design is paired with its fuse-less twin
    out = d[g.KEYS].copy(); out['area_ge'] = (d.area / nand_area('nangate45')).round(4); out['cycles'] = d.cycles
    out['leakage_nw'] = d.leakage.round(2); out['delay_ps'] = d.delay.round(2); out['group'] = grp; out['set'] = s
    rows.append(out)
A = pd.concat(rows, ignore_index=True); A.to_csv(OUT, index=False)
print(len(A), 'rows;', int(A.leakage_nw.notna().sum()), 'with power/timing labels ->', os.path.relpath(OUT))
