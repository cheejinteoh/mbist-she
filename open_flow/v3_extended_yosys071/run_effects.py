"""E12: effect of every hardware option on all metrics (45 nm, Yosys 0.71): median change in MBIST area, test
cycles, fault coverage, leakage power, and critical-path delay over pairs of sweep designs that differ in exactly
one parameter (the fuse chain from the 40 paired fuse designs). Writes OUT['E12']."""
import json
import numpy as np, pandas as pd
import mbist_generator as g
cov = json.load(open('fault_coverage.json')); COV = {a: cov[g.ALGOS[a][0]]['c8']['mean_all'] for a in g.ALGOS}
def load(s):
    d = pd.read_csv(f'data/{s}_nangate45.csv'); d['fz'] = d.get('fz', 0)
    p = pd.read_csv(f'data/ppa_{s}_nangate45.csv').drop_duplicates('id')[['id', 'leakage', 'delay']]
    d = d.merge(p, on='id', how='left'); d['fc'] = d.algo.map(COV); return d
core = load('core'); sw = core[core.kind == 'sweep']
keys = [k for k in g.KEYS]
rows = []
for b, gr in sw.groupby('base_id'):
    gr = gr.reset_index(drop=True); V = gr[keys].values
    for i in range(len(gr)):
        for j in range(len(gr)):
            if i == j: continue
            diff = np.where(V[i] != V[j])[0]
            if len(diff) != 1: continue
            k = keys[diff[0]]; a, c = gr.iloc[i], gr.iloc[j]
            rows.append(dict(knob=k, frm=int(a[k]), to=int(c[k]), dA=100 * (c.area / a.area - 1), dT=100 * (c.cycles / a.cycles - 1), dCov=c.fc - a.fc,
                             dL=100 * (c.leakage / a.leakage - 1), dD=100 * (c.delay / a.delay - 1)))
E = pd.DataFrame(rows)
SEL = [('rp', 1, 2, 'Read ports 1$\\to$2'), ('wp', 1, 2, 'Write ports 1$\\to$2'), ('sr', 0, 1, 'Spare rows 0$\\to$1'), ('sr', 0, 4, 'Spare rows 0$\\to$4'),
       ('sc', 0, 1, 'Spare columns 0$\\to$1'), ('sc', 0, 2, 'Spare columns 0$\\to$2'), ('n_rom', 0, 1, 'ROMs 0$\\to$1'), ('algo', 1, 0, 'March C$-$$\\to$MATS+'),
       ('algo', 1, 2, 'March C$-$$\\to$March C+'), ('algo', 1, 3, 'March C$-$$\\to$March B'), ('D', 64, 512, 'Depth 64$\\to$512'), ('W', 8, 32, 'Width 8$\\to$32'),
       ('G', 1, 3, 'Controllers 1$\\to$3')]
out = []
for k, f, t, name in SEL:
    s = E[(E.knob == k) & (E.frm == f) & (E.to == t)]
    if len(s) < 3: print('few', k, f, t, len(s)); continue
    out.append(dict(name=name, n=int(len(s)), dA=float(s.dA.median()), dA_lo=float(s.dA.quantile(.1)), dA_hi=float(s.dA.quantile(.9)), dT=float(s.dT.median()),
                    dCov=float(s.dCov.median()), dL=float(s.dL.median()), dD=float(s.dD.median())))
# fuse chain: paired designs (ids 2k, 2k+1)
fz = load('fuse').sort_values('id'); a = fz[fz.fz == 0].reset_index(drop=True); b = fz[fz.fz == 1].reset_index(drop=True)
assert (b.id.values == a.id.values + 1).all()
r = lambda x, y: 100 * (y / x - 1)
out.insert(6, dict(name='Fuse chain + BISR off$\\to$on', n=int(len(a)), dA=float(np.median(r(a.area, b.area))), dA_lo=float(np.percentile(r(a.area, b.area), 10)),
                   dA_hi=float(np.percentile(r(a.area, b.area), 90)), dT=0.0, dCov=0.0, dL=float(np.median(r(a.leakage, b.leakage))), dD=float(np.median(r(a.delay, b.delay)))))
# new algorithms and more controllers: planning benchmark (same organization, one parameter changed)
pl = load('plan')
def pairs(k, f, t, fix):
    a = pl[pl[k] == f].set_index(['base_id'] + fix); b = pl[pl[k] == t].set_index(['base_id'] + fix); j = a.join(b, lsuffix='_a', rsuffix='_b', how='inner')
    return pd.DataFrame(dict(dA=100 * (j.area_b / j.area_a - 1), dT=100 * (j.cycles_b / j.cycles_a - 1), dCov=j.fc_b - j.fc_a, dL=100 * (j.leakage_b / j.leakage_a - 1), dD=100 * (j.delay_b / j.delay_a - 1)))
for (k, f, t, fix, name) in [('algo', 1, 4, ['G'], 'March C$-$$\\to$March SS'), ('algo', 1, 5, ['G'], 'March C$-$$\\to$March RAW'), ('algo', 1, 6, ['G'], 'March C$-$$\\to$Hammer-8'),
                             ('G', 1, 8, ['algo'], 'Controllers 1$\\to$8')]:
    s_ = pairs(k, f, t, fix)
    out.append(dict(name=name, n=int(len(s_)), dA=float(s_.dA.median()), dA_lo=float(s_.dA.quantile(.1)), dA_hi=float(s_.dA.quantile(.9)), dT=float(s_.dT.median()),
                    dCov=float(s_.dCov.median()), dL=float(s_.dL.median()), dD=float(s_.dD.median()), src='plan'))
OUT = json.load(open('paper_values.json')); OUT['E12'] = out; json.dump(OUT, open('paper_values.json', 'w'), indent=1)
print(pd.DataFrame(out).round(1).to_string())
