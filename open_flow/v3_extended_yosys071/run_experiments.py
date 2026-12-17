"""Open-flow v3 experiments (Section 6 of the article). Writes paper_values.json.
E1 stress sets beyond the training range; E2 fuse chain + BISR; E3 five technologies; E4 CVA6 cache organizations on IHP macros."""
import json, sys, os, random
import numpy as np, pandas as pd
import analysis_lib
from analysis_lib import SHE, Generic, to_c, acc, NAND
OUT = {}; MODELS = ['GBR', 'XGBoost', 'Stack']
def load(name, node='nangate45'):
    d = pd.read_csv(f'data/{name}_{node}.csv')
    if 'fz' not in d: d['fz'] = 0
    return d, [to_c(r) for r in d.to_dict('records')]
def fit_all(cs, ya, yt):
    m = {'SHE': SHE('area').fit(cs, ya), 'SHEt': SHE('time').fit(cs, yt)}
    for n in MODELS: m[n] = Generic(n).fit(cs, ya); m[n + 't'] = Generic(n).fit(cs, yt)
    return m
def evaluate(m, cs, ya, yt):
    r = {'n': len(cs)}
    r['SHE'] = acc(ya, m['SHE'].predict(cs)); r['Struct'] = acc(ya, m['SHE'].predict(cs, struct_only=True))
    for n in MODELS: r[n] = acc(ya, m[n].predict(cs))
    r['t_SHE'] = acc(yt, m['SHEt'].predict(cs))
    for n in MODELS: r['t_' + n] = acc(yt, m[n + 't'].predict(cs))
    return r
if __name__ == "__main__":
    which = sys.argv[1:] or ['E1', 'E2', 'E3', 'E4', 'E5', 'E6']
    if os.path.exists('paper_values.json'): OUT = json.load(open('paper_values.json'))
    core, cc = load('core'); ya = core.area.values / NAND['nangate45']; yt = core.cycles.values.astype(float)
    if 'E1' in which:
        m = fit_all(cc, ya, yt); OUT['E1'] = {}
        for s in ['scale', 'ports3', 'algo', 'combo']:
            d, cs = load(s); r = evaluate(m, cs, d.area.values / NAND['nangate45'], d.cycles.values.astype(float))
            r['n_ram_range'] = [int((d.n_sram + d.n_rf).min()), int((d.n_sram + d.n_rf).max())]; OUT['E1'][s] = r; print(s, r, flush=True)
        for a in (4, 5, 6):
            d, cs = load('algo'); k = (d.algo == a).values; cs = [c for c, kk in zip(cs, k) if kk]
            OUT['E1']['algo%d' % a] = evaluate(m, cs, d.area.values[k] / NAND['nangate45'], d.cycles.values[k].astype(float))
        OUT['E1']['train_n_ram_max'] = int((core.n_sram + core.n_rf).max())
    if 'E2' in which:
        d, cs = load('fuse')
        # rows are written in completion order: pair each design with its fuse-less twin by id (ids 2k and 2k+1)
        order = np.argsort(d.id.values, kind='stable'); d = d.iloc[order].reset_index(drop=True); cs = [cs[i] for i in order]
        y = d.area.values / NAND['nangate45']; f1 = (d.fz == 1).values; f0 = ~f1
        assert (d.id.values[f1] == d.id.values[f0] + 1).all()
        ratio = y[f1] / y[f0]; OUT['E2'] = dict(n_pairs=int(f1.sum()), ratio_med=float(np.median(ratio)), ratio_p10=float(np.percentile(ratio, 10)), ratio_p90=float(np.percentile(ratio, 90)))
        base_c = cc + [c for c, k in zip(cs, f0) if k]; base_y = np.concatenate([ya, y[f0]])
        i1 = np.where(f1)[0]; rnd = random.Random(5); curve = {}
        for k in (0, 2, 4, 8, 16):
            res = {'SHE': [], 'GBR': []}
            for rep in range(10 if k else 1):
                tr = rnd.sample(list(i1), k) if k else []; te = [i for i in i1 if i not in tr]
                Ct = base_c + [cs[i] for i in tr]; Yt = np.concatenate([base_y, y[tr]])
                res['SHE'].append(acc(y[te], SHE('area').fit(Ct, Yt).predict([cs[i] for i in te]))[0])
                res['GBR'].append(acc(y[te], Generic('GBR').fit(Ct, Yt).predict([cs[i] for i in te]))[0])
            curve[k] = {n: float(np.mean(v)) for n, v in res.items()}; print('fuse k', k, curve[k], flush=True)
        OUT['E2']['curve'] = curve
    if 'E3' in which:
        nodes = [n for n in analysis_lib.NODES if os.path.exists(f'data/core_{n}.csv') and len(pd.read_csv(f'data/core_{n}.csv')) >= 362]; print('E3 nodes', nodes)
        D = {n: pd.read_csv(f'data/core_{n}.csv').drop_duplicates('id').sort_values('id').reset_index(drop=True) for n in nodes}
        ids = set.intersection(*[set(D[n].id) for n in nodes]); D = {n: D[n][D[n].id.isin(ids)].reset_index(drop=True) for n in nodes}
        cs = [to_c(r) for r in D['nangate45'].to_dict('records')]; sw = (D['nangate45'].kind == 'sweep').values; rd = ~sw
        GE = {n: D[n].area.values / NAND[n] for n in nodes}; UM = {n: D[n].area.values for n in nodes}
        OUT['E3'] = dict(n=len(ids), nand={n: NAND[n] for n in nodes}, ge_ratio={}, area_ratio={}, transfer={})
        for n in nodes:
            r = GE[n] / GE['nangate45']; OUT['E3']['ge_ratio'][n] = [float(np.mean(r)), float(np.std(r) / np.mean(r) * 100)]
            ra = UM[n] / UM['nangate45']; OUT['E3']['area_ratio'][n] = [float(np.mean(ra)), float(np.std(ra) / np.mean(ra) * 100)]
            OUT['E3']['ge_ratio'][n].append(float(np.corrcoef(np.log(GE[n]), np.log(GE['nangate45']))[0, 1]))
        csw = [c for c, k in zip(cs, sw) if k]; crd = [c for c, k in zip(cs, rd) if k]; rnd = random.Random(9)
        for tgt in nodes:
            src = [n for n in nodes if n != tgt]; y_t = UM[tgt][rd]
            Cp = csw * len(src); Yp = np.concatenate([GE[n][sw] for n in src])
            she = SHE('area').fit(Cp, Yp); gb = Generic('GBR').fit(Cp, Yp)
            p_she = she.predict(crd) * NAND[tgt]; p_gbr = gb.predict(crd) * NAND[tgt]
            naive = SHE('area').fit(csw, UM['nangate45'][sw] if tgt != 'nangate45' else UM['sky130hd'][sw]).predict(crd)
            shots = []
            for rep in range(20):
                k = rnd.sample(range(len(csw)), 4); s = np.median(UM[tgt][sw][k] / (she.predict([csw[i] for i in k]) * NAND[tgt])); shots.append(acc(y_t, p_she * s)[0])
            OUT['E3']['transfer'][tgt] = dict(SHE_zero=acc(y_t, p_she), GBR_zero=acc(y_t, p_gbr), naive_um2=acc(y_t, naive), SHE_4shot=float(np.mean(shots)))
            print('tech', tgt, OUT['E3']['transfer'][tgt], flush=True)
    if 'E4' in which and os.path.exists('data/real_ihp130.csv'):
        OUT['E4'] = {}
        for node in ['ihp130', 'nangate45']:
            if not os.path.exists(f'data/real_{node}.csv'): continue
            R = pd.read_csv(f'data/real_{node}.csv'); RC = [json.loads(x) for x in R.design]
            dcore, ccore = load('core', node); m = fit_all(ccore, dcore.area.values / NAND[node], dcore.cycles.values.astype(float))
            r = evaluate(m, RC, R.area.values / NAND[node], R.cycles.values.astype(float)); r['n_macros'] = [int(R.n_macros.min()), int(R.n_macros.max())]
            if node == 'ihp130': r['overhead_pct'] = [float(x) for x in np.percentile(100 * R.area.values / R.macro_area.values, [0, 50, 100])]
            r['per_org'] = {o: acc(R.area.values[R.org == o] / NAND[node], m['SHE'].predict([c for c, oo in zip(RC, R.org) if oo == o]))[0] for o in R.org.unique()}
            OUT['E4'][node] = r; print('real', node, r, flush=True)
    if 'E5' in which:   # fitted structural coefficients (GE per unit), base + fuse designs, 45 nm
        d, cs = load('fuse'); C = cc + cs; Y = np.concatenate([ya, d.area.values / NAND['nangate45']])
        m = SHE('area', resid=False).fit(C, Y); OUT['E5'] = dict(zip(analysis_lib.NAMES, map(float, m.coef_)))
        print('coef', {k: round(v, 2) for k, v in OUT['E5'].items()}, flush=True)
    if 'E6' in which:   # learning curves (random and D-optimal training designs), 45 nm base dataset
        sw = (core.kind == 'sweep').values; Csw = [c for c, k in zip(cc, sw) if k]; Crd = [c for c, k in zip(cc, sw) if not k]
        ya_sw, ya_rd, yt_sw, yt_rd = ya[sw], ya[~sw], yt[sw], yt[~sw]; n = len(Csw)
        Dm = pd.DataFrame([analysis_lib.drv(c) for c in Csw])[analysis_lib.NAMES].values; Dm = Dm / np.maximum(Dm.max(axis=0), 1e-9)
        def dopt(k):
            A_ = np.eye(Dm.shape[1]) * 1e-3; sel = []
            for _ in range(k):
                Ai = np.linalg.inv(A_); gain = np.einsum('ij,jk,ik->i', Dm, Ai, Dm); gain[sel] = -1; i = int(np.argmax(gain)); sel.append(i); A_ = A_ + np.outer(Dm[i], Dm[i])
            return sel
        LC = {'area': {}, 'time': {}}
        def run(task, name, idx):
            Ytr = (ya_sw if task == 'area' else yt_sw)[idx]; Yte = ya_rd if task == 'area' else yt_rd; C = [Csw[i] for i in idx]
            m = SHE(task).fit(C, Ytr) if name == 'SHE' else Generic(name).fit(C, Ytr)
            return acc(Yte, m.predict(Crd))[0]
        for task in ('area', 'time'):
            for k in (8, 12, 16, 24, 40, 80, 160, n):
                reps = 1 if k == n else (20 if k <= 40 else 5)
                LC[task].setdefault('SHE', {})[k] = float(np.mean([run(task, 'SHE', np.random.default_rng(r).permutation(n)[:k]) for r in range(reps)]))
                if task == 'area' and k <= 40: LC[task].setdefault('SHE_dopt', {})[k] = run(task, 'SHE', dopt(k))
                if k >= 20 or k == n:
                    for g_ in ('GBR', 'XGBoost', 'Stack'):
                        LC[task].setdefault(g_, {})[k] = float(np.mean([run(task, g_, np.random.default_rng(r).permutation(n)[:k]) for r in range(1 if k == n else 5)]))
                print('LC', task, k, {m: round(v.get(k, -1), 1) for m, v in LC[task].items()}, flush=True)
        OUT['E6'] = LC
    json.dump(OUT, open('paper_values.json', 'w'), indent=1)
