"""E13: corner-aware estimation (MCMM-style: one netlist, slow/typical/fast corners).
SHE (mbist-she package) is trained at the typical corner on the 272 sweep designs; slow- and fast-corner delay
and leakage of the 90 independent designs are predicted (i) zero-shot, scaling by a ratio read from the corner
libraries alone (fan-out-of-four inverter delay; NAND2 leakage), and (ii) 4-shot, with one factor per corner from
four designs. Also: at-speed test time at the slow corner, T = cycles x delay_slow. Writes OUT['E13']."""
import json, os, sys
import numpy as np, pandas as pd
_H = os.path.dirname(os.path.abspath(__file__))
for _p in (os.path.join(_H, '..', 'framework', 'mbist-she', 'src'), os.path.join(_H, '..', '..', 'framework', 'mbist-she', 'src')):
    if os.path.isdir(_p): sys.path.insert(0, _p); break
from mbist_she import SHE, Design
import ppa_labels
from gen_mcmm import CORNERS
from synthesize import L as LIBDIR
def fo4(lib):
    L = ppa_labels.liberty(os.path.join(LIBDIR, lib)); inv = sorted([n for n in L if not n.startswith('__') and n.lower().endswith(('inv_1', 'inv_x1'))], key=len)[0]
    pin_in = [p for p, v in L[inv]['pins'].items() if v['dir'] == 'input'][0]; pin_out = [p for p, v in L[inv]['pins'].items() if v['dir'] == 'output'][0]
    a = [x for x in L[inv]['pins'][pin_out]['arcs'] if x['rise']][0]; c = 4 * L[inv]['pins'][pin_in]['cap']
    return max(ppa_labels._interp(a['rise'], 0.02, c), ppa_labels._interp(a['fall'], 0.02, c))
def nand_leak(lib):
    L = ppa_labels.liberty(os.path.join(LIBDIR, lib)); n = sorted([k for k in L if not k.startswith('__') and k.lower().endswith(('nand2_1', 'nand2_x1'))], key=len)[0]
    return L[n]['leak']
def cellmix(node, designs, n=10, seed=1):
    """Cell-usage histogram of n training netlists synthesized at the typical corner (no corner labels needed)."""
    import subprocess, tempfile, mbist_generator as g
    from synthesize import YOSYS
    lib = os.path.join(LIBDIR, CORNERS[node]['typ']); rng = np.random.default_rng(seed); hist = {}
    for i in rng.choice(len(designs), n, replace=False):
        with tempfile.TemporaryDirectory() as dd:
            open(f'{dd}/d.v', 'w').write(g.gen_verilog(designs[i]))
            subprocess.run([YOSYS, '-q', '-p', f"read_verilog -sv {dd}/d.v; hierarchy -top mbist_top; synth -top mbist_top -flatten; dfflibmap -liberty {lib}; abc -liberty {lib}; opt_clean -purge; write_json {dd}/n.json"], capture_output=True, cwd=dd)
            net = json.load(open(f'{dd}/n.json')); mod = net['modules']['mbist_top']
            for c in mod['cells'].values(): hist[c['type']] = hist.get(c['type'], 0) + 1
    return hist
def mix_ratio(node, corner, hist):
    """Usage-weighted corner ratios: leakage exactly additive over cells; delay as the usage-weighted geometric mean of arc ratios."""
    T = ppa_labels.liberty(os.path.join(LIBDIR, CORNERS[node]['typ'])); C = ppa_labels.liberty(os.path.join(LIBDIR, CORNERS[node][corner]))
    lt = sum(w * T[c]['leak'] for c, w in hist.items() if c in T and c in C); lc = sum(w * C[c]['leak'] for c, w in hist.items() if c in T and c in C)
    num = den = 0.0
    for c, w in hist.items():
        if c not in T or c not in C: continue
        ins = [v['cap'] for v in T[c]['pins'].values() if v['dir'] == 'input']
        for p_, v in T[c]['pins'].items():
            if v['dir'] != 'output': continue
            for a, b in zip(v['arcs'], C[c]['pins'][p_]['arcs']):
                if a['rise'] and b['rise'] and ins:
                    cl = 4 * np.mean(ins); da = max(ppa_labels._interp(a['rise'], 0.05, cl), ppa_labels._interp(a['fall'], 0.05, cl)); db = max(ppa_labels._interp(b['rise'], 0.05, cl), ppa_labels._interp(b['fall'], 0.05, cl))
                    if da > 0 and db > 0: num += w * np.log(db / da); den += w
    return dict(delay=float(np.exp(num / den)), leak=float(lc / lt))
acc = lambda y, p: 100 * float(np.mean(np.abs(p / y - 1) <= 0.10))
OUT = json.load(open('paper_values.json')); E = {}
for node in ('ihp130', 'gf180'):
    f = f'data/mcmm_{node}.csv'
    if not os.path.exists(f): continue
    M = pd.read_csv(f); base = pd.read_csv('data/core_nangate45.csv'); base['fz'] = base.get('fz', 0)
    d = base.merge(M[M.set == 'core'].drop_duplicates('id'), on='id', how='inner', suffixes=('_45', ''))
    if len(d) < 300: print(node, 'incomplete', len(d)); continue
    sw = (d.kind == 'sweep').values; D = [Design.from_flat(r) for r in d.to_dict('records')]; grp = np.where(sw, d.base_id.astype(str), 'r' + d.id.astype(str))
    e = {'n': int(len(d)), 'corners': {}}
    hist = cellmix(node, [dict({k: int(r[k]) for k in ['n_sram', 'n_rf', 'n_rom', 'n_excl', 'G', 'D', 'W', 'wp', 'rp', 'algo', 'sr', 'sc']}, fz=0) for r in d[sw].to_dict('records')])
    lib_ratio = {k: mix_ratio(node, k, hist) for k in ('slow', 'fast')}
    for k in ('slow', 'fast'):
        rd, rl = d[f'delay_{k}'] / d.delay_typ, d[f'leak_{k}'] / d.leak_typ
        e['corners'][k] = dict(delay_ratio=float(rd.mean()), delay_cv=100 * float(rd.std() / rd.mean()), leak_ratio=float(rl.mean()), leak_cv=100 * float(rl.std() / rl.mean()),
                               lib_delay_ratio=lib_ratio[k]['delay'], lib_leak_ratio=lib_ratio[k]['leak'])
    Dtr = [D[i] for i in np.where(sw)[0]]; Dte = [D[i] for i in np.where(~sw)[0]]
    m = SHE().fit(Dtr, {'delay': d.delay_typ.values[sw], 'leakage': d.leak_typ.values[sw]}, groups=grp[sw])
    est = m.predict(Dte); pd_ = np.array([x.delay for x in est]); pl_ = np.array([x.leakage for x in est])
    e['typ'] = dict(delay=acc(d.delay_typ.values[~sw], pd_), leak=acc(d.leak_typ.values[~sw], pl_))
    rng = np.random.default_rng(3)
    for k in ('slow', 'fast'):
        yd, yl = d[f'delay_{k}'].values[~sw], d[f'leak_{k}'].values[~sw]
        z = dict(delay=acc(yd, pd_ * lib_ratio[k]['delay']), leak=acc(yl, pl_ * lib_ratio[k]['leak']))
        trd, trl = d[f'delay_{k}'].values[sw] / d.delay_typ.values[sw], d[f'leak_{k}'].values[sw] / d.leak_typ.values[sw]
        sd, sl = [], []
        for _ in range(50):
            ii = rng.choice(sw.sum(), 4, replace=False); sd.append(acc(yd, pd_ * np.median(trd[ii]))); sl.append(acc(yl, pl_ * np.median(trl[ii])))
        e['corners'][k].update(zero_delay=z['delay'], zero_leak=z['leak'], shot4_delay=float(np.mean(sd)), shot4_leak=float(np.mean(sl)))
    # at-speed test time at the slow corner (MBIST clock limited by the slow-corner critical path)
    T = d.cycles.values * d.delay_slow.values * 1e-12; Tte = T[~sw]
    fac = float(np.median(d.delay_slow.values[sw] / d.delay_typ.values[sw]))
    That = np.array([x.cycles for x in m.predict(Dte)]) if False else d.cycles.values[~sw] * pd_ * fac * 1e-12
    e['test_time_slow'] = dict(acc=acc(Tte, That), med_us=float(np.median(Tte) * 1e6))
    # beyond the training range (stress sets, IHP only): train on all base designs at the typical corner
    extra = M[M.set != 'core']
    if len(extra):
        sets = []
        for sname in ('scale', 'ports3', 'algo', 'combo'):
            b = pd.read_csv(f'data/{sname}_nangate45.csv'); b['fz'] = b.get('fz', 0)
            sets.append(b.merge(extra[extra.set == sname].drop_duplicates('id'), on='id', how='inner', suffixes=('_45', '')))
        bb = pd.concat(sets, ignore_index=True); Db = [Design.from_flat(r) for r in bb.to_dict('records')]
        mall = SHE().fit(D, {'delay': d.delay_typ.values, 'leakage': d.leak_typ.values}, groups=grp)
        eb = mall.predict(Db); pdb = np.array([x.delay for x in eb]); plb = np.array([x.leakage for x in eb])
        e['beyond'] = dict(n=int(len(bb)), delay_typ=acc(bb.delay_typ.values, pdb), leak_typ=acc(bb.leak_typ.values, plb),
                           delay_slow_zero=acc(bb.delay_slow.values, pdb * lib_ratio['slow']['delay']), leak_slow_zero=acc(bb.leak_slow.values, plb * lib_ratio['slow']['leak']),
                           test_time_slow_zero=acc(bb.cycles.values * bb.delay_slow.values, bb.cycles.values * pdb * lib_ratio['slow']['delay']),
                           delay_ratio_cv=100 * float((bb.delay_slow / bb.delay_typ).std() / (bb.delay_slow / bb.delay_typ).mean()))
    E[node] = e
    print(node, json.dumps(e, indent=0)[:1500])
OUT['E13'] = E; json.dump(OUT, open('paper_values.json', 'w'), indent=1)
