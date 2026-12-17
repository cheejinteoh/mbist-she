"""E8: estimator-in-the-loop MBIST planning on the planning benchmark (gen_plan.py).
For every memory organization, a DFT engineer picks the number of controllers G and the algorithm.
P1: minimum MBIST area subject to a test-cycle budget T and a fault-coverage floor.
P2: minimum test cycles subject to an area budget A (the floorplan keep-out) and a coverage floor.
Each estimator ranks the candidates from its predictions alone; the chosen design is then checked against the
synthesized area and the closed-form cycles. Certified variants replace the predicted area and cycles by
one-sided 95% split-conformal upper bounds calibrated on grouped out-of-fold residuals of the core set.
Writes OUT['E8'] to paper_values.json and results/plan_decisions.csv."""
import json, os
import numpy as np, pandas as pd
from sklearn.model_selection import GroupKFold
import analysis_lib
from analysis_lib import SHE, Generic, to_c, NAND
ALPHA = 0.05; GEN = ['GBR', 'XGBoost', 'Stack']
def load(name):
    d = pd.read_csv(f'data/{name}_nangate45.csv'); d['fz'] = d.get('fz', 0); return d, [to_c(r) for r in d.to_dict('records')]
core, cc = load('core'); ya = core.area.values / NAND['nangate45']; yt = core.cycles.values.astype(float)
grp = np.where(core.kind == 'sweep', core.base_id, 1000 + core.id)
def make(name, task):
    if name == 'SHE': return SHE(task)
    if name == 'Struct': return SHE(task, resid=False)
    return Generic(name)
def qhat(r):   # one-sided split-conformal upper quantile of log(y / prediction)
    n = len(r); k = int(np.ceil((n + 1) * (1 - ALPHA))); return float(np.sort(r)[min(k, n) - 1])
def qlow(r):   # one-sided split-conformal lower quantile
    n = len(r); k = int(np.floor((n + 1) * ALPHA)); return float(np.sort(r)[max(k, 1) - 1])
M, Q, QL = {}, {}, {}
for name in ['SHE', 'Struct'] + GEN:
    for task, y in (('area', ya), ('time', yt)):
        oof = np.zeros(len(y))
        for tr, te in GroupKFold(5).split(cc, y, grp):
            m = make(name, task).fit([cc[i] for i in tr], y[tr]); oof[te] = m.predict([cc[i] for i in te])
        Q[name, task] = qhat(np.log(y / oof)); QL[name, task] = qlow(np.log(y / oof)); M[name, task] = make(name, task).fit(cc, y)
    print(name, 'q95 area %.4f time %.4f' % (Q[name, 'area'], Q[name, 'time']), flush=True)
P, pc = load('plan'); P['A'] = P.area / NAND['nangate45']; P['C'] = P.cycles.astype(float)
cov = json.load(open('fault_coverage.json')); import mbist_generator as g
P['fc'] = P.algo.map({a: cov[g.ALGOS[a][0]]['c8']['mean_all'] for a in g.ALGOS})
for name in ['SHE', 'Struct'] + GEN:
    P['pA_' + name] = M[name, 'area'].predict(pc); P['pC_' + name] = M[name, 'time'].predict(pc)
    P['uA_' + name] = P['pA_' + name] * np.exp(Q[name, 'area']); P['uC_' + name] = P['pC_' + name] * np.exp(max(Q[name, 'time'], 0.0))
    P['lA_' + name] = P['pA_' + name] * np.exp(QL[name, 'area']); P['lC_' + name] = P['pC_' + name] * np.exp(min(QL[name, 'time'], 0.0))
def cos(d, name, prob, B, cmin):
    """Certify-or-synthesize: discard candidates certified infeasible or certified worse than a certified-feasible
    candidate; synthesize the rest (true area and cycles revealed) and return the best verified design."""
    cov_ok = d.fc >= cmin
    if prob == 'P1': cl, cu, ol, ou = d['lC_' + name], d['uC_' + name], d['lA_' + name], d['uA_' + name]
    else: cl, cu, ol, ou = d['lA_' + name], d['uA_' + name], d['lC_' + name], d['uC_' + name]
    sure = cov_ok & (cu <= B); maybe = cov_ok & (cl <= B)
    bound = ou[sure].min() if sure.any() else np.inf
    reveal = d[maybe & (ol <= bound)]
    ok = reveal.C <= B if prob == 'P1' else reveal.A <= B
    if not ok.any(): return None, len(reveal)
    obj = reveal.A if prob == 'P1' else reveal.C
    return obj[ok].idxmin(), len(reveal)
rows = []; rng = np.random.default_rng(8)
for org, d in P.groupby('base_id'):
    inr = int(org) < 12
    for cmin in (0, 65, 80, 90):
        for prob in ('P1', 'P2'):
            ref = d.C if prob == 'P1' else d.A
            for j in range(5):   # budgets drawn log-uniformly between the cheapest and the most expensive candidate
                B = float(np.exp(rng.uniform(np.log(ref.min()), np.log(ref.max()))))
                ok = (d.fc >= cmin) & ((d.C <= B) if prob == 'P1' else (d.A <= B))
                if not ok.any(): continue
                obj = d.A if prob == 'P1' else d.C
                best = float(obj[ok].min())
                for name in ['SHE', 'Struct'] + GEN:
                    for cert in (False, True):
                        pa = d[('uA_' if cert else 'pA_') + name]; pt = d[('uC_' if cert else 'pC_') + name]
                        pok = (d.fc >= cmin) & ((pt <= B) if prob == 'P1' else (pa <= B))
                        r = dict(org=int(org), in_range=inr, prob=prob, cmin=cmin, budget=B, model=name + ('-UB' if cert else ''), n_cand=len(d))
                        if not pok.any(): r.update(abstain=1, viol=0, opt=0, regret=np.nan, runs=len(d)); rows.append(r); continue
                        pobj = d['pA_' + name] if prob == 'P1' else d['pC_' + name]   # rank by the point estimate
                        i = pobj[pok].idxmin(); feas = bool(ok[i])
                        r.update(abstain=0, viol=int(not feas), opt=int(feas and obj[i] <= best * 1.01), regret=float(obj[i] / best - 1) if feas else np.nan, runs=1)
                        rows.append(r)
                    i, nrev = cos(d, name, prob, B, cmin)
                    r = dict(org=int(org), in_range=inr, prob=prob, cmin=cmin, budget=B, model=name + '-CoS', n_cand=len(d))
                    if i is None: r.update(abstain=1, viol=0, opt=0, regret=np.nan, runs=nrev + len(d))
                    else: r.update(abstain=0, viol=0, opt=int(obj[i] <= best * 1.01), regret=float(obj[i] / best - 1), runs=nrev)
                    rows.append(r)
R = pd.DataFrame(rows); os.makedirs('results', exist_ok=True); R.to_csv('results/plan_decisions.csv', index=False)
def summ(x):
    n = len(x); return dict(n=n, opt=100 * x.opt.mean(), viol=100 * x.viol.mean(), abstain=100 * x.abstain.mean(), regret_mean=100 * np.nanmean(x.regret),
                         regret_p95=100 * np.nanpercentile(x.regret.dropna(), 95) if x.regret.notna().any() else None, runs=float(x.runs.mean()))
E8 = {'n_orgs': int(P.base_id.nunique()), 'n_designs': int(len(P)), 'cands_per_org': float(P.groupby('base_id').size().mean()),
      'q95': {f'{k[0]}_{k[1]}': v for k, v in Q.items()}, 'res': {}}
for (m, prob), x in R.groupby(['model', 'prob']):
    E8['res'][f'{m}|{prob}'] = summ(x); E8['res'][f'{m}|{prob}|in'] = summ(x[x.in_range]); E8['res'][f'{m}|{prob}|out'] = summ(x[~x.in_range])
for m, x in R.groupby('model'): E8['res'][f'{m}|all'] = summ(x); E8['res'][f'{m}|all|in'] = summ(x[x.in_range]); E8['res'][f'{m}|all|out'] = summ(x[~x.in_range])
E8['acc_area'] = {m: analysis_lib.acc(P.A.values, P['pA_' + m].values)[0] for m in ['SHE', 'Struct'] + GEN}
E8['acc_time'] = {m: analysis_lib.acc(P.C.values, P['pC_' + m].values)[0] for m in ['SHE', 'Struct'] + GEN}
E8['ub_cover_area'] = {m: 100 * float((P.A <= P['uA_' + m]).mean()) for m in ['SHE', 'Struct'] + GEN}
E8['synth_runs_exhaustive'] = int(len(P)); E8['n_scenarios'] = int(len(R[R.model == 'SHE'])); E8['cands_per_org_dec'] = float(R[R.model == 'SHE'].n_cand.mean())
OUT = json.load(open('paper_values.json')); OUT['E8'] = E8; json.dump(OUT, open('paper_values.json', 'w'), indent=1)
pd.set_option('display.width', 200)
print(pd.DataFrame({k: v for k, v in E8['res'].items() if k.endswith('|all') or k.count('|') == 1}).T.round(1).to_string())
print('acc_area', {k: round(v, 1) for k, v in E8['acc_area'].items()}); print('acc_time', {k: round(v, 1) for k, v in E8['acc_time'].items()}); print('ub_cover', E8['ub_cover_area'])
# ---------------------------------------------------------------- organization-level bootstrap (decisions share organizations)
rng2 = np.random.default_rng(11); orgs = R.org.unique(); ci = {}
for m in ['SHE', 'SHE-CoS', 'GBR', 'GBR-CoS', 'XGBoost-CoS', 'Stack-CoS', 'XGBoost', 'Stack']:
    x = R[R.model == m]; by = {o: x[x.org == o] for o in orgs}; opt, runs, viol = [], [], []
    for _ in range(2000):
        s = pd.concat([by[o] for o in rng2.choice(orgs, len(orgs), replace=True)])
        opt.append(100 * s.opt.mean()); runs.append(s.runs.mean()); viol.append(100 * s.viol.mean())
    ci[m] = dict(opt=[float(np.percentile(opt, 2.5)), float(np.percentile(opt, 97.5))], runs=[float(np.percentile(runs, 2.5)), float(np.percentile(runs, 97.5))],
                 viol=[float(np.percentile(viol, 2.5)), float(np.percentile(viol, 97.5))])
OUT = json.load(open('paper_values.json')); OUT['E8']['ci'] = ci; json.dump(OUT, open('paper_values.json', 'w'), indent=1)
print({m: {k: [round(a, 1) for a in v] for k, v in c.items()} for m, c in ci.items()})
