"""Planning benchmark (open flow, NanGate45, Yosys 0.71): 24 memory organizations, each with every MBIST
architecture choice a DFT engineer makes before insertion -- number of controllers G in {1,2,4,8} and March or
hammer algorithm (7) -- synthesized and with cycles from the validated closed form. Used by run_planning.py.
Organizations 0-11 lie inside the training range of the core set (at most 14 memories); 12-23 have 16-48 memories."""
import csv, os, random
from multiprocessing import Pool
import mbist_generator as g
from gen_dataset import job, K
def orgs():
    r = random.Random(4242); L = []
    for i in range(24):
        n = r.randint(3, 14) if i < 12 else r.randint(16, 48); ns = r.randint(0, n)
        sr, sc = r.choice([(0, 0), (1, 0), (1, 1), (2, 1)])
        L.append(dict(org=i, n_sram=ns, n_rf=n - ns, n_rom=r.choice([0, 0, 1, 2]), n_excl=r.choice([0, 2, 8]), D=r.choice([64, 128, 256, 512]),
                      W=r.choice([8, 16, 32]), wp=r.choice([1, 2]), rp=r.choice([1, 2]), sr=sr, sc=sc, fz=0))
    return L
def designs():
    out = []; k = 0
    for o in orgs():
        n = o['n_sram'] + o['n_rf']
        for G in sorted({min(x, n) for x in (1, 2, 4, 8)}):
            for a in range(7):
                c = {kk: v for kk, v in o.items() if kk != 'org'}; c.update(G=G, algo=a, id=k, kind='plan', base_id=o['org']); out.append(c); k += 1
    return out
if __name__ == "__main__":
    os.makedirs('data', exist_ok=True); f = 'data/plan_nangate45.csv'; done = set()
    if os.path.exists(f): done = set(int(x['id']) for x in csv.DictReader(open(f)))
    jobs = [('plan', 'nangate45', c) for c in designs() if c['id'] not in done]; print('jobs', len(jobs), flush=True)
    fields = ['id', 'kind', 'base_id'] + g.KEYS + ['area', 'cycles', 'synth_s']
    with Pool(int(os.environ.get('NPROC', '5'))) as P:
        for i, (n, node, c, area, info) in enumerate(P.imap_unordered(job, jobs)):
            if area is None: print('FAIL', c['id'], info, flush=True); continue
            new = not os.path.exists(f)
            with open(f, 'a', newline='') as fh:
                w = csv.DictWriter(fh, fieldnames=fields)
                if new: w.writeheader()
                w.writerow(dict({k: c[k] for k in ['id', 'kind', 'base_id'] + g.KEYS}, area=round(area, 3), cycles=g.cycles_formula(c, K), synth_s=info))
            if i % 50 == 0: print(i, flush=True)
    print('done', flush=True)
