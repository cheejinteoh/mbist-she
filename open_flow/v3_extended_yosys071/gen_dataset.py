"""Open-flow v3 datasets (Yosys 0.71, five technologies). Resumable; runs syntheses in parallel.
Sets: core (the 362 v2 designs, all five technologies), and nangate45 stress sets that leave the
v2 training range: scale (24-512 memories), ports3 (3 write or read ports), algo (March SS, March RAW,
Hammer-8), fuse (same configuration with and without fuse chain + BISR), combo (several at once)."""
import csv, os, sys, json, math, random, time
from multiprocessing import Pool
import pandas as pd
import mbist_generator as g
from synthesize import synth_area, NODES
K = json.load(open('cycle_constants.json'))
GRID = dict(n_sram=[0,1,2,4,8], n_rf=[0,1,2,4,8], n_rom=[0,1,2,4], n_excl=[0,2,8], G=[1,2,3], D=[64,128,256,512], W=[8,16,32], wp=[1,2], rp=[1,2], algo=[0,1,2,3], sr=[0,1,2,4], sc=[0,1,2])
def norm(c):
    c = dict(c); nram = c['n_sram'] + c['n_rf']
    c['G'] = 0 if nram == 0 else max(1, min(c['G'], nram)); c.setdefault('fz', 0)
    if not (c['sr'] or c['sc']): c['fz'] = 0
    return c
def ok(c): return c['n_sram'] + c['n_rf'] + c['n_rom'] >= 1
def rnd_grid(r, **over):
    while True:
        c = norm(dict({k: r.choice(v) for k, v in GRID.items()}, **over))
        if ok(c) and c['n_sram'] + c['n_rf'] + c['n_rom'] <= 14: return c
def build_sets():
    r = random.Random(3031); S = {}
    core = pd.read_csv('designs_nangate45.csv')
    S['core'] = [dict({k: int(x[k]) for k in g.KEYS if k != 'fz'}, fz=0, id=int(x['id']), kind=x['kind'], base_id=int(x['base_id'])) for _, x in core.iterrows()]
    sc = []
    for i in range(30):
        n = int(round(math.exp(r.uniform(math.log(24), math.log(512))))); ns = r.randint(0, n); big = n > 128
        c = norm(dict(n_sram=ns, n_rf=n - ns, n_rom=r.choice([0, 1, 2]), n_excl=r.choice([0, 2, 8]), G=r.choice([1, 2, 4, 8]), D=r.choice([64, 128, 256, 512]),
                      W=r.choice([8, 16] if big else [8, 16, 32]), wp=r.choice([1, 2]), rp=r.choice([1, 2]), algo=r.choice([0, 1, 2, 3]), sr=r.choice([0, 1, 2]), sc=r.choice([0, 1]), fz=0))
        sc.append(c)
    S['scale'] = sc
    S['ports3'] = [rnd_grid(r, **dict(zip(('wp', 'rp'), r.choice([(3, 1), (1, 3), (3, 2), (2, 3), (3, 3)])))) for _ in range(30)]
    S['algo'] = [rnd_grid(r, algo=a) for a in (4, 5, 6) for _ in range(15)]
    fz = []
    for _ in range(40):
        c = rnd_grid(r, sr=r.choice([0, 1, 2, 4]), sc=r.choice([1, 2]) if r.random() < .6 else 0)
        if not (c['sr'] or c['sc']): c['sr'] = 1
        fz += [dict(c, fz=0), dict(c, fz=1)]
    S['fuse'] = fz
    cb = []
    for _ in range(12):
        n = r.choice([32, 64, 96]); ns = r.randint(0, n)
        cb.append(norm(dict(n_sram=ns, n_rf=n - ns, n_rom=r.choice([0, 1, 2]), n_excl=2, G=r.choice([2, 4]), D=r.choice([64, 128, 256]), W=r.choice([8, 16]),
                            wp=r.choice([1, 2, 3]), rp=3, algo=r.choice([4, 5, 6]), sr=r.choice([0, 1]), sc=r.choice([0, 1]), fz=0)))
    S['combo'] = cb
    for name, L in S.items():
        for i, c in enumerate(L):
            c.setdefault('id', i); c.setdefault('kind', name); c.setdefault('base_id', -1)
    return S
def job(a):
    name, node, c = a; t = time.time()
    try: area = synth_area(g.gen_verilog(c), node)
    except Exception as e: return name, node, c, None, str(e)[-200:]
    return name, node, c, area, round(time.time() - t, 2)
if __name__ == "__main__":
    S = build_sets(); os.makedirs('data', exist_ok=True)
    order = ['nangate45', 'sky130hd', 'ihp130', 'gf180', 'asap7']   # stress sets first, then the larger libraries
    plan = [(n, 'nangate45') for n in S if n != 'core'] + [('core', node) for node in order]
    jobs = []
    for n, node in plan:
        f = f'data/{n}_{node}.csv'; done = set()
        if os.path.exists(f): done = set(int(x['id']) for x in csv.DictReader(open(f)))
        jobs += [(n, node, c) for c in S[n] if c['id'] not in done]
    print('jobs', len(jobs), flush=True)
    fields = ['id', 'kind', 'base_id'] + g.KEYS + ['area', 'cycles', 'synth_s']
    with Pool(int(os.environ.get('NPROC', '8'))) as P:
        for k, (n, node, c, area, info) in enumerate(P.imap_unordered(job, jobs)):
            if area is None: print('FAIL', n, node, c['id'], info, flush=True); continue
            f = f'data/{n}_{node}.csv'; new = not os.path.exists(f)
            with open(f, 'a', newline='') as fh:
                w = csv.DictWriter(fh, fieldnames=fields)
                if new: w.writeheader()
                w.writerow(dict({k: c[k] for k in ['id', 'kind', 'base_id'] + g.KEYS}, area=round(area, 3), cycles=g.cycles_formula(c, K), synth_s=info))
            if k % 100 == 0: print(k, n, node, flush=True)
    print('done', flush=True)
