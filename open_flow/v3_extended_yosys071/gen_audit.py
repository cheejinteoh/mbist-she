"""Audit sets (open flow, NanGate45, Yosys 0.71), used by run_audit.py.
attr   : 40 base designs, each with counterfactual variants that remove one hardware block (row repair, column
         repair, fuse chain + BISR, the ROMs, one RAM, one controller), to measure the marginal area of each block.
falsify: a search for the designs on which SHE is most likely to fail. From 20,000 random configurations of an
         extended grid (up to 64 memories, 8 controllers, 3 ports, 7 algorithms, fuse chain), the 25 with the largest
         learned correction |log(SHE / structural)| and the 25 farthest from the training designs are synthesized."""
import csv, os, random, sys, math
from multiprocessing import Pool
import numpy as np, pandas as pd
import mbist_generator as g
from gen_dataset import job, K, norm
EXT = dict(n_sram=list(range(0, 33)), n_rf=list(range(0, 33)), n_rom=[0, 1, 2, 4], n_excl=[0, 2, 8], G=[1, 2, 3, 4, 6, 8], D=[64, 128, 256, 512], W=[8, 16, 32],
           wp=[1, 2, 3], rp=[1, 2, 3], algo=list(range(7)), sr=[0, 1, 2, 4], sc=[0, 1, 2], fz=[0, 1])
def attr_set():
    r = random.Random(77); out = []; k = 0
    for b in range(40):
        while True:
            c = norm(dict(n_sram=r.randint(1, 8), n_rf=r.randint(1, 8), n_rom=r.choice([1, 2]), n_excl=r.choice([0, 2]), G=r.choice([2, 3, 4]), D=r.choice([64, 128, 256, 512]),
                          W=r.choice([8, 16, 32]), wp=r.choice([1, 2]), rp=r.choice([1, 2]), algo=r.choice([0, 1, 2, 3]), sr=r.choice([1, 2, 4]), sc=r.choice([1, 2]), fz=1))
            if c['G'] >= 2: break
        vs = {'base': c, 'no_rowrep': dict(c, sr=0), 'no_colrep': dict(c, sc=0), 'no_fuse': dict(c, fz=0), 'no_rom': dict(c, n_rom=0),
              'minus_ram': dict(c, n_sram=c['n_sram'] - 1) if c['n_sram'] > 1 else dict(c, n_rf=c['n_rf'] - 1), 'minus_ctrl': dict(c, G=c['G'] - 1)}
        for v, cc in vs.items():
            cc = norm(cc); cc.update(id=k, kind=v, base_id=b); out.append(cc); k += 1
    return out
def falsify_set():
    import analysis_lib
    from analysis_lib import SHE, to_c, NAND
    core = pd.concat([pd.read_csv('data/core_nangate45.csv'), pd.read_csv('data/fuse_nangate45.csv')]); core['fz'] = core.get('fz', 0).fillna(0)
    cc = [to_c(x) for x in core.to_dict('records')]; y = core.area.values / NAND['nangate45']
    m = SHE('area').fit(cc, y)
    r = random.Random(99); pool = []
    while len(pool) < 20000:
        c = norm({k: r.choice(v) for k, v in EXT.items()})
        if 1 <= c['n_sram'] + c['n_rf'] + c['n_rom'] <= 64 and c['n_sram'] + c['n_rf'] >= 1: pool.append(c)
    pc = [to_c(dict(c)) for c in pool]
    corr = np.abs(np.log(m.predict(pc) / m.predict(pc, struct_only=True)))
    X = analysis_lib.gfeats(pc); Xt = analysis_lib.gfeats(cc); mu, sd = Xt.mean(), Xt.std().replace(0, 1)
    from sklearn.neighbors import NearestNeighbors
    nn = NearestNeighbors(n_neighbors=5).fit(((Xt - mu) / sd).values); dist = nn.kneighbors(((X - mu) / sd).values)[0].mean(1)
    pick = list(np.argsort(-corr)[:25]); pick += [i for i in np.argsort(-dist) if i not in pick][:25]
    out = []
    for k, i in enumerate(pick):
        c = dict(pool[i]); c.update(id=k, kind='corr' if k < 25 else 'dist', base_id=-1); out.append(c)
    return out
if __name__ == "__main__":
    which = sys.argv[1:] or ['attr', 'falsify']
    fields = ['id', 'kind', 'base_id'] + g.KEYS + ['area', 'cycles', 'synth_s']
    for name in which:
        L = attr_set() if name == 'attr' else falsify_set(); f = f'data/{name}_nangate45.csv'; done = set()
        if os.path.exists(f): done = set(int(x['id']) for x in csv.DictReader(open(f)))
        jobs = [(name, 'nangate45', c) for c in L if c['id'] not in done]; print(name, 'jobs', len(jobs), flush=True)
        with Pool(int(os.environ.get('NPROC', '5'))) as P:
            for i, (n, node, c, area, info) in enumerate(P.imap_unordered(job, jobs)):
                if area is None: print('FAIL', c['id'], info, flush=True); continue
                new = not os.path.exists(f)
                with open(f, 'a', newline='') as fh:
                    w = csv.DictWriter(fh, fieldnames=fields)
                    if new: w.writeheader()
                    w.writerow(dict({k: c[k] for k in ['id', 'kind', 'base_id'] + g.KEYS}, area=round(area, 3), cycles=g.cycles_formula(c, K), synth_s=info))
                if i % 50 == 0: print(name, i, flush=True)
    print('done', flush=True)
