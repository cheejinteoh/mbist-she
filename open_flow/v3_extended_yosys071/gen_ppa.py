"""Power and timing labels (NanGate45): re-synthesize the open-flow sets with Yosys 0.71 and extract MBIST
leakage power (nW) and logic-level critical-path delay (ps) with ppa_labels.py. Resumable.
Output: data/ppa_<set>_nangate45.csv with id, area, leakage, delay, cells, ffs."""
import csv, os, sys, time
from multiprocessing import Pool
import pandas as pd
import mbist_generator as g
from ppa_labels import synth_ppa
SETS = sys.argv[1:] or ['core', 'fuse', 'algo', 'ports3', 'scale', 'combo', 'plan']
def job(a):
    name, c = a; t = time.time()
    try: r = synth_ppa(g.gen_verilog(c))
    except Exception as e: return name, c, None, str(e)[-200:]
    r['t_s'] = round(time.time() - t, 2); return name, c, r, None
if __name__ == "__main__":
    jobs = []
    for s in SETS:
        d = pd.read_csv(f'data/{s}_nangate45.csv'); d['fz'] = d.get('fz', 0); f = f'data/ppa_{s}_nangate45.csv'
        done = set(int(x['id']) for x in csv.DictReader(open(f))) if os.path.exists(f) else set()
        jobs += [(s, dict({k: int(r[k]) for k in g.KEYS}, id=int(r['id']))) for r in d.to_dict('records') if int(r['id']) not in done]
    print('jobs', len(jobs), flush=True)
    with Pool(int(os.environ.get('NPROC', '5'))) as P:
        for i, (s, c, r, err) in enumerate(P.imap_unordered(job, jobs)):
            if r is None: print('FAIL', s, c['id'], err, flush=True); continue
            f = f'data/ppa_{s}_nangate45.csv'; new = not os.path.exists(f)
            with open(f, 'a', newline='') as fh:
                w = csv.DictWriter(fh, fieldnames=['id', 'area', 'leakage', 'delay', 'cells', 'ffs', 't_s'])
                if new: w.writeheader()
                w.writerow(dict(id=c['id'], **{k: round(v, 3) if isinstance(v, float) else v for k, v in r.items()}))
            if i % 100 == 0: print(i, s, flush=True)
    print('done', flush=True)
