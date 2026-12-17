"""Synthesize the CVA6 cache organizations (real/real_designs.json) with the mixed-size generator in ihp130 and nangate45."""
import json, csv, os, time
from multiprocessing import Pool
import mbist_generator_mixed as g3
from synthesize import synth_area
R = json.load(open('real/real_designs.json'))['designs']
def job(a):
    i, node = a; c = R[i]['c']; c = dict(c, rams=[tuple(x) for x in c['rams']]); t = time.time()
    return i, node, synth_area(g3.gen_verilog(c), node), g3.cycles_formula(c), round(time.time() - t, 1)
if __name__ == "__main__":
    jobs = [(i, n) for n in ('ihp130', 'nangate45') for i in range(len(R))]
    with Pool(int(os.environ.get('NPROC', '4'))) as P:
        res = P.map(job, jobs)
    for node in ('ihp130', 'nangate45'):
        with open(f'data/real_{node}.csv', 'w', newline='') as fh:
            w = csv.writer(fh); w.writerow(['id', 'org', 'n_macros', 'macro_area', 'algo', 'sr', 'design', 'area', 'cycles', 'synth_s'])
            for i, n, a, cy, t in sorted(res):
                if n == node: d = R[i]; w.writerow([i, d['org'], d['n_macros'], round(d['macro_area'], 1), d['c']['algo'], d['c']['sr'], json.dumps(d['c']), round(a, 3), cy, t])
    print('real done', flush=True)
