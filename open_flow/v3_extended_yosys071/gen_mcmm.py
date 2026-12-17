"""Multicorner labels (MCMM-style signoff of one netlist): each design is synthesized once with the typical-corner
library (Yosys 0.71, area-oriented mapping, as in the base flow); the same netlist is then analyzed at the slow,
typical, and fast corners: critical-path delay (ppa_labels.sta) and leakage power. Cell area is corner-independent
because the corner libraries share cell footprints.
  IHP SG13G2: slow 1.08 V 125 C, typical 1.20 V 25 C, fast 1.32 V -40 C
  GF180MCU 9T: ss 4.5 V 125 C, tt 5.0 V 25 C, ff 5.5 V -40 C
Output: data/mcmm_<node>.csv"""
import csv, json, os, subprocess, sys, tempfile, time, re
from multiprocessing import Pool
import pandas as pd
import mbist_generator as g
import ppa_labels
from synthesize import NODES, L as LIBDIR, YOSYS
CORNERS = {'ihp130': {'slow': 'ihp130_slow.lib', 'typ': 'ihp130.lib', 'fast': 'ihp130_fast.lib'},
           'gf180': {'slow': 'gf180_ss.lib', 'typ': 'gf180.lib', 'fast': 'gf180_ff.lib'}}
PLAN = [('ihp130', s) for s in ('core', 'scale', 'ports3', 'algo', 'combo')] + [('gf180', 'core')]
def job(a):
    node, sname, c = a; t = time.time(); lib = os.path.join(LIBDIR, CORNERS[node]['typ'])
    try:
        with tempfile.TemporaryDirectory() as d:
            open(f'{d}/d.v', 'w').write(g.gen_verilog(c))
            sc = (f"read_verilog -sv {d}/d.v; hierarchy -top mbist_top; synth -top mbist_top -flatten; dfflibmap -liberty {lib}; abc -liberty {lib}; "
                  f"opt_clean -purge; tee -q -o {d}/stat.txt stat -liberty {lib}; write_json {d}/n.json")
            subprocess.run([YOSYS, '-q', '-p', sc], capture_output=True, text=True, cwd=d)
            area = float(re.search(r"Chip area for (?:top )?module '\\?mbist_top': ([0-9.]+)", open(f'{d}/stat.txt').read()).group(1))
            net = json.load(open(f'{d}/n.json'))
        out = dict(area=area)
        for k, f in CORNERS[node].items():
            r = ppa_labels.sta(net, os.path.join(LIBDIR, f)); out[f'delay_{k}'] = r['delay']; out[f'leak_{k}'] = r['leakage']
        out['cells'] = r['cells']; out['t_s'] = round(time.time() - t, 2)
        return node, sname, c, out, None
    except Exception as e:
        return node, sname, c, None, str(e)[-300:]
if __name__ == "__main__":
    jobs = []
    for node, s in PLAN:
        d = pd.read_csv(f'data/{s}_nangate45.csv'); d['fz'] = d.get('fz', 0); f = f'data/mcmm_{node}.csv'
        done = set((x['set'], int(x['id'])) for x in csv.DictReader(open(f))) if os.path.exists(f) else set()
        jobs += [(node, s, dict({k: int(r[k]) for k in g.KEYS}, id=int(r['id']))) for r in d.to_dict('records') if (s, int(r['id'])) not in done]
    print('jobs', len(jobs), flush=True)
    fields = ['set', 'id', 'area', 'delay_slow', 'delay_typ', 'delay_fast', 'leak_slow', 'leak_typ', 'leak_fast', 'cells', 't_s']
    with Pool(int(os.environ.get('NPROC', '5'))) as P:
        for i, (node, s, c, r, err) in enumerate(P.imap_unordered(job, jobs)):
            if r is None: print('FAIL', node, s, c['id'], err, flush=True); continue
            f = f'data/mcmm_{node}.csv'; new = not os.path.exists(f)
            with open(f, 'a', newline='') as fh:
                w = csv.DictWriter(fh, fieldnames=fields)
                if new: w.writeheader()
                w.writerow(dict(set=s, id=c['id'], **{k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}))
            if i % 100 == 0: print(i, node, s, flush=True)
    print('done', flush=True)
