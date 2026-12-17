"""RTL-simulation validation of the v3 generator (Yosys CXXRTL + clang): cycle formula, fault detection,
no false alarms, for the new algorithms, 3-port memories, fuse/BISR logic and large memory counts."""
import random, json, csv, sys
from multiprocessing import Pool
import mbist_generator as g, rtl_sim
K = json.load(open('cycle_constants.json')); OFF = 2   # constant handshake offset of the wrapper counter (calibrated on v2 algorithms)
def cfgs():
    r = random.Random(77); out = []
    for i in range(28):
        ns, nf, no = r.randint(0, 3), r.randint(0, 3), r.randint(0, 2)
        if ns + nf == 0: ns = 1
        n = ns + nf
        out.append(dict(n_sram=ns, n_rf=nf, n_rom=no, n_excl=r.randint(0, 1), G=r.randint(1, n), D=r.choice([16, 32]), W=r.choice([4, 8]),
                        wp=r.choice([1, 2, 3]), rp=r.choice([1, 2, 3]), algo=i % 7, sr=r.choice([0, 1, 2]), sc=r.choice([0, 1]), fz=r.choice([0, 1])))
    out += [dict(n_sram=24, n_rf=24, n_rom=1, n_excl=2, G=4, D=16, W=4, wp=1, rp=2, algo=1, sr=1, sc=0, fz=0),
            dict(n_sram=64, n_rf=32, n_rom=0, n_excl=0, G=8, D=16, W=4, wp=2, rp=1, algo=4, sr=0, sc=1, fz=1),
            dict(n_sram=12, n_rf=12, n_rom=2, n_excl=0, G=3, D=32, W=8, wp=3, rp=3, algo=6, sr=1, sc=1, fz=1)]
    for c in out:
        if not (c['sr'] or c['sc']): c['fz'] = 0
    return out
def one(c):
    cy, f, dn = rtl_sim.simulate(c); fy, ff, fd = rtl_sim.simulate(c, fault=True)
    return dict(c, sim_cycles=cy + OFF, formula=g.cycles_formula(c, K), fail_clean=f, done=dn, fail_fault=ff)
if __name__ == "__main__":
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 2) as P: rows = P.map(one, cfgs())
    with open('cycle_validation.csv', 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    ex = sum(r['sim_cycles'] == r['formula'] for r in rows)
    print(f"cycle formula exact: {ex}/{len(rows)}; fault-free alarms: {sum(r['fail_clean'] for r in rows)}; injected faults detected: {sum(r['fail_fault'] for r in rows)}/{len(rows)}; all done: {all(r['done'] for r in rows)}")
    for r in rows:
        if r['sim_cycles'] != r['formula']: print('MISMATCH', r)
