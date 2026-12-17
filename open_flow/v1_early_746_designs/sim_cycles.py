import subprocess, tempfile, os, re, sys, math, random, json
sys.path.insert(0, os.path.dirname(__file__))
import mbist_generator as g

def simulate(cfg, fault=False):
    n_sram, n_rf, n_excl, G, D, W, wp, rp = cfg
    with tempfile.TemporaryDirectory() as d:
        open(f"{d}/t.v", "w").write(g.gen_testbench(*cfg))
        a = ["iverilog", "-g2012"] + (["-DFAULT"] if fault else []) + ["-o", f"{d}/t.vvp", f"{d}/t.v"]
        subprocess.run(a, check=True, capture_output=True)
        out = subprocess.run(["vvp", f"{d}/t.vvp"], capture_output=True, text=True).stdout
    m = re.search(r"cycles=(\d+) fail=(\d)", out)
    return int(m.group(1)), int(m.group(2))

if __name__ == "__main__":
    rnd = random.Random(7)
    def rcfg(small=True):
        D = rnd.choice([16, 32, 64, 128]); W = rnd.choice([4, 8, 16]); wp = rnd.choice([1, 2]); rp = rnd.choice([1, 2])
        ns, nr = rnd.randint(0, 6), rnd.randint(0, 6)
        if ns + nr == 0: ns = 1
        G = rnd.randint(1, ns + nr)
        return (ns, nr, rnd.randint(0, 2), G, D, W, wp, rp)
    rows = []
    for _ in range(30):
        c = rcfg(); cy, fl = simulate(c)
        rows.append((c, cy, fl))
    # fit: cycles = nmax*(D*(5wp+5)+c_mem)+c_end  (least squares on integer grid)
    best = None
    for c_mem in range(-3, 6):
        for c_end in range(-3, 12):
            err = sum(abs(math.ceil((c[0]+c[1])/c[3]) * (c[4]*(5*c[6]+5) + c_mem) + c_end - cy) for c, cy, _ in rows)
            if best is None or err < best[0]: best = (err, c_mem, c_end)
    print("fit (abs err, c_mem, c_end) =", best)
    print("all fault-free passes:", all(f == 0 for _, _, f in rows))
    json.dump(dict(c_mem=best[1], c_end=best[2], fit_err=best[0]), open("cycle_consts.json", "w"))
