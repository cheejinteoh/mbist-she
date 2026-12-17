import subprocess, tempfile, os, re, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mbist_generator as g
LIB = os.path.join(os.path.dirname(os.path.abspath(__file__)), "lib", "NangateOpenCellLibrary_typical.lib")

def synth_area(cfg, keep=None):
    n_sram, n_rf, n_excl, G, D, W, wp, rp = cfg
    with tempfile.TemporaryDirectory() as d:
        open(f"{d}/d.v", "w").write(g.gen_verilog(*cfg))
        script = (f"read_verilog -sv {d}/d.v; hierarchy -top mbist_top; "
                  f"synth -top mbist_top -flatten; dfflibmap -liberty {LIB}; "
                  f"abc -liberty {LIB}; opt_clean -purge")
        r = subprocess.run(["yosys", "-q", "-p", script + "; tee -o %s/stat.txt stat -liberty %s" % (d, LIB)],
                           capture_output=True, text=True)
        txt = open(f"{d}/stat.txt").read() if os.path.exists(f"{d}/stat.txt") else r.stdout + r.stderr
        m = re.search(r"Chip area for (?:top )?module '\\?mbist_top': ([0-9.]+)", txt)
        if not m: raise RuntimeError(txt[-800:])
        cells = re.search(r"(\d+)\s+cells", txt)
        return float(m.group(1)), int(cells.group(1)) if cells else -1

if __name__ == "__main__":
    for cfg in [(2,1,1,2,64,8,2,2), (8,8,2,2,256,16,1,1), (20,20,4,3,512,32,2,2)]:
        t=time.time(); a,c = synth_area(cfg); print(cfg, "area=%.1f um2 cells=%d  %.1fs" % (a,c,time.time()-t))
