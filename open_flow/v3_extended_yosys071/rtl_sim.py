"""RTL simulation with Yosys `sim` (no Icarus needed): runs the generated MBIST with behavioral memory
models until bist_done, returns (cycles, fail). A synthesizable wrapper pulses bist_start and counts cycles."""
import subprocess, tempfile, re, os, shutil
import mbist_generator as g
YOSYS=os.environ.get('YOSYS', shutil.which('yowasp-yosys') or 'yowasp-yosys')
def wrapper(c, top="mbist_top", gen=None):
    gen = gen or g
    rtl, decl = gen.gen_verilog(c, top=top, blackbox=False, want_ports=True)
    w = ["module wrap(input clk, input rst_n, output reg [31:0] cyc, output fail, output done);",
         "  reg [1:0] ph; wire bist_start = (ph == 2'd1); wire bist_done, bist_fail; assign fail = bist_fail; assign done = bist_done;",
         "  always @(posedge clk or negedge rst_n) if (!rst_n) ph <= 0; else if (ph != 2'd2) ph <= ph + 1'b1;",
         "  always @(posedge clk or negedge rst_n) if (!rst_n) cyc <= 0; else if (ph == 2'd2 && !bist_done) cyc <= cyc + 1'b1;"]
    cn = [".clk(clk)", ".rst_n(rst_n)", ".bist_start(bist_start)", ".bist_done(bist_done)", ".bist_fail(bist_fail)"]
    for d in decl[3:]:
        m = re.match(r"(input|output)\s*(\[(\d+):0\])?\s*(\w+);", d); kind, _, hi, name = m.groups(); wd = int(hi) + 1 if hi else 1
        val = 0
        if kind == "input" and name.endswith("_sig"):
            mask = (1 << wd) - 1; s = 0
            for a_ in range(c["D"]):
                data = (a_ * 37 + 5) & mask
                s = ((((s << 1) & mask) | (((s >> (wd - 1)) ^ s) & 1)) ^ data) if wd > 1 else (s ^ data)
            val = s
        w.append(f"  wire {'[%d:0] ' % (wd-1) if hi else ''}{name}" + (f" = {wd}'d{val};" if kind == "input" else ";")); cn.append(f".{name}({name})")
    w += [f"  {top} dut({', '.join(cn)});", "endmodule"]
    return rtl + gen.sim_models(c) + "\n".join(w) + "\n"
CXXRTL_INC = os.path.join(os.path.dirname(__import__('yowasp_yosys').__file__), 'share', 'include', 'backends', 'cxxrtl', 'runtime')
DRIVER = r"""
#include <cstdio>
#include "wrap.cc"
int main(int argc, char **argv) {
  long limit = atol(argv[1]); cxxrtl_design::p_wrap top;
  top.p_clk.set<bool>(false); top.p_rst__n.set<bool>(false); top.step();
  for (int i = 0; i < 2; i++) { top.p_clk.set<bool>(true); top.step(); top.p_clk.set<bool>(false); top.step(); }
  top.p_rst__n.set<bool>(true); top.step();
  long n = 0;
  for (; n < limit && !top.p_done.get<bool>(); n++) { top.p_clk.set<bool>(true); top.step(); top.p_clk.set<bool>(false); top.step(); }
  printf("RESULT cyc=%u fail=%d done=%d\n", top.p_cyc.get<uint32_t>(), (int)top.p_fail.get<bool>(), (int)top.p_done.get<bool>());
  return 0;
}
"""
def simulate(c, fault=False, ncyc=None, gen=None):
    """Cycle-accurate RTL simulation through Yosys CXXRTL + clang++ (Yosys `sim` is not in the WASM build)."""
    ncyc = ncyc or int((gen.cycles_formula(c) if gen else g.cycles_formula(c, {'c_mem':4,'c_end':4,'r_mem':0,'r_end':4})) * 1.05) + 64
    with tempfile.TemporaryDirectory() as d:
        open(f"{d}/t.v", "w").write(wrapper(c, gen=gen)); open(f"{d}/main.cc", "w").write(DRIVER)
        sc = f"read_verilog -sv {'-DFAULT ' if fault else ''}t.v; hierarchy -top wrap; proc; flatten; opt; write_cxxrtl wrap.cc"
        r = subprocess.run([YOSYS, "-q", "-p", sc], capture_output=True, text=True, cwd=d)
        if r.returncode: raise RuntimeError(r.stderr[-800:])
        r = subprocess.run(["clang++", "-std=c++14", "-O1", "-w", f"-I{CXXRTL_INC}", "main.cc", "-o", "sim"], capture_output=True, text=True, cwd=d)
        if r.returncode: raise RuntimeError(r.stderr[-800:])
        out = subprocess.run([f"{d}/sim", str(ncyc)], capture_output=True, text=True).stdout
    m = re.search(r"cyc=(\d+) fail=(\d) done=(\d)", out)
    return int(m.group(1)), int(m.group(2)), int(m.group(3))
