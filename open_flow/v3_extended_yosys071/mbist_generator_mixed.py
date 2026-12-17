"""mbist_generator_mixed.py -- mixed-size variant of mbist_generator.py: every memory has its own depth/width. c = dict(rams=[(t,D,W)], roms=[(D,W)], G, wp, rp, algo, sr, sc)."""
import math, re, sys
sys.path.insert(0,'.')
from mbist_generator import ALGOS, algo_counts, per_word, expand, clog2
def cycles_formula(c, K=dict(c_end=4, r_end=4)):
    pw = per_word(c["algo"], c["wp"]); G = c["G"]; RAMS = c["rams"]; res = []
    if RAMS:
        groups = [[] for _ in range(G)]
        for k, r in enumerate(RAMS): groups[k % G].append(r)
        res.append(max(sum(r[1] * pw for r in grp) for grp in groups) + K["c_end"])
    if c["roms"]: res.append(sum(r[0] for r in c["roms"]) + K["r_end"])
    return max(res)
def gen_verilog(c, top="mbist_top", blackbox=True, want_ports=False):
    G, wp, rp, algo, sr, sc = [c[k] for k in ("G", "wp", "rp", "algo", "sr", "sc")]; RAMS, ROMS = c["rams"], c["roms"]
    n_ram, n_rom = len(RAMS), len(ROMS); G = G if n_ram else 0; assert n_ram + n_rom >= 1 and (G <= n_ram)
    groups = [[] for _ in range(G)]
    for k in range(n_ram): groups[k % G].append(k)
    elems = ALGOS[algo][1]; ne = len(elems); ops = expand(algo, wp); dirs = [d for d, _ in elems]
    L = {e: sum(1 for o in ops if o[0] == e) for e in range(ne)}; SW = max(1, clog2(max(L.values()) + 1))
    v = []; A = v.append
    kinds = sorted(set([(r[0], r[1], r[2]) for r in RAMS] + [("O", r[0], r[1]) for r in ROMS]))
    mname = lambda t, D, W: f"MEM_{t}_{D}x{W}"
    if blackbox:
        for (t, D, W) in kinds:
            AW = clog2(D); pl = ["clk"]
            if t in "SR":
                for p in range(wp): pl += [f"we{p}", f"wa{p}", f"wd{p}"] + ([f"wm{p}"] if t == "R" else [])
                for p in range(rp): pl += [f"re{p}", f"ra{p}", f"rd{p}"]
            else: pl += ["re0", "ra0", "rd0"]
            A("(* blackbox *) module %s(%s);" % (mname(t, D, W), ", ".join(pl))); A("  input clk;")
            if t in "SR":
                for p in range(wp):
                    A(f"  input we{p}; input [{AW-1}:0] wa{p}; input [{W-1}:0] wd{p};")
                    if t == "R": A(f"  input [{W-1}:0] wm{p};")
                for p in range(rp): A(f"  input re{p}; input [{AW-1}:0] ra{p}; output [{W-1}:0] rd{p};")
            else: A(f"  input re0; input [{AW-1}:0] ra0; output [{W-1}:0] rd0;")
            A("endmodule")
    plist = ["clk", "rst_n", "bist_start", "bist_done", "bist_fail"]; decl = ["input clk, rst_n, bist_start;", "output bist_done;", "output bist_fail;"]
    for k, (t, D, W) in enumerate(RAMS):
        AW = clog2(D); CW = clog2(W)
        for p in range(wp):
            plist += [f"f{k}_we{p}", f"f{k}_wa{p}", f"f{k}_wd{p}"]; decl += [f"input f{k}_we{p};", f"input [{AW-1}:0] f{k}_wa{p};", f"input [{W-1}:0] f{k}_wd{p};"]
            if t == "R": plist.append(f"f{k}_wm{p}"); decl.append(f"input [{W-1}:0] f{k}_wm{p};")
        for p in range(rp):
            plist += [f"f{k}_re{p}", f"f{k}_ra{p}", f"f{k}_rd{p}"]; decl += [f"input f{k}_re{p};", f"input [{AW-1}:0] f{k}_ra{p};", f"output [{W-1}:0] f{k}_rd{p};"]
        if sr: plist.append(f"rrsel{k}"); decl.append(f"output [{sr*(wp+rp)-1}:0] rrsel{k};")
        if sc: plist.append(f"rcsel{k}"); decl.append(f"output [{sc*W-1}:0] rcsel{k};")
    for r, (D, W) in enumerate(ROMS):
        AW = clog2(D); plist += [f"o{r}_re", f"o{r}_ra", f"o{r}_rd", f"o{r}_sig"]
        decl += [f"input o{r}_re;", f"input [{AW-1}:0] o{r}_ra;", f"output [{W-1}:0] o{r}_rd;", f"input [{W-1}:0] o{r}_sig;"]
    A(f"module {top}({', '.join(plist)});")
    for dd in decl: A("  " + dd)
    done_bits, fail_bits = [], []
    for g, members in enumerate(groups):
        ng = len(members); MW = clog2(max(ng, 2)); AWg = max(clog2(RAMS[k][1]) for k in members)
        A(f"  // ---------------- RAM controller {g}: {ng} memories ----------------")
        A(f"  reg run{g}, fin{g}, fin{g}_q, fin{g}_qq; reg [{MW-1}:0] mi{g}; reg [2:0] el{g}; reg [{SW-1}:0] sp{g}; reg [{AWg-1}:0] ad{g}; reg dr{g};")
        A(f"  reg isw{g}, dbit{g}, wpt{g}; reg [{SW-1}:0] last{g}; reg ndr{g}; reg [{AWg-1}:0] dlast{g};")
        A("  always @* begin"); A(f"    isw{g}=1'b0; dbit{g}=1'b0; wpt{g}=1'b0;"); A(f"    case ({{el{g}, sp{g}}})")
        for (e, s_, w, d, p) in ops: A(f"      {{3'd{e}, {SW}'d{s_}}}: begin isw{g}=1'b{w}; dbit{g}=1'b{d}; wpt{g}=1'b{p}; end")
        A("      default: ;"); A("    endcase"); A(f"    case (el{g})")
        for e in range(ne): A(f"      3'd{e}: last{g} = {SW}'d{L[e]-1};")
        A(f"      default: last{g} = {SW}'d0;"); A("    endcase"); A(f"    case (el{g}+3'd1)")
        for e in range(1, ne): A(f"      3'd{e}: ndr{g} = 1'b{1 if dirs[e]=='dn' else 0};")
        A(f"      default: ndr{g} = 1'b0;"); A("    endcase"); A(f"    case (mi{g})")
        for slot, k in enumerate(members): A(f"      {MW}'d{slot}: dlast{g} = {AWg}'d{RAMS[k][1]-1};")
        A(f"      default: dlast{g} = {AWg}'d0;"); A("    endcase"); A("  end")
        A(f"  wire step_end{g} = (sp{g} == last{g}); wire addr_end{g} = dr{g} ? (ad{g} == {AWg}'d0) : (ad{g} == dlast{g});")
        A(f"  wire elem_end{g} = step_end{g} & addr_end{g}; wire mem_end{g} = elem_end{g} & (el{g} == 3'd{ne-1}); wire last_mem{g} = (mi{g} == {MW}'d{ng-1}); wire [2:0] nel{g} = el{g} + 3'd1;")
        A("  always @(posedge clk or negedge rst_n) begin")
        A(f"    if (!rst_n) begin run{g}<=0; fin{g}<=0; fin{g}_q<=0; fin{g}_qq<=0; mi{g}<=0; el{g}<=0; sp{g}<=0; ad{g}<=0; dr{g}<=0; end")
        A(f"    else begin fin{g}_q <= fin{g}; fin{g}_qq <= fin{g}_q;")
        A(f"      if (!run{g} && !fin{g}) begin if (bist_start) begin run{g}<=1; mi{g}<=0; el{g}<=0; sp{g}<=0; ad{g}<=0; dr{g}<=0; end end")
        A(f"      else if (run{g}) begin if (!step_end{g}) sp{g} <= sp{g} + 1'b1; else begin sp{g} <= 0;")
        A(f"          if (!addr_end{g}) ad{g} <= dr{g} ? ad{g} - 1'b1 : ad{g} + 1'b1;")
        A(f"          else if (!mem_end{g}) begin el{g} <= nel{g}; dr{g} <= ndr{g}; ad{g} <= ndr{g} ? dlast{g} : {AWg}'d0; end")
        A(f"          else if (!last_mem{g}) begin mi{g} <= mi{g} + 1'b1; el{g} <= 0; dr{g} <= 0; ad{g} <= 0; end")
        A(f"          else begin run{g} <= 0; fin{g} <= 1; end end end end end")
        A(f"  reg rq{g}, eq{g}; reg [{MW-1}:0] mq{g}; reg [{AWg-1}:0] adq{g};")
        A(f"  always @(posedge clk or negedge rst_n) begin if (!rst_n) begin rq{g}<=0; eq{g}<=0; mq{g}<=0; adq{g}<=0; end else begin rq{g} <= run{g} & ~isw{g}; eq{g} <= dbit{g}; mq{g} <= mi{g}; adq{g} <= ad{g}; end end")
        fl = []
        for slot, k in enumerate(members):
            t, D, W = RAMS[k]; AW = clog2(D); CW = clog2(W); sel = f"(mi{g} == {MW}'d{slot}) & run{g}"
            A(f"  // RAM {k} ({'SRAM' if t=='S' else 'RF'} {D}x{W}) collar" + (" + repair analysis" if (sr or sc) else ""))
            cn = [".clk(clk)"]
            for p in range(wp):
                en = f"({sel}) & isw{g} & (wpt{g} == 1'b{p})" if wp > 1 else f"({sel}) & isw{g}"
                A(f"  wire m{k}_we{p} = run{g} ? ({en}) : f{k}_we{p}; wire [{AW-1}:0] m{k}_wa{p} = run{g} ? ad{g}[{AW-1}:0] : f{k}_wa{p};")
                A(f"  wire [{W-1}:0] m{k}_wd{p} = run{g} ? {{{W}{{dbit{g}}}}} : f{k}_wd{p};")
                cn += [f".we{p}(m{k}_we{p})", f".wa{p}(m{k}_wa{p})", f".wd{p}(m{k}_wd{p})"]
                if t == "R": A(f"  wire [{W-1}:0] m{k}_wm{p} = run{g} ? {{{W}{{1'b1}}}} : f{k}_wm{p};"); cn.append(f".wm{p}(m{k}_wm{p})")
            for p in range(rp):
                A(f"  wire m{k}_re{p} = run{g} ? (({sel}) & ~isw{g}) : f{k}_re{p}; wire [{AW-1}:0] m{k}_ra{p} = run{g} ? ad{g}[{AW-1}:0] : f{k}_ra{p}; wire [{W-1}:0] r{k}_{p};")
                cn += [f".re{p}(m{k}_re{p})", f".ra{p}(m{k}_ra{p})", f".rd{p}(r{k}_{p})"]; A(f"  assign f{k}_rd{p} = r{k}_{p};")
            A(f"  {mname(t, D, W)} xm_k{k}({', '.join(cn)});")
            mm = " | ".join(f"(r{k}_{p} ^ {{{W}{{eq{g}}}}})" for p in range(rp))
            A(f"  wire [{W-1}:0] mm{k} = {mm}; wire ev{k} = rq{g} & (mq{g} == {MW}'d{slot}) & (|mm{k}); reg fail{k};")
            A(f"  always @(posedge clk or negedge rst_n) begin if (!rst_n) fail{k} <= 1'b0; else if (ev{k}) fail{k} <= 1'b1; end"); fl.append(f"fail{k}")
            if sr:
                A(f"  reg [{AW-1}:0] rra{k} [0:{sr-1}]; reg [{sr-1}:0] rrv{k}; wire [{sr-1}:0] bh{k}; " + " ".join(f"assign bh{k}[{e}] = rrv{k}[{e}] & (rra{k}[{e}] == adq{g}[{AW-1}:0]);" for e in range(sr)))
                A(f"  wire newf{k} = ev{k} & ~(|bh{k});")
                A(f"  always @(posedge clk or negedge rst_n) begin if (!rst_n) begin rrv{k} <= 0; " + " ".join(f"rra{k}[{e}] <= 0;" for e in range(sr)) + f" end else if (newf{k}) begin")
                for e in range(sr): A(f"    {'if' if e==0 else 'else if'} (~rrv{k}[{e}]) begin rrv{k}[{e}] <= 1'b1; rra{k}[{e}] <= adq{g}[{AW-1}:0]; end")
                A("    end end")
                for e in range(sr):
                    for p in range(wp): A(f"  assign rrsel{k}[{e*(wp+rp)+p}] = rrv{k}[{e}] & (rra{k}[{e}] == f{k}_wa{p});")
                    for p in range(rp): A(f"  assign rrsel{k}[{e*(wp+rp)+wp+p}] = rrv{k}[{e}] & (rra{k}[{e}] == f{k}_ra{p});")
            if sc:
                A(f"  reg [{CW-1}:0] rca{k} [0:{sc-1}]; reg [{sc-1}:0] rcv{k}; reg [{CW-1}:0] fb{k};")
                A(f"  integer ii{k}; always @* begin fb{k} = 0; for (ii{k}={W-1}; ii{k}>=0; ii{k}=ii{k}-1) if (mm{k}[ii{k}]) fb{k} = ii{k}; end")
                A(f"  wire [{sc-1}:0] ch{k}; " + " ".join(f"assign ch{k}[{e}] = rcv{k}[{e}] & (rca{k}[{e}] == fb{k});" for e in range(sc)))
                A(f"  wire newc{k} = ev{k} & ~(|ch{k});")
                A(f"  always @(posedge clk or negedge rst_n) begin if (!rst_n) begin rcv{k} <= 0; " + " ".join(f"rca{k}[{e}] <= 0;" for e in range(sc)) + f" end else if (newc{k}) begin")
                for e in range(sc): A(f"    {'if' if e==0 else 'else if'} (~rcv{k}[{e}]) begin rcv{k}[{e}] <= 1'b1; rca{k}[{e}] <= fb{k}; end")
                A("    end end")
                for e in range(sc):
                    for b_ in range(W): A(f"  assign rcsel{k}[{e*W+b_}] = rcv{k}[{e}] & (rca{k}[{e}] == {CW}'d{b_});")
        done_bits.append(f"fin{g}_qq"); fail_bits += fl
    if n_rom:
        MR = clog2(max(n_rom, 2)); AWr = max(clog2(r[0]) for r in ROMS)
        A(f"  // ---------------- ROM controller: {n_rom} ROMs ----------------")
        A(f"  reg rrun, rfin, rfin_q, rfin_qq; reg [{MR-1}:0] rmi; reg [{AWr-1}:0] rad; reg rlast_q, rv_q; reg [{MR-1}:0] rmq; reg [{AWr-1}:0] rdl;")
        A("  always @* begin"); A(f"    case (rmi)")
        for r, (D, W) in enumerate(ROMS): A(f"      {MR}'d{r}: rdl = {AWr}'d{D-1};")
        A(f"      default: rdl = {AWr}'d0;"); A("    endcase"); A("  end")
        A(f"  wire raddr_end = (rad == rdl); wire rlast_mem = (rmi == {MR}'d{n_rom-1});")
        A("  always @(posedge clk or negedge rst_n) begin")
        A(f"    if (!rst_n) begin rrun<=0; rfin<=0; rfin_q<=0; rfin_qq<=0; rmi<=0; rad<=0; rv_q<=0; rlast_q<=0; rmq<=0; end")
        A(f"    else begin rfin_q <= rfin; rfin_qq <= rfin_q; rv_q <= rrun; rlast_q <= rrun & raddr_end; rmq <= rmi;")
        A(f"      if (!rrun && !rfin) begin if (bist_start) begin rrun<=1; rmi<=0; rad<=0; end end")
        A(f"      else if (rrun) begin if (!raddr_end) rad <= rad + 1'b1; else begin rad <= 0; if (!rlast_mem) rmi <= rmi + 1'b1; else begin rrun <= 0; rfin <= 1; end end end end end")
        for r, (D, W) in enumerate(ROMS):
            AW = clog2(D)
            A(f"  wire mo{r}_re = rrun ? (rmi == {MR}'d{r}) : o{r}_re; wire [{AW-1}:0] mo{r}_ra = rrun ? rad[{AW-1}:0] : o{r}_ra; wire [{W-1}:0] ro{r};")
            A(f"  {mname('O', D, W)} xo{r}(.clk(clk), .re0(mo{r}_re), .ra0(mo{r}_ra), .rd0(ro{r})); assign o{r}_rd = ro{r};")
            A(f"  reg [{W-1}:0] misr{r}; reg ofail{r};")
            A(f"  wire [{W-1}:0] mnext{r} = {{misr{r}[{W-2}:0], misr{r}[{W-1}] ^ misr{r}[0]}} ^ ro{r};" if W > 1 else f"  wire [0:0] mnext{r} = misr{r} ^ ro{r};")
            A(f"  always @(posedge clk or negedge rst_n) begin if (!rst_n) begin misr{r} <= 0; ofail{r} <= 0; end")
            A(f"    else if (rv_q && rmq == {MR}'d{r}) begin misr{r} <= rlast_q ? {W}'d0 : mnext{r}; if (rlast_q && (mnext{r} != o{r}_sig)) ofail{r} <= 1'b1; end end"); fail_bits.append(f"ofail{r}")
        done_bits.append("rfin_qq")
    A(f"  assign bist_done = {' & '.join(done_bits)};"); A(f"  assign bist_fail = {' | '.join(fail_bits)};" if len(fail_bits) <= 64 else f"  wire [{len(fail_bits)-1}:0] failv = {{{', '.join(fail_bits)}}}; assign bist_fail = |failv;"); A("endmodule")  # flat OR for very large designs (parser recursion depth)
    src = "\n".join(v) + "\n"; return (src, decl) if want_ports else src
def sim_models(c):
    wp, rp = c["wp"], c["rp"]; kinds = sorted(set([(r[0], r[1], r[2]) for r in c["rams"]] + [("O", r[0], r[1]) for r in c["roms"]])); s = []; A = s.append
    for (t, D, W) in kinds:
        AW = clog2(D); nm = f"MEM_{t}_{D}x{W}"; pl = ["clk"]
        if t in "SR":
            for p in range(wp): pl += [f"we{p}", f"wa{p}", f"wd{p}"] + ([f"wm{p}"] if t == "R" else [])
            for p in range(rp): pl += [f"re{p}", f"ra{p}", f"rd{p}"]
        else: pl += ["re0", "ra0", "rd0"]
        A("module %s(%s);" % (nm, ", ".join(pl))); A("  input clk;")
        if t in "SR":
            for p in range(wp):
                A(f"  input we{p}; input [{AW-1}:0] wa{p}; input [{W-1}:0] wd{p};")
                if t == "R": A(f"  input [{W-1}:0] wm{p};")
            for p in range(rp): A(f"  input re{p}; input [{AW-1}:0] ra{p}; output reg [{W-1}:0] rd{p};")
            A(f"  reg [{W-1}:0] mem [0:{D-1}]; always @(posedge clk) begin")
            for p in range(wp): A(f"    if (we{p}) mem[wa{p}] <= " + (f"(mem[wa{p}] & ~wm{p}) | (wd{p} & wm{p});" if t == "R" else f"wd{p};"))
            for p in range(rp):
                A("`ifdef FAULT"); A(f"    if (re{p}) rd{p} <= mem[ra{p}] ^ ((ra{p}=={AW}'d3) ? {W}'d1 : {W}'d0);"); A("`else"); A(f"    if (re{p}) rd{p} <= mem[ra{p}];"); A("`endif")
            A("  end")
        else: A(f"  input re0; input [{AW-1}:0] ra0; output reg [{W-1}:0] rd0; always @(posedge clk) if (re0) rd0 <= ra0 * {W}'d37 + {W}'d5;")
        A("endmodule")
    return "\n".join(s) + "\n"
def gen_testbench(c, top="mbist_top"):
    rtl, decl = gen_verilog(c, top=top, blackbox=False, want_ports=True)
    tb = ["`timescale 1ns/1ps", "module tb;", "  reg clk=0, rst_n=0, bist_start=0; wire bist_done, bist_fail;"]; cn = [".clk(clk)", ".rst_n(rst_n)", ".bist_start(bist_start)", ".bist_done(bist_done)", ".bist_fail(bist_fail)"]
    for dd in decl[3:]:
        m = re.match(r"(input|output)\s*(\[(\d+):0\])?\s*(\w+);", dd); kind, _, hi, name = m.groups(); w = int(hi) + 1 if hi else 1; val = 0
        if kind == "input" and name.endswith("_sig"):
            r_ = int(re.match(r"o(\d+)_sig", name).group(1)); Dr = c["roms"][r_][0]; mask = (1 << w) - 1; mm = 0
            for a_ in range(Dr):
                data = (a_ * 37 + 5) & mask; mm = ((((mm << 1) & mask) | (((mm >> (w - 1)) ^ mm) & 1)) ^ data) if w > 1 else (mm ^ data)
            val = mm
        tb.append(f"  wire {'[%d:0] ' % (w-1) if hi else ''}{name}" + (f" = {w}'d{val};" if kind == "input" else ";")); cn.append(f".{name}({name})")
    tb += [f"  {top} dut({', '.join(cn)});", "  always #5 clk = ~clk;", "  integer cyc;", "  initial begin", "    #22 rst_n = 1; @(posedge clk); #1 bist_start = 1; @(posedge clk); #1 bist_start = 0; cyc = 1;",
           "    while (!bist_done && cyc < 50000000) begin @(posedge clk); cyc = cyc + 1; end", '    $display("RESULT cycles=%0d fail=%0d", cyc, bist_fail); $finish;', "  end", "endmodule"]
    return rtl + sim_models(c) + "\n".join(tb) + "\n"
