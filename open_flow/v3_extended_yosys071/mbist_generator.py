"""
mbist_generator.py -- open-source MBIST generator, open-flow v3 (extends the base-flow generator, ../v2_base_yosys033/mbist_generator.py).

v3 adds: March SS (22N), March RAW (26N) and an 8-write hammer test (21N); up to 3 write and 3 read ports;
fz=1: fuse-register chain (load from repair analysis, serial shift, restore at power-up) and BISR column steering.

Adds to v1: test algorithm choice (MATS+, March C-, March C+, March B), ROM test with MISR signature,
built-in repair analysis (row/column redundancy registers, comparators, allocation logic) and
exposes parameters for ports.  Memories are black boxes; area = synthesized MBIST logic only.

Design parameters (dict / tuple KEYS):
  n_sram, n_rf, n_rom   tested memories by type      n_excl  memories excluded from test
  G      RAM controllers (parallel groups)           D, W    depth, width
  wp, rp write / read ports (RAM)                    algo    index into ALGOS
  sr, sc spare rows / spare columns per RAM (repair analysis entries)
"""
import math, re

KEYS = ["n_sram", "n_rf", "n_rom", "n_excl", "G", "D", "W", "wp", "rp", "algo", "sr", "sc", "fz"]
ALGOS = {
 0: ("MATS+",   [("up", ["W0"]), ("up", ["R0", "W1"]), ("dn", ["R1", "W0"])]),
 1: ("March C-",[("up", ["W0"]), ("up", ["R0", "W1"]), ("up", ["R1", "W0"]), ("dn", ["R0", "W1"]), ("dn", ["R1", "W0"]), ("dn", ["R0"])]),
 2: ("March C+",[("up", ["W0"]), ("up", ["R0", "W1", "R1"]), ("up", ["R1", "W0", "R0"]), ("dn", ["R0", "W1", "R1"]), ("dn", ["R1", "W0", "R0"]), ("dn", ["R0"])]),
 3: ("March B",[("up", ["W0"]), ("up", ["R0", "W1", "R1", "W0", "R0", "W1"]), ("up", ["R1", "W0", "W1"]), ("dn", ["R1", "W0", "W1", "W0"]), ("dn", ["R0", "W1", "W0"])]),
 4: ("March SS",[("up", ["W0"]), ("up", ["R0", "R0", "W0", "R0", "W1"]), ("up", ["R1", "R1", "W1", "R1", "W0"]), ("dn", ["R0", "R0", "W0", "R0", "W1"]), ("dn", ["R1", "R1", "W1", "R1", "W0"]), ("up", ["R0"])]),
 5: ("March RAW",[("up", ["W0"]), ("up", ["R0", "W0", "R0", "R0", "W1", "R1"]), ("up", ["R1", "W1", "R1", "R1", "W0", "R0"]), ("dn", ["R0", "W0", "R0", "R0", "W1", "R1"]), ("dn", ["R1", "W1", "R1", "R1", "W0", "R0"]), ("up", ["R0"])]),
 6: ("Hammer-8",[("up", ["W0"]), ("up", ["R0"] + ["W1"] * 8 + ["R1"]), ("dn", ["R1"] + ["W0"] * 8 + ["R0"])]),
}
def clog2(x): return max(1, math.ceil(math.log2(x)))

def algo_counts(a):
    ops = [o for _, e in ALGOS[a][1] for o in e]
    return sum(o[0] == "W" for o in ops), sum(o[0] == "R" for o in ops)

def per_word(a, wp):
    nw, nr = algo_counts(a); return nw * wp + nr

def expand(a, wp):
    out = []
    for e, (_, ops) in enumerate(ALGOS[a][1]):
        s = 0
        for o in ops:
            d = int(o[1])
            if o[0] == "W":
                for p in range(wp): out.append((e, s, 1, d, p)); s += 1
            else: out.append((e, s, 0, d, 0)); s += 1
    return out

def cycles_formula(c, K):
    """c: dict of parameters; K: calibrated constants dict."""
    n_ram = c["n_sram"] + c["n_rf"]; res = []
    if n_ram: res.append(math.ceil(n_ram / c["G"]) * (c["D"] * per_word(c["algo"], c["wp"]) + K["c_mem"]) + K["c_end"])
    if c["n_rom"]: res.append(c["n_rom"] * (c["D"] + K["r_mem"]) + K["r_end"])
    return max(res)

def gen_verilog(c, top="mbist_top", blackbox=True, want_ports=False):
    n_sram, n_rf, n_rom, n_excl, G, D, W, wp, rp, algo, sr, sc, fz = [c.get(k, 0) for k in KEYS]
    WPW = clog2(wp); fz = fz if (sr or sc) else 0
    n_ram = n_sram + n_rf; G = G if n_ram else 0; assert n_ram + n_rom >= 1 and (G <= n_ram) and (n_ram == 0 or G >= 1)
    AW, CW = clog2(D), clog2(W)
    rams = [("S", i) for i in range(n_sram)] + [("R", i) for i in range(n_rf)]
    groups = [[] for _ in range(G)]
    for k in range(n_ram): groups[k % G].append(k)
    elems = ALGOS[algo][1]; ne = len(elems); ops = expand(algo, wp)
    L = {e: sum(1 for o in ops if o[0] == e) for e in range(ne)}; SW = max(1, clog2(max(L.values()) + 1))
    dirs = [d for d, _ in elems]
    v = []; A = v.append
    def blk(t):
        pl = ["clk"]
        if t in "SR":
            for p in range(wp): pl += [f"we{p}", f"wa{p}", f"wd{p}"] + ([f"wm{p}"] if t == "R" else [])
            for p in range(rp): pl += [f"re{p}", f"ra{p}", f"rd{p}"]
        else: pl += ["re0", "ra0", "rd0"]
        return pl
    if blackbox:
        for t in "SRO":
            A("(* blackbox *) module MEM_%s(%s);" % (t, ", ".join(blk(t)))); A("  input clk;")
            if t in "SR":
                for p in range(wp):
                    A(f"  input we{p}; input [{AW-1}:0] wa{p}; input [{W-1}:0] wd{p};")
                    if t == "R": A(f"  input [{W-1}:0] wm{p};")
                for p in range(rp): A(f"  input re{p}; input [{AW-1}:0] ra{p}; output [{W-1}:0] rd{p};")
            else: A(f"  input re0; input [{AW-1}:0] ra0; output [{W-1}:0] rd0;")
            A("endmodule")
    plist = ["clk", "rst_n", "bist_start", "bist_done", "bist_fail"]
    decl = ["input clk, rst_n, bist_start;", "output bist_done;", "output bist_fail;"]
    if fz:
        plist += ["fuse_load", "fuse_shift", "fuse_restore", "fuse_si", "fuse_so", "fuse_busy"]
        decl += ["input fuse_load;", "input fuse_shift;", "input fuse_restore;", "input fuse_si;", "output fuse_so;", "output fuse_busy;"]
    for k, (t, i) in enumerate(rams):
        for p in range(wp):
            plist += [f"f{k}_we{p}", f"f{k}_wa{p}", f"f{k}_wd{p}"]
            decl += [f"input f{k}_we{p};", f"input [{AW-1}:0] f{k}_wa{p};", f"input [{W-1}:0] f{k}_wd{p};"]
            if t == "R": plist.append(f"f{k}_wm{p}"); decl.append(f"input [{W-1}:0] f{k}_wm{p};")
        for p in range(rp):
            plist += [f"f{k}_re{p}", f"f{k}_ra{p}", f"f{k}_rd{p}"]
            decl += [f"input f{k}_re{p};", f"input [{AW-1}:0] f{k}_ra{p};", f"output [{W-1}:0] f{k}_rd{p};"]
        if sr: plist.append(f"rrsel{k}"); decl.append(f"output [{sr*(wp+rp)-1}:0] rrsel{k};")
        if sc: plist.append(f"rcsel{k}"); decl.append(f"output [{sc*W-1}:0] rcsel{k};")
        if fz and sc:
            for p in range(rp): plist.append(f"f{k}_sp{p}"); decl.append(f"input [{sc-1}:0] f{k}_sp{p};")
    for r in range(n_rom):
        plist += [f"o{r}_re", f"o{r}_ra", f"o{r}_rd", f"o{r}_sig"]
        decl += [f"input o{r}_re;", f"input [{AW-1}:0] o{r}_ra;", f"output [{W-1}:0] o{r}_rd;", f"input [{W-1}:0] o{r}_sig;"]
    for e in range(n_excl):
        for p in range(wp):
            plist += [f"x{e}_we{p}", f"x{e}_wa{p}", f"x{e}_wd{p}"]
            decl += [f"input x{e}_we{p};", f"input [{AW-1}:0] x{e}_wa{p};", f"input [{W-1}:0] x{e}_wd{p};"]
        for p in range(rp):
            plist += [f"x{e}_re{p}", f"x{e}_ra{p}", f"x{e}_rd{p}"]
            decl += [f"input x{e}_re{p};", f"input [{AW-1}:0] x{e}_ra{p};", f"output [{W-1}:0] x{e}_rd{p};"]
    A(f"module {top}({', '.join(plist)});")
    for d in decl: A("  " + d)
    for e in range(n_excl):
        cn = [".clk(clk)"]
        for p in range(wp): cn += [f".we{p}(x{e}_we{p})", f".wa{p}(x{e}_wa{p})", f".wd{p}(x{e}_wd{p})", f".wm{p}({{{W}{{1'b1}}}})"]
        for p in range(rp): cn += [f".re{p}(x{e}_re{p})", f".ra{p}(x{e}_ra{p})", f".rd{p}(x{e}_rd{p})"]
        A(f"  MEM_R xm{e}({', '.join(cn)});")
    done_bits, fail_bits, fuse_chain = [], [], []
    for g, members in enumerate(groups):
        ng = len(members); MW = clog2(max(ng, 2))
        A(f"  // ---------------- RAM controller {g}: {ng} memories ----------------")
        A(f"  reg run{g}, fin{g}, fin{g}_q, fin{g}_qq; reg [{MW-1}:0] mi{g}; reg [2:0] el{g}; reg [{SW-1}:0] sp{g}; reg [{AW-1}:0] ad{g}; reg dr{g};")
        A(f"  reg isw{g}, dbit{g}; reg [{WPW-1}:0] wpt{g}; reg [{SW-1}:0] last{g}; reg ndr{g};")
        A("  always @* begin")
        A(f"    isw{g}=1'b0; dbit{g}=1'b0; wpt{g}={WPW}'d0;")
        A(f"    case ({{el{g}, sp{g}}})")
        for (e, s, w, d, p) in ops: A(f"      {{3'd{e}, {SW}'d{s}}}: begin isw{g}=1'b{w}; dbit{g}=1'b{d}; wpt{g}={WPW}'d{p}; end")
        A("      default: ;"); A("    endcase"); A(f"    case (el{g})")
        for e in range(ne): A(f"      3'd{e}: last{g} = {SW}'d{L[e]-1};")
        A(f"      default: last{g} = {SW}'d0;"); A("    endcase")
        A(f"    case (el{g}+3'd1)")
        for e in range(1, ne): A(f"      3'd{e}: ndr{g} = 1'b{1 if dirs[e]=='dn' else 0};")
        A(f"      default: ndr{g} = 1'b0;"); A("    endcase"); A("  end")
        A(f"  wire step_end{g} = (sp{g} == last{g}); wire addr_end{g} = dr{g} ? (ad{g} == {AW}'d0) : (ad{g} == {AW}'d{D-1});")
        A(f"  wire elem_end{g} = step_end{g} & addr_end{g}; wire mem_end{g} = elem_end{g} & (el{g} == 3'd{ne-1}); wire last_mem{g} = (mi{g} == {MW}'d{ng-1}); wire [2:0] nel{g} = el{g} + 3'd1;")
        A(f"  always @(posedge clk or negedge rst_n) begin")
        A(f"    if (!rst_n) begin run{g}<=0; fin{g}<=0; fin{g}_q<=0; fin{g}_qq<=0; mi{g}<=0; el{g}<=0; sp{g}<=0; ad{g}<=0; dr{g}<=0; end")
        A(f"    else begin fin{g}_q <= fin{g}; fin{g}_qq <= fin{g}_q;")
        A(f"      if (!run{g} && !fin{g}) begin if (bist_start) begin run{g}<=1; mi{g}<=0; el{g}<=0; sp{g}<=0; ad{g}<=0; dr{g}<=0; end end")
        A(f"      else if (run{g}) begin")
        A(f"        if (!step_end{g}) sp{g} <= sp{g} + 1'b1; else begin sp{g} <= 0;")
        A(f"          if (!addr_end{g}) ad{g} <= dr{g} ? ad{g} - 1'b1 : ad{g} + 1'b1;")
        A(f"          else if (!mem_end{g}) begin el{g} <= nel{g}; dr{g} <= ndr{g}; ad{g} <= ndr{g} ? {AW}'d{D-1} : {AW}'d0; end")
        A(f"          else if (!last_mem{g}) begin mi{g} <= mi{g} + 1'b1; el{g} <= 0; dr{g} <= 0; ad{g} <= 0; end")
        A(f"          else begin run{g} <= 0; fin{g} <= 1; end")
        A("        end"); A("      end"); A("    end"); A("  end")
        A(f"  reg rq{g}, eq{g}; reg [{MW-1}:0] mq{g}; reg [{AW-1}:0] adq{g};")
        A(f"  always @(posedge clk or negedge rst_n) begin if (!rst_n) begin rq{g}<=0; eq{g}<=0; mq{g}<=0; adq{g}<=0; end else begin rq{g} <= run{g} & ~isw{g}; eq{g} <= dbit{g}; mq{g} <= mi{g}; adq{g} <= ad{g}; end end")
        fl = []
        for slot, k in enumerate(members):
            t, i = rams[k]; sel = f"(mi{g} == {MW}'d{slot}) & run{g}"
            A(f"  // RAM {k} ({'SRAM' if t=='S' else 'RF'}) collar" + (" + repair analysis" if (sr or sc) else ""))
            cn = [".clk(clk)"]
            for p in range(wp):
                en = f"({sel}) & isw{g} & (wpt{g} == {WPW}'d{p})" if wp > 1 else f"({sel}) & isw{g}"
                A(f"  wire m{k}_we{p} = run{g} ? ({en}) : f{k}_we{p};")
                A(f"  wire [{AW-1}:0] m{k}_wa{p} = run{g} ? ad{g} : f{k}_wa{p};")
                A(f"  wire [{W-1}:0] m{k}_wd{p} = run{g} ? {{{W}{{dbit{g}}}}} : f{k}_wd{p};")
                cn += [f".we{p}(m{k}_we{p})", f".wa{p}(m{k}_wa{p})", f".wd{p}(m{k}_wd{p})"]
                if t == "R": A(f"  wire [{W-1}:0] m{k}_wm{p} = run{g} ? {{{W}{{1'b1}}}} : f{k}_wm{p};"); cn.append(f".wm{p}(m{k}_wm{p})")
            for p in range(rp):
                A(f"  wire m{k}_re{p} = run{g} ? (({sel}) & ~isw{g}) : f{k}_re{p};")
                A(f"  wire [{AW-1}:0] m{k}_ra{p} = run{g} ? ad{g} : f{k}_ra{p}; wire [{W-1}:0] r{k}_{p};")
                cn += [f".re{p}(m{k}_re{p})", f".ra{p}(m{k}_ra{p})", f".rd{p}(r{k}_{p})"]
                if not (fz and sc): A(f"  assign f{k}_rd{p} = r{k}_{p};")
            A(f"  MEM_{t} xm_k{k}({', '.join(cn)});")
            mm = " | ".join(f"(r{k}_{p} ^ {{{W}{{eq{g}}}}})" for p in range(rp))
            A(f"  wire [{W-1}:0] mm{k} = {mm}; wire ev{k} = rq{g} & (mq{g} == {MW}'d{slot}) & (|mm{k}); reg fail{k};")
            A(f"  always @(posedge clk or negedge rst_n) begin if (!rst_n) fail{k} <= 1'b0; else if (ev{k}) fail{k} <= 1'b1; end")
            fl.append(f"fail{k}")
            if fz:  # fuse-register chain + BISR: declared before use by the repair registers below
                FB = sr * (AW + 1) + sc * (CW + 1); fuse_chain.append((k, FB))
                A(f"  reg [{FB-1}:0] fuse{k};")
                off = 0
                if sr:
                    A(f"  wire [{sr-1}:0] fz_rrv{k} = fuse{k}[{off+sr-1}:{off}];"); off += sr
                    for e in range(sr): A(f"  wire [{AW-1}:0] fz_rra{k}_{e} = fuse{k}[{off+AW-1}:{off}];"); off += AW
                if sc:
                    A(f"  wire [{sc-1}:0] fz_rcv{k} = fuse{k}[{off+sc-1}:{off}];"); off += sc
                    for e in range(sc): A(f"  wire [{CW-1}:0] fz_rca{k}_{e} = fuse{k}[{off+CW-1}:{off}];"); off += CW
            if sr:
                A(f"  reg [{AW-1}:0] rra{k} [0:{sr-1}]; reg [{sr-1}:0] rrv{k};")
                A(f"  wire [{sr-1}:0] bh{k}; " + " ".join(f"assign bh{k}[{e}] = rrv{k}[{e}] & (rra{k}[{e}] == adq{g});" for e in range(sr)))
                A(f"  wire newf{k} = ev{k} & ~(|bh{k});")
                A(f"  always @(posedge clk or negedge rst_n) begin if (!rst_n) begin rrv{k} <= 0; " + " ".join(f"rra{k}[{e}] <= 0;" for e in range(sr)) + (" end else if (fuse_restore) begin rrv%d <= fz_rrv%d; " % (k, k) + " ".join(f"rra{k}[{e}] <= fz_rra{k}_{e};" for e in range(sr)) + " end" if fz else " end") + " else if (newf%d) begin" % k)
                for e in range(sr):
                    pre = "if" if e == 0 else "else if"
                    cond = f"~rrv{k}[{e}]"
                    A(f"    {pre} ({cond}) begin rrv{k}[{e}] <= 1'b1; rra{k}[{e}] <= adq{g}; end")
                A("    end end")
                for e in range(sr):
                    for p in range(wp): A(f"  assign rrsel{k}[{e*(wp+rp)+p}] = rrv{k}[{e}] & (rra{k}[{e}] == f{k}_wa{p});")
                    for p in range(rp): A(f"  assign rrsel{k}[{e*(wp+rp)+wp+p}] = rrv{k}[{e}] & (rra{k}[{e}] == f{k}_ra{p});")
            if sc:
                A(f"  reg [{CW-1}:0] rca{k} [0:{sc-1}]; reg [{sc-1}:0] rcv{k}; reg [{CW-1}:0] fb{k};")
                A(f"  integer ii{k}; always @* begin fb{k} = 0; for (ii{k}={W-1}; ii{k}>=0; ii{k}=ii{k}-1) if (mm{k}[ii{k}]) fb{k} = ii{k}; end")
                A(f"  wire [{sc-1}:0] ch{k}; " + " ".join(f"assign ch{k}[{e}] = rcv{k}[{e}] & (rca{k}[{e}] == fb{k});" for e in range(sc)))
                A(f"  wire newc{k} = ev{k} & ~(|ch{k});")
                A(f"  always @(posedge clk or negedge rst_n) begin if (!rst_n) begin rcv{k} <= 0; " + " ".join(f"rca{k}[{e}] <= 0;" for e in range(sc)) + (f" end else if (fuse_restore) begin rcv{k} <= fz_rcv{k}; " + " ".join(f"rca{k}[{e}] <= fz_rca{k}_{e};" for e in range(sc)) + " end" if fz else " end") + f" else if (newc{k}) begin")
                for e in range(sc):
                    pre = "if" if e == 0 else "else if"
                    A(f"    {pre} (~rcv{k}[{e}]) begin rcv{k}[{e}] <= 1'b1; rca{k}[{e}] <= fb{k}; end")
                A("    end end")
                for e in range(sc):
                    for b in range(W): A(f"  assign rcsel{k}[{e*W+b}] = rcv{k}[{e}] & (rca{k}[{e}] == {CW}'d{b});")
                if fz:
                    for p in range(rp):
                        for b in range(W):
                            expr = f"r{k}_{p}[{b}]"
                            for e in range(sc): expr = f"(rcsel{k}[{e*W+b}] ? f{k}_sp{p}[{e}] : {expr})"
                            A(f"  assign f{k}_rd{p}[{b}] = {expr};")
        done_bits.append(f"fin{g}_qq"); fail_bits += fl
    if n_rom:
        MR = clog2(max(n_rom, 2))
        A(f"  // ---------------- ROM controller: {n_rom} ROMs, MISR signature test ----------------")
        A(f"  reg rrun, rfin, rfin_q, rfin_qq; reg [{MR-1}:0] rmi; reg [{AW-1}:0] rad; reg rst1; reg rlast_q, rv_q; reg [{MR-1}:0] rmq;")
        A(f"  wire raddr_end = (rad == {AW}'d{D-1}); wire rlast_mem = (rmi == {MR}'d{n_rom-1});")
        A("  always @(posedge clk or negedge rst_n) begin")
        A(f"    if (!rst_n) begin rrun<=0; rfin<=0; rfin_q<=0; rfin_qq<=0; rmi<=0; rad<=0; rv_q<=0; rlast_q<=0; rmq<=0; end")
        A(f"    else begin rfin_q <= rfin; rfin_qq <= rfin_q; rv_q <= rrun; rlast_q <= rrun & raddr_end; rmq <= rmi;")
        A(f"      if (!rrun && !rfin) begin if (bist_start) begin rrun<=1; rmi<=0; rad<=0; end end")
        A(f"      else if (rrun) begin if (!raddr_end) rad <= rad + 1'b1; else begin rad <= 0; if (!rlast_mem) rmi <= rmi + 1'b1; else begin rrun <= 0; rfin <= 1; end end end")
        A("    end end")
        for r in range(n_rom):
            A(f"  wire mo{r}_re = rrun ? (rmi == {MR}'d{r}) : o{r}_re; wire [{AW-1}:0] mo{r}_ra = rrun ? rad : o{r}_ra; wire [{W-1}:0] ro{r};")
            A(f"  MEM_O xo{r}(.clk(clk), .re0(mo{r}_re), .ra0(mo{r}_ra), .rd0(ro{r})); assign o{r}_rd = ro{r};")
            A(f"  reg [{W-1}:0] misr{r}; reg ofail{r}; wire first{r} = (rad == 0);")
            A(f"  wire [{W-1}:0] mnext{r} = {{misr{r}[{W-2}:0], misr{r}[{W-1}] ^ misr{r}[0]}} ^ ro{r};" if W > 1 else f"  wire [0:0] mnext{r} = misr{r} ^ ro{r};")
            A(f"  always @(posedge clk or negedge rst_n) begin if (!rst_n) begin misr{r} <= 0; ofail{r} <= 0; end")
            A(f"    else if (rv_q && rmq == {MR}'d{r}) begin misr{r} <= rlast_q ? {W}'d0 : mnext{r}; if (rlast_q && (mnext{r} != o{r}_sig)) ofail{r} <= 1'b1; end end")
            fail_bits.append(f"ofail{r}")
        done_bits.append("rfin_qq")
    if fz:
        tot = sum(fb for _, fb in fuse_chain); CB = clog2(tot + 1)
        A(f"  // fuse controller: {len(fuse_chain)} repairable RAMs, {tot} fuse bits in one chain")
        A(f"  reg [{CB-1}:0] fcnt; assign fuse_busy = (fcnt != {CB}'d0);")
        A(f"  always @(posedge clk or negedge rst_n) begin if (!rst_n) fcnt <= 0; else if (fuse_shift & ~fuse_busy) fcnt <= {CB}'d{tot}; else if (fuse_busy) fcnt <= fcnt - 1'b1; end")
        prev = "fuse_si"
        for k, fb in fuse_chain:
            ld = []
            if sr: ld += [f"rrv{k}"] + [f"rra{k}[{e}]" for e in range(sr)]
            if sc: ld += [f"rcv{k}"] + [f"rca{k}[{e}]" for e in range(sc)]
            A(f"  always @(posedge clk or negedge rst_n) begin if (!rst_n) fuse{k} <= 0; else if (fuse_load) fuse{k} <= {{{', '.join(reversed(ld))}}}; else if (fuse_busy) fuse{k} <= {{fuse{k}[{fb-2}:0], {prev}}}; end")
            prev = f"fuse{k}[{fb-1}]"
        A(f"  assign fuse_so = {prev};")
    A(f"  assign bist_done = {' & '.join(done_bits)};"); A(f"  assign bist_fail = {' | '.join(fail_bits)};" if len(fail_bits) <= 64 else f"  wire [{len(fail_bits)-1}:0] failv = {{{', '.join(fail_bits)}}}; assign bist_fail = |failv;"); A("endmodule")  # flat OR for very large designs (parser recursion depth)
    src = "\n".join(v) + "\n"
    return (src, decl) if want_ports else src

def sim_models(c):
    wp, rp, W, D = c["wp"], c["rp"], c["W"], c["D"]; AW = clog2(D); s = []; A = s.append
    for t in "SRO":
        pl = ["clk"]
        if t in "SR":
            for p in range(wp): pl += [f"we{p}", f"wa{p}", f"wd{p}"] + ([f"wm{p}"] if t == "R" else [])
            for p in range(rp): pl += [f"re{p}", f"ra{p}", f"rd{p}"]
        else: pl += ["re0", "ra0", "rd0"]
        A("module MEM_%s(%s);" % (t, ", ".join(pl))); A("  input clk;")
        if t in "SR":
            for p in range(wp):
                A(f"  input we{p}; input [{AW-1}:0] wa{p}; input [{W-1}:0] wd{p};")
                if t == "R": A(f"  input [{W-1}:0] wm{p};")
            for p in range(rp): A(f"  input re{p}; input [{AW-1}:0] ra{p}; output reg [{W-1}:0] rd{p};")
            A(f"  reg [{W-1}:0] mem [0:{D-1}]; always @(posedge clk) begin")
            for p in range(wp):
                A(f"    if (we{p}) mem[wa{p}] <= " + (f"(mem[wa{p}] & ~wm{p}) | (wd{p} & wm{p});" if t == "R" else f"wd{p};"))
            for p in range(rp):
                A("`ifdef FAULT"); A(f"    if (re{p}) rd{p} <= mem[ra{p}] ^ ((ra{p}=={AW}'d3) ? {W}'d1 : {W}'d0);"); A("`else"); A(f"    if (re{p}) rd{p} <= mem[ra{p}];"); A("`endif")
            A("  end")
        else:
            A(f"  input re0; input [{AW-1}:0] ra0; output reg [{W-1}:0] rd0; always @(posedge clk) if (re0) rd0 <= ra0 * {W}'d37 + {W}'d5;")
        A("endmodule")
    return "\n".join(s) + "\n"

def gen_testbench(c, top="mbist_top"):
    rtl, decl = gen_verilog(c, top=top, blackbox=False, want_ports=True)
    tb = ["`timescale 1ns/1ps", "module tb;", "  reg clk=0, rst_n=0, bist_start=0; wire bist_done, bist_fail;"]
    cn = [".clk(clk)", ".rst_n(rst_n)", ".bist_start(bist_start)", ".bist_done(bist_done)", ".bist_fail(bist_fail)"]
    for d in decl[3:]:
        m = re.match(r"(input|output)\s*(\[(\d+):0\])?\s*(\w+);", d); kind, _, hi, name = m.groups(); w = int(hi) + 1 if hi else 1
        val = 0
        if kind == "input" and name.endswith("_sig"):
            mask = (1 << w) - 1; m = 0
            for a_ in range(c["D"]):
                data = (a_ * 37 + 5) & mask
                m = ((((m << 1) & mask) | (((m >> (w - 1)) ^ m) & 1)) ^ data) if w > 1 else (m ^ data)
            val = m
        tb.append(f"  wire {'[%d:0] ' % (w-1) if hi else ''}{name}" + (f" = {w}'d{val};" if kind == "input" else ";")); cn.append(f".{name}({name})")
    tb += [f"  {top} dut({', '.join(cn)});", "  always #5 clk = ~clk;", "  integer cyc;", "  initial begin",
           "    #22 rst_n = 1; @(posedge clk); #1 bist_start = 1; @(posedge clk); #1 bist_start = 0; cyc = 1;",
           "    while (!bist_done && cyc < 50000000) begin @(posedge clk); cyc = cyc + 1; end",
           '    $display("RESULT cycles=%0d fail=%0d", cyc, bist_fail); $finish;', "  end", "endmodule"]
    return rtl + sim_models(c) + "\n".join(tb) + "\n"
