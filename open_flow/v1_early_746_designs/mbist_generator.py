"""
mbist_generator.py -- parametric open-source MBIST generator (March C-) used for the
open-flow replication study.  Pure Python -> Verilog text.

Design under test = a set of memories (black boxes, as in an industrial flow where
memories are hard macros), plus the MBIST logic that is inserted around them:

  * G controllers (= clock domains / parallel test groups).  Memories are assigned
    round-robin to controllers; memories inside one controller are tested one after
    another, controllers run in parallel.
  * each controller: element/step/address/memory-index sequencer for March C-
        w0 ; (r0,w1) ; (r1,w0) ; down(r0,w1) ; down(r1,w0) ; down(r0)
    a write micro-op is repeated once per write port (wp) so every write port is
    exercised; read micro-ops compare on all read ports (rp) in the same cycle.
  * each memory: BIST/functional collar (muxes on address, data, write/read enable,
    and for register files a write-mask), per-read-port comparator and sticky fail flag.

Parameters of one design (all memories share depth/width/ports, as in a swept design):
    n_sram, n_rf   tested memories by type
    n_excl         extra memories excluded from MBIST (functional only)
    G              number of controllers
    D, W           depth (words), width (bits)
    wp, rp         write / read ports per memory
"""
import math, re

def clog2(x):
    return max(1, math.ceil(math.log2(x)))

def schedule(wp):
    """Expanded micro-op list for one address: [(elem, step, is_write, dbit, wport)]"""
    elems = [("up", [("W", 0)]),
             ("up", [("R", 0), ("W", 1)]),
             ("up", [("R", 1), ("W", 0)]),
             ("dn", [("R", 0), ("W", 1)]),
             ("dn", [("R", 1), ("W", 0)]),
             ("dn", [("R", 0)])]
    out = []
    for e, (_, ops) in enumerate(elems):
        s = 0
        for kind, d in ops:
            if kind == "W":
                for p in range(wp):
                    out.append((e, s, 1, d, p)); s += 1
            else:
                out.append((e, s, 0, d, 0)); s += 1
    return elems, out

def cycles_formula(n_inc, G, D, wp, c_mem=None, c_end=None):
    """Closed-form test cycles; constants are calibrated against RTL simulation."""
    per_word = 5 * wp + 5
    n_max = math.ceil(n_inc / G)
    return n_max * (D * per_word + c_mem) + c_end

def gen_verilog(n_sram, n_rf, n_excl, G, D, W, wp, rp, top="mbist_top", blackbox=True, want_ports=False):
    inc = n_sram + n_rf
    assert inc >= 1 and 1 <= G <= inc
    AW = clog2(D)
    mems = [("S", i) for i in range(n_sram)] + [("R", i) for i in range(n_rf)]
    groups = [[] for _ in range(G)]
    for k, m in enumerate(mems):                       # round-robin assignment
        groups[k % G].append(k)
    elems, ops = schedule(wp)
    L = {e: sum(1 for o in ops if o[0] == e) for e in range(6)}
    SW = max(1, clog2(max(L.values())))
    v = []
    A = v.append

    # ---- black-box memory models (one per type) --------------------------------------------
    for t in (("S", "R") if blackbox else ()):
        ports = ["clk"]
        for p in range(wp):
            ports += [f"we{p}", f"wa{p}", f"wd{p}"] + ([f"wm{p}"] if t == "R" else [])
        for p in range(rp):
            ports += [f"re{p}", f"ra{p}", f"rd{p}"]
        A("(* blackbox *) module MEM_%s(%s);" % (t, ", ".join(ports)))
        A("  input clk;")
        for p in range(wp):
            A(f"  input we{p}; input [{AW-1}:0] wa{p}; input [{W-1}:0] wd{p};")
            if t == "R": A(f"  input [{W-1}:0] wm{p};")
        for p in range(rp):
            A(f"  input re{p}; input [{AW-1}:0] ra{p}; output [{W-1}:0] rd{p};")
        A("endmodule")

    # ---- top ------------------------------------------------------------------------------
    plist = ["clk", "rst_n", "bist_start", "bist_done", "bist_fail"]
    decl = ["input clk, rst_n, bist_start;", "output bist_done;", "output bist_fail;"]
    for k, (t, i) in enumerate(mems):
        for p in range(wp):
            plist += [f"f{k}_we{p}", f"f{k}_wa{p}", f"f{k}_wd{p}"]
            decl += [f"input f{k}_we{p};", f"input [{AW-1}:0] f{k}_wa{p};", f"input [{W-1}:0] f{k}_wd{p};"]
            if t == "R":
                plist.append(f"f{k}_wm{p}"); decl.append(f"input [{W-1}:0] f{k}_wm{p};")
        for p in range(rp):
            plist += [f"f{k}_re{p}", f"f{k}_ra{p}", f"f{k}_rd{p}"]
            decl += [f"input f{k}_re{p};", f"input [{AW-1}:0] f{k}_ra{p};", f"output [{W-1}:0] f{k}_rd{p};"]
    for e in range(n_excl):                                # excluded memories: functional only
        ek = inc + e
        for p in range(wp):
            plist += [f"x{e}_we{p}", f"x{e}_wa{p}", f"x{e}_wd{p}"]
            decl += [f"input x{e}_we{p};", f"input [{AW-1}:0] x{e}_wa{p};", f"input [{W-1}:0] x{e}_wd{p};"]
        for p in range(rp):
            plist += [f"x{e}_re{p}", f"x{e}_ra{p}", f"x{e}_rd{p}"]
            decl += [f"input x{e}_re{p};", f"input [{AW-1}:0] x{e}_ra{p};", f"output [{W-1}:0] x{e}_rd{p};"]
    A(f"module {top}({', '.join(plist)});")
    for d in decl: A("  " + d)

    # excluded memories: direct functional hookup (no MBIST logic)
    for e in range(n_excl):
        conns = [".clk(clk)"]
        for p in range(wp):
            conns += [f".we{p}(x{e}_we{p})", f".wa{p}(x{e}_wa{p})", f".wd{p}(x{e}_wd{p})", f".wm{p}({{{W}{{1'b1}}}})"]
        for p in range(rp):
            conns += [f".re{p}(x{e}_re{p})", f".ra{p}(x{e}_ra{p})", f".rd{p}(x{e}_rd{p})"]
        A(f"  MEM_R xm{e}({', '.join(conns)});")

    done_bits, fail_bits = [], []
    for g, members in enumerate(groups):
        ng = len(members)
        MW = clog2(max(ng, 2))
        A(f"  // ---------------- controller {g}: {ng} memories ----------------")
        A(f"  reg run{g}, fin{g}, fin{g}_q, fin{g}_qq;")
        A(f"  reg [{MW-1}:0] mi{g};")
        A(f"  reg [2:0] el{g};")
        A(f"  reg [{SW-1}:0] sp{g};")
        A(f"  reg [{AW-1}:0] ad{g};")
        A(f"  reg dr{g};")
        # decode micro-op
        A(f"  reg isw{g}, dbit{g}, wpt{g}; reg [{SW-1}:0] last{g};")
        A(f"  always @* begin")
        A(f"    isw{g}=1'b0; dbit{g}=1'b0; wpt{g}=1'b0;")
        A(f"    case ({{el{g}, sp{g}}})")
        for (e, s, w, d, p) in ops:
            A(f"      {{3'd{e}, {SW}'d{s}}}: begin isw{g}=1'b{w}; dbit{g}=1'b{d}; wpt{g}=1'b{p}; end")
        A(f"      default: ;")
        A(f"    endcase")
        A(f"    case (el{g})")
        for e in range(6):
            A(f"      3'd{e}: last{g} = {SW}'d{L[e]-1};")
        A(f"      default: last{g} = {SW}'d0;")
        A(f"    endcase")
        A(f"  end")
        A(f"  wire step_end{g} = (sp{g} == last{g});")
        A(f"  wire addr_end{g} = dr{g} ? (ad{g} == {AW}'d0) : (ad{g} == {AW}'d{D-1});")
        A(f"  wire elem_end{g} = step_end{g} & addr_end{g};")
        A(f"  wire mem_end{g} = elem_end{g} & (el{g} == 3'd5);")
        A(f"  wire last_mem{g} = (mi{g} == {MW}'d{ng-1});")
        A(f"  wire [2:0] nel{g} = el{g} + 3'd1;")
        A(f"  wire ndr{g} = (nel{g} >= 3'd3);")
        A(f"  always @(posedge clk or negedge rst_n) begin")
        A(f"    if (!rst_n) begin run{g}<=0; fin{g}<=0; fin{g}_q<=0; fin{g}_qq<=0; mi{g}<=0; el{g}<=0; sp{g}<=0; ad{g}<=0; dr{g}<=0; end")
        A(f"    else begin")
        A(f"      fin{g}_q <= fin{g}; fin{g}_qq <= fin{g}_q;")
        A(f"      if (!run{g} && !fin{g}) begin if (bist_start) begin run{g}<=1; mi{g}<=0; el{g}<=0; sp{g}<=0; ad{g}<=0; dr{g}<=0; end end")
        A(f"      else if (run{g}) begin")
        A(f"        if (!step_end{g}) sp{g} <= sp{g} + 1'b1;")
        A(f"        else begin")
        A(f"          sp{g} <= 0;")
        A(f"          if (!addr_end{g}) ad{g} <= dr{g} ? ad{g} - 1'b1 : ad{g} + 1'b1;")
        A(f"          else if (!mem_end{g}) begin el{g} <= nel{g}; dr{g} <= ndr{g}; ad{g} <= ndr{g} ? {AW}'d{D-1} : {AW}'d0; end")
        A(f"          else if (!last_mem{g}) begin mi{g} <= mi{g} + 1'b1; el{g} <= 0; dr{g} <= 0; ad{g} <= 0; end")
        A(f"          else begin run{g} <= 0; fin{g} <= 1; end")
        A(f"        end")
        A(f"      end")
        A(f"    end")
        A(f"  end")
        # registered read qualifiers (sync memories: data valid one cycle after issue)
        A(f"  reg rq{g}, eq{g}; reg [{MW-1}:0] mq{g};")
        A(f"  always @(posedge clk or negedge rst_n) begin")
        A(f"    if (!rst_n) begin rq{g}<=0; eq{g}<=0; mq{g}<=0; end")
        A(f"    else begin rq{g} <= run{g} & ~isw{g}; eq{g} <= dbit{g}; mq{g} <= mi{g}; end")
        A(f"  end")
        fl = []
        for slot, k in enumerate(members):
            t, i = mems[k]
            A(f"  // memory {k} ({'SRAM' if t=='S' else 'RF'}) collar")
            sel = f"(mi{g} == {MW}'d{slot}) & run{g}"
            conns = [".clk(clk)"]
            for p in range(wp):
                en = f"({sel}) & isw{g} & (wpt{g} == 1'b{p})" if wp > 1 else f"({sel}) & isw{g}"
                A(f"  wire b{k}_we{p} = {en};")
                A(f"  wire m{k}_we{p} = run{g} ? b{k}_we{p} : f{k}_we{p};")
                A(f"  wire [{AW-1}:0] m{k}_wa{p} = run{g} ? ad{g} : f{k}_wa{p};")
                A(f"  wire [{W-1}:0] m{k}_wd{p} = run{g} ? {{{W}{{dbit{g}}}}} : f{k}_wd{p};")
                conns += [f".we{p}(m{k}_we{p})", f".wa{p}(m{k}_wa{p})", f".wd{p}(m{k}_wd{p})"]
                if t == "R":
                    A(f"  wire [{W-1}:0] m{k}_wm{p} = run{g} ? {{{W}{{1'b1}}}} : f{k}_wm{p};")
                    conns.append(f".wm{p}(m{k}_wm{p})")
            for p in range(rp):
                A(f"  wire m{k}_re{p} = run{g} ? (({sel}) & ~isw{g}) : f{k}_re{p};")
                A(f"  wire [{AW-1}:0] m{k}_ra{p} = run{g} ? ad{g} : f{k}_ra{p};")
                A(f"  wire [{W-1}:0] r{k}_{p};")
                conns += [f".re{p}(m{k}_re{p})", f".ra{p}(m{k}_ra{p})", f".rd{p}(r{k}_{p})"]
                A(f"  assign f{k}_rd{p} = r{k}_{p};")
            A(f"  MEM_{t} xm_k{k}({', '.join(conns)});")
            A(f"  reg fail{k};")
            cmp = " | ".join(f"(r{k}_{p} != {{{W}{{eq{g}}}}})" for p in range(rp))
            A(f"  always @(posedge clk or negedge rst_n) begin")
            A(f"    if (!rst_n) fail{k} <= 1'b0;")
            A(f"    else if (rq{g} && mq{g} == {MW}'d{slot} && ({cmp})) fail{k} <= 1'b1;")
            A(f"  end")
            fl.append(f"fail{k}")
        done_bits.append(f"fin{g}_qq")
        fail_bits += fl
    A(f"  assign bist_done = {' & '.join(done_bits)};")
    A(f"  assign bist_fail = {' | '.join(fail_bits)};")
    A("endmodule")
    if want_ports:
        return "\n".join(v) + "\n", decl
    return "\n".join(v) + "\n"


def sim_models(n_sram, n_rf, D, W, wp, rp):
    """Behavioural synchronous memories for RTL simulation (`ifdef FAULT: bit-flip on address 3)."""
    AW = clog2(D)
    s = []
    A = s.append
    for t in ("S", "R"):
        ports = ["clk"]
        for p in range(wp):
            ports += [f"we{p}", f"wa{p}", f"wd{p}"] + ([f"wm{p}"] if t == "R" else [])
        for p in range(rp):
            ports += [f"re{p}", f"ra{p}", f"rd{p}"]
        A("module MEM_%s(%s);" % (t, ", ".join(ports)))
        A("  input clk;")
        for p in range(wp):
            A(f"  input we{p}; input [{AW-1}:0] wa{p}; input [{W-1}:0] wd{p};")
            if t == "R": A(f"  input [{W-1}:0] wm{p};")
        for p in range(rp):
            A(f"  input re{p}; input [{AW-1}:0] ra{p}; output reg [{W-1}:0] rd{p};")
        A(f"  reg [{W-1}:0] mem [0:{D-1}];")
        A(f"  always @(posedge clk) begin")
        for p in range(wp):
            if t == "R":
                A(f"    if (we{p}) mem[wa{p}] <= (mem[wa{p}] & ~wm{p}) | (wd{p} & wm{p});")
            else:
                A(f"    if (we{p}) mem[wa{p}] <= wd{p};")
        for p in range(rp):
            A("`ifdef FAULT")
            A(f"    if (re{p}) rd{p} <= mem[ra{p}] ^ ((ra{p}=={AW}'d3) ? {W}'d1 : {W}'d0);")
            A("`else")
            A(f"    if (re{p}) rd{p} <= mem[ra{p}];")
            A("`endif")
        A(f"  end")
        A("endmodule")
    return "\n".join(s) + "\n"


def gen_testbench(n_sram, n_rf, n_excl, G, D, W, wp, rp, top="mbist_top"):
    rtl, decl = gen_verilog(n_sram, n_rf, n_excl, G, D, W, wp, rp, top=top, blackbox=False, want_ports=True)
    tb = []
    A = tb.append
    A("`timescale 1ns/1ps")
    A("module tb;")
    A("  reg clk=0, rst_n=0, bist_start=0; wire bist_done, bist_fail;")
    conns = [".clk(clk)", ".rst_n(rst_n)", ".bist_start(bist_start)", ".bist_done(bist_done)", ".bist_fail(bist_fail)"]
    for d in decl[3:]:
        m = re.match(r"(input|output)\s*(\[(\d+):0\])?\s*(\w+);", d)
        kind, _, hi, name = m.groups()
        w = int(hi) + 1 if hi else 1
        if kind == "input":
            A(f"  wire {'[%d:0] ' % (w-1) if hi else ''}{name} = {w}'d0;")
            conns.append(f".{name}({name})")
        else:
            A(f"  wire {'[%d:0] ' % (w-1) if hi else ''}{name};")
            conns.append(f".{name}({name})")
    A(f"  {top} dut({', '.join(conns)});")
    A("  always #5 clk = ~clk;")
    A("  integer cyc;")
    A("  initial begin")
    A("    #22 rst_n = 1; @(posedge clk); #1 bist_start = 1; @(posedge clk); #1 bist_start = 0; cyc = 1;")
    A("    while (!bist_done && cyc < 50000000) begin @(posedge clk); cyc = cyc + 1; end")
    A("    $display(\"RESULT cycles=%0d fail=%0d\", cyc, bist_fail); $finish;")
    A("  end")
    A("endmodule")
    return rtl + sim_models(n_sram, n_rf, D, W, wp, rp) + "\n".join(tb) + "\n"
