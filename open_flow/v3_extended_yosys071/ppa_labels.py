"""Power and timing labels for the open flow (NanGate45): synthesize with Yosys 0.71, then read the mapped netlist.

leakage : sum of cell_leakage_power of all mapped cells (Liberty units, nW for NanGate45).
delay   : critical-path delay of the MBIST logic (ps) by static timing analysis on the Liberty NLDM tables:
          start points are primary inputs (arrival 0, slew 10 ps) and flip-flop outputs (clock-to-Q arc);
          end points are flip-flop data inputs (plus setup) and primary outputs; each arc uses the larger of the
          rise and fall delays at the propagated input slew and the output load (sum of the fan-out pin
          capacitances; no wire load). This is a logic-level estimate, not signoff timing.
usage: from ppa_labels import synth_ppa; synth_ppa(verilog_source) -> dict(area, leakage, delay, cells, ffs)"""
import json, os, re, subprocess, tempfile, shutil, math
from functools import lru_cache
HERE = os.path.dirname(os.path.abspath(__file__)); LIB = os.path.join(HERE, 'lib', 'nangate45.lib')
SLEW0 = 0.01   # input and clock slew (ns, the time unit of the NanGate45 library)
YOSYS = os.environ.get('YOSYS', shutil.which('yowasp-yosys') or 'yowasp-yosys')


def _blocks(text, kind):
    """Yield (name, body) for every 'kind (name) { ... }' group at the current nesting level."""
    for m in re.finditer(r'\b%s\s*\(\s*"?([^")]*)"?\s*\)\s*\{' % kind, text):
        i, depth = m.end(), 1
        while depth:
            c = text[i]
            depth += (c == '{') - (c == '}'); i += 1
        yield m.group(1), text[m.end():i - 1]


def _table(body, name):
    m = re.search(r'\b%s\s*\([^)]*\)\s*\{(.*?)\}' % name, body, re.S)
    if not m: return None
    b = m.group(1)
    def nums(key):
        mm = re.search(key + r'\s*\(\s*"([^"]*)"', b)
        return [float(x) for x in mm.group(1).split(',')] if mm else None
    i1, i2 = nums('index_1'), nums('index_2')
    vals = [[float(x) for x in row.split(',')] for row in re.findall(r'"([^"]*)"', re.search(r'values\s*\((.*?)\)\s*;', b, re.S).group(1))]
    return (i1, i2, vals)


def _interp(tab, slew, load):
    i1, i2, v = tab
    if i2 is None: i2, v = [0.0], [[r[0]] for r in v] if len(v) > 1 else [v[0]]
    def seg(ax, x):
        if len(ax) == 1: return 0, 0, 0.0
        k = max(0, min(len(ax) - 2, sum(1 for a in ax if a <= x) - 1))
        t = (x - ax[k]) / (ax[k + 1] - ax[k]); return k, k + 1, t
    a0, a1, ta = seg(i1, slew); b0, b1, tb = seg(i2, load)
    g = lambda a, b: v[a][b] if len(v) > a and len(v[a]) > b else v[a][0]
    return (1 - ta) * ((1 - tb) * g(a0, b0) + tb * g(a0, b1)) + ta * ((1 - tb) * g(a1, b0) + tb * g(a1, b1))


CMAX = 20.0   # fF: loads above this are driven through an ideal fan-out-of-four buffer tree


def _buf(L):
    if '__buf__' not in L:
        cand = [n for n in L if not n.startswith('__') and re.search(r'(^|_)buf_?x?4$', n, re.I)]
        L['__buf__'] = sorted(cand, key=len)[0]
    return L['__buf__']


def _arc(L, a, slew, load):
    """Delay and output slew of a timing arc. A load above CMAX is split by an ideal tree of BUF_X4 cells with
    fan-out four (the buffering that placement-aware optimization would insert)."""
    def raw(a, s, c):
        d = max(_interp(a['rise'], s, c), _interp(a['fall'], s, c))
        t = max(_interp(a['rtr'], s, c), _interp(a['ftr'], s, c)) if a['rtr'] else SLEW0
        return d, t
    cmax = CMAX / L['__units__']['ff']   # CMAX is given in fF; library loads may be in pF
    if load <= cmax: return raw(a, slew, load)
    bn = _buf(L); buf = L[bn]; pin_in = [p for p, v in buf['pins'].items() if v['dir'] == 'input'][0]
    pin_out = [p for p, v in buf['pins'].items() if v['dir'] == 'output'][0]
    cin = buf['pins'][pin_in]['cap']; ba = [x for x in buf['pins'][pin_out]['arcs'] if x['rise']][0]
    d, t = raw(a, slew, 4 * cin); levels = max(1, math.ceil(math.log(load / cmax, 4)))
    for k in range(levels):
        c = 4 * cin if k < levels - 1 else min(load / 4 ** k, cmax)
        dd, t = raw(ba, t, c); d += dd
    return d, t


def _units(t):
    tu = re.search(r'time_unit\s*:\s*"?1(ns|ps)"?', t); cu = re.search(r'capacitive_load_unit\s*\(\s*1\s*,\s*(ff|pf)\s*\)', t, re.I)
    lu = re.search(r'leakage_power_unit\s*:\s*"?1(pW|nW|uW|mW)"?', t)
    return dict(ns=1.0 if not tu or tu.group(1) == 'ns' else 1e-3, ff=1.0 if not cu or cu.group(1).lower() == 'ff' else 1000.0,
                nw={'pW': 1e-3, 'nW': 1.0, 'uW': 1e3, 'mW': 1e6}[lu.group(1)] if lu else 1.0)


@lru_cache(maxsize=8)
def liberty(path=LIB):
    t = re.sub(r'/\*.*?\*/', '', open(path).read(), flags=re.S).replace('\\\n', '')
    U = _units(t)
    cells = {'__units__': U}
    for name, body in _blocks(t, 'cell'):
        lk = re.search(r'cell_leakage_power\s*:\s*"?([0-9.eE+-]+)', body)
        if lk: leak = float(lk.group(1))
        else:   # state-dependent leakage only: mean over states
            vals = [float(v) for v in re.findall(r'leakage_power\s*\(\s*\)\s*\{[^{}]*?value\s*:\s*"?([0-9.eE+-]+)', body)]
            leak = sum(vals) / len(vals) if vals else 0.0
        am = re.search(r'\barea\s*:\s*"?([0-9.eE+-]+)', body)
        if not am: continue
        c = dict(area=float(am.group(1)), leak=leak * U['nw'],
                 seq='ff' in body.split('pin', 1)[0] or bool(re.search(r'\bff\s*\(', body)), pins={})
        for pn, pb in _blocks(body, 'pin'):
            dm = re.search(r'direction\s*:\s*"?(\w+)', pb)
            if not dm: continue
            d = dm.group(1)
            cap = float((re.search(r'\bcapacitance\s*:\s*([0-9.eE+-]+)', pb) or [0, 0])[1])
            arcs = []
            for _, tb in _blocks(pb, 'timing'):
                rp = re.search(r'related_pin\s*:\s*"?([\w]+)"?', tb); tt = re.search(r'timing_type\s*:\s*"?([\w]+)"?', tb)
                arcs.append(dict(rel=rp.group(1) if rp else None, type=tt.group(1) if tt else 'combinational',
                                 rise=_table(tb, 'cell_rise'), fall=_table(tb, 'cell_fall'), rtr=_table(tb, 'rise_transition'),
                                 ftr=_table(tb, 'fall_transition'), setup=_table(tb, 'rise_constraint')))
            c['pins'][pn] = dict(dir=d, cap=cap, arcs=arcs)
        cells[name] = c
    return cells


def sta(netlist_json, lib=LIB):
    L = liberty(lib); mods = netlist_json['modules']; mod = mods.get('mbist_top') or max(mods.values(), key=lambda m: len(m.get('cells', {})))
    allc = mod['cells']; load = {}; drivers = {}
    # black-boxed memories are timing boundaries: their outputs start paths (arrival 0), their inputs end them
    bb = {cn: c for cn, c in allc.items() if c['type'] not in L or c['type'].startswith('__')}
    cells = {cn: c for cn, c in allc.items() if c['type'] in L and not c['type'].startswith('__')}
    bb_starts = [b for c in bb.values() for p, bits in c['connections'].items() if c.get('port_directions', {}).get(p) == 'output' for b in bits if not isinstance(b, str)]
    bb_ends = [b for c in bb.values() for p, bits in c['connections'].items() if c.get('port_directions', {}).get(p) == 'input' for b in bits if not isinstance(b, str)]
    for cn, c in cells.items():
        lc = L[c['type']]
        for p, bits in c['connections'].items():
            for b in bits:
                if isinstance(b, str): continue
                if lc['pins'][p]['dir'] == 'input': load[b] = load.get(b, 0.0) + lc['pins'][p]['cap']
                else: drivers[b] = (cn, p)
    arr, slew = {}, {}
    for pn, p in mod['ports'].items():
        if p['direction'] == 'input':
            for b in p['bits']:
                if not isinstance(b, str): arr[b], slew[b] = 0.0, SLEW0
    for b in bb_starts: arr[b], slew[b] = 0.0, SLEW0
    seqcells = [cn for cn, c in cells.items() if any(a['type'].startswith(('rising', 'falling')) for p in L[c['type']]['pins'].values() for a in p['arcs'])]
    for cn in seqcells:   # clock-to-Q
        c = cells[cn]; lc = L[c['type']]
        for p, bits in c['connections'].items():
            if lc['pins'][p]['dir'] != 'output': continue
            for b in bits:
                if isinstance(b, str): continue
                ld = load.get(b, 0.0); d = s = 0.0
                for a in lc['pins'][p]['arcs']:
                    if a['type'].startswith(('rising', 'falling')) and a['rise']:
                        dd, ss = _arc(L, a, SLEW0, ld); d = max(d, dd); s = max(s, ss)
                arr[b], slew[b] = d, s
    comb = [cn for cn in cells if cn not in set(seqcells)]
    # topological propagation through combinational cells
    pending = {cn: [b for p, bits in cells[cn]['connections'].items() if L[cells[cn]['type']]['pins'][p]['dir'] == 'input' for b in bits if not isinstance(b, str)] for cn in comb}
    fanout = {}
    for cn, ins in pending.items():
        for b in ins: fanout.setdefault(b, []).append(cn)
    need = {cn: sum(1 for b in set(ins) if b not in arr) for cn, ins in pending.items()}
    ready = [cn for cn, k in need.items() if k == 0]
    while ready:
        cn = ready.pop(); c = cells[cn]; lc = L[c['type']]
        for p, bits in c['connections'].items():
            if lc['pins'][p]['dir'] != 'output': continue
            for b in bits:
                if isinstance(b, str): continue
                ld = load.get(b, 0.0); best = (0.0, SLEW0)
                for a in lc['pins'][p]['arcs']:
                    if a['type'] != 'combinational' or not a['rise']: continue
                    ib = c['connections'].get(a['rel'], [])
                    for x in ib:
                        if isinstance(x, str) or x not in arr: continue
                        d, s = _arc(L, a, slew[x], ld)
                        if arr[x] + d > best[0]: best = (arr[x] + d, s)
                first = b not in arr
                arr[b], slew[b] = best
                if first:
                    for nx in fanout.get(b, []):
                        need[nx] -= 1
                        if need[nx] == 0: ready.append(nx)
    crit = 0.0
    for cn in seqcells:   # data inputs + setup
        c = cells[cn]; lc = L[c['type']]
        for p, bits in c['connections'].items():
            pin = lc['pins'][p]
            if pin['dir'] != 'input': continue
            su = max([_interp(a['setup'], slew.get(bits[0], SLEW0), SLEW0) for a in pin['arcs'] if a['type'].startswith('setup') and a['setup']] or [0.0])
            for b in bits:
                if not isinstance(b, str) and b in arr: crit = max(crit, arr[b] + su)
    for b in bb_ends:
        if b in arr: crit = max(crit, arr[b])
    for pn, p in mod['ports'].items():
        if p['direction'] == 'output':
            for b in p['bits']:
                if not isinstance(b, str) and b in arr: crit = max(crit, arr[b])
    leak = sum(L[c['type']]['leak'] for c in cells.values())   # nW
    return dict(delay=1000.0 * crit * L['__units__']['ns'], leakage=leak, cells=len(cells), ffs=len(seqcells))   # delay in ps, leakage in nW


def synth_ppa(src, top='mbist_top', lib=LIB, target_ps=None):
    with tempfile.TemporaryDirectory() as d:
        open(f'{d}/d.v', 'w').write(src)
        sc = (f"read_verilog -sv {d}/d.v; hierarchy -top {top}; synth -top {top} -flatten; dfflibmap -liberty {lib}; abc -liberty {lib}{' -D %d' % target_ps if target_ps else ''}; "
              f"opt_clean -purge; tee -q -o {d}/stat.txt stat -liberty {lib}; write_json {d}/n.json")
        r = subprocess.run([YOSYS, '-q', '-p', sc], capture_output=True, text=True, cwd=d)
        txt = open(f'{d}/stat.txt').read()
        area = float(re.search(r"Chip area for (?:top )?module '\\?%s': ([0-9.]+)" % top, txt).group(1))
        out = sta(json.load(open(f'{d}/n.json')), lib); out['area'] = area
        return out
