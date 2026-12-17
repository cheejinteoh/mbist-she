"""Memory organizations of the open-source CVA6 RISC-V core (openhwgroup/cva6, core/include/*_config_pkg.sv),
mapped onto the open IHP SG13G2 SRAM macros. Each way has one data array (sets x line width) and one tag array
(sets x tag width, tag = PLEN - log2(bytes per way), PLEN = 34 for XLEN=32 and 56 for XLEN=64, as in build_config_pkg.sv).
Arrays are tiled with the smallest-area macro arrangement that covers depth and width. These designs are never used
for training: they test whether estimators trained on synthetic sweeps carry over to real memory organizations."""
import json, math, re, os, itertools
HERE = os.path.dirname(os.path.abspath(__file__))
CFG = {  # name: (XLEN, I$ bytes, I$ ways, I$ line bits, D$ bytes, D$ ways, D$ line bits); values read from the config packages
 'cv32a60x':            (32, 2048, 2, 128, 2048, 2, 128),
 'cv32a6_ima_sv32_fpga':(32, 8192, 2, 128, 8192, 2, 128),
 'cv32a6_imac_sv32':    (32, 16384, 4, 128, 32768, 8, 128),
 'cv64a6_imafdcv_sv39': (64, 4096, 4, 128, 8192, 4, 256),
 'cv64a60ax':           (64, 32768, 8, 512, 32768, 8, 512)}
NOTE = "cv32a60x/cv32a65x list DcacheByteSize 2028 (sic); 2048 is used. cv64a6_imafdc_sv39 and its variants map to the same macros as cv32a6_imac_sv32 and are not repeated."
def macro_area():
    A = {}
    for f in os.listdir(os.path.join(HERE, 'lib')):
        m = re.match(r'RM_IHPSG13_1P_(\d+)x(\d+)_c\d\.lib', f)
        if m:
            t = open(os.path.join(HERE, 'lib', f)).read(); A[(int(m.group(1)), int(m.group(2)))] = float(re.search(r'^\s*area\s*:\s*([0-9.]+)', t, re.M).group(1))
    return A
MA = macro_area()
def tile(D, W):
    best = None
    for (md, mw), a in MA.items():
        n = math.ceil(D / md) * math.ceil(W / mw); cost = n * a
        if best is None or cost < best[0]: best = (cost, n, md, mw)
    return [(best[2], best[3])] * best[1]
def organization(name):
    xlen, ib, iw, il, db, dw, dl = CFG[name]; plen = 34 if xlen == 32 else 56; arrays = []
    for cache, (b, w, l) in (('I', (ib, iw, il)), ('D', (db, dw, dl))):
        sets = b // (w * l // 8); tag = plen - int(math.log2(b // w))
        for way in range(w): arrays += [(cache, 'data', sets, l), (cache, 'tag', sets, tag)]
    macros = [(c, k, md, mw) for (c, k, D, W) in arrays for (md, mw) in tile(D, W)]
    return dict(name=name, arrays=arrays, macros=macros, macro_area=sum(MA[(md, mw)] for _, _, md, mw in macros))
def designs():
    out = []
    for name in CFG:
        o = organization(name)
        icount = sum(1 for m in o['macros'] if m[0] == 'I')
        rams = [('S', md, mw) for (_, _, md, mw) in o['macros']]
        for algo, sr in itertools.product((1, 4), (0, 1)):   # March C- / March SS, without / with one spare row per macro
            # two controllers (one per cache): generator groups round-robin, so order I and D macros alternately
            I = [r for r, m in zip(rams, o['macros']) if m[0] == 'I']; Dm = [r for r, m in zip(rams, o['macros']) if m[0] == 'D']
            order = [x for pair in itertools.zip_longest(I, Dm) for x in pair if x is not None]
            out.append(dict(org=name, n_macros=len(rams), macro_area=o['macro_area'],
                            c=dict(rams=order, roms=[], G=2, wp=1, rp=1, algo=algo, sr=sr, sc=0)))
    return out
if __name__ == "__main__":
    for name in CFG:
        o = organization(name); from collections import Counter
        print(name.ljust(22), len(o['macros']), 'macros', dict(Counter((md, mw) for *_, md, mw in o['macros'])), 'macro area %.0f um2' % o['macro_area'])
    json.dump(dict(note=NOTE, cfg=CFG, designs=designs()), open('real/real_designs.json', 'w'), indent=1)
    print(len(designs()), 'designs')
