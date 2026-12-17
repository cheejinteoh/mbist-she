"""Functional memory fault simulator v3 (pure Python, exhaustive fault lists on an N-word bit-oriented memory).
v2 classes: SAF, TF, AF, RDF, DRDF, CFin, CFid, CFst (unlinked static).
v3 adds:  WDF  write-disturb fault: a non-transition write of v flips the cell            (static)
          dRDF dynamic read-destructive fault: a read that immediately follows a write of
               the same value to the same cell flips the cell and returns the wrong value (dynamic, 2 ops)
          LCF  linked idempotent coupling faults: two aggressors a1, a2 with opposite effects
               on the same victim (masking), the classic linked CFid pair                (linked)
          HF   hammer fault: K consecutive writes to an aggressor flip an adjacent victim  (dynamic, K ops)
A fault counts as detected when the algorithm detects it from both initial memory states."""
import json, sys
import mbist_generator as g
HK = 6   # hammer threshold: consecutive writes to one cell needed to disturb its neighbour

def run(elems, N, fault, init):
    mem = [init] * N; kind = fault[0]; last = [None]; hc = [None, 0]
    if kind == 'AFn': _, A, rv = fault
    if kind == 'AFm': _, A, B, mode = fault
    def enforce():
        if kind == 'CFst' and mem[fault[1]] == fault[3]: mem[fault[2]] = fault[4]
        if kind == 'SAF': mem[fault[1]] = fault[2]
    def couple(c, old, new):
        if kind in ('CFin', 'CFid') and fault[1] == c and old != new and new == fault[3]:
            if kind == 'CFin': mem[fault[2]] ^= 1
            else: mem[fault[2]] = fault[4]
        if kind == 'LCF' and old != new:            # ('LCF', a1, a2, v, t1, t2, x): a1 (trans to t1) sets v=x, a2 (trans to t2) sets v=1-x
            if c == fault[1] and new == fault[4]: mem[fault[3]] = fault[6]
            if c == fault[2] and new == fault[5]: mem[fault[3]] = 1 - fault[6]
    enforce()
    def write(a, x):
        if hc[0] == a: hc[1] += 1
        else: hc[0], hc[1] = a, 1
        if kind == 'HF' and a == fault[1] and hc[1] == HK: mem[fault[2]] ^= 1
        last[0] = ('W', a, x)
        if kind == 'AFn' and a == A: return
        for c in ([A, B] if (kind == 'AFm' and a == A) else [a]):
            old, new = mem[c], x
            if kind == 'TF' and fault[1] == c and old != new and new == fault[2]: new = old
            if kind == 'SAF' and fault[1] == c: new = fault[2]
            if kind == 'WDF' and fault[1] == c and old == new == fault[2]: new = 1 - old
            mem[c] = new; couple(c, old, new)
        enforce()
    def read(a):
        prev = last[0]; last[0] = ('R', a, None); hc[0] = None
        if kind == 'dRDF' and fault[1] == a and prev == ('W', a, fault[2]) and mem[a] == fault[2]:
            mem[a] ^= 1; return mem[a]
        if kind == 'RDF' and fault[1] == a and mem[a] == fault[2]: mem[a] ^= 1; return mem[a]
        if kind == 'DRDF' and fault[1] == a and mem[a] == fault[2]: v = mem[a]; mem[a] ^= 1; return v
        if kind == 'AFn' and a == A: return rv
        if kind == 'AFm' and a == A: return (mem[A] | mem[B]) if mode == 'or' else (mem[A] & mem[B])
        return mem[a]
    for d, ops in elems:
        for a in (range(N) if d == 'up' else range(N - 1, -1, -1)):
            for o in ops:
                x = int(o[1])
                if o[0] == 'W': write(a, x)
                elif read(a) != x: return True
    return False

def fault_lists(N):
    R = range(N)
    F = {'SAF': [('SAF', a, v) for a in R for v in (0, 1)], 'TF': [('TF', a, v) for a in R for v in (0, 1)],
         'AF': [('AFn', a, rv) for a in R for rv in (0, 1)] + [('AFm', a, b, m) for a in R for b in R if a != b for m in ('or', 'and')],
         'RDF': [('RDF', a, v) for a in R for v in (0, 1)], 'DRDF': [('DRDF', a, v) for a in R for v in (0, 1)],
         'CFin': [('CFin', a, v, t) for a in R for v in R if a != v for t in (0, 1)],
         'CFid': [('CFid', a, v, t, x) for a in R for v in R if a != v for t in (0, 1) for x in (0, 1)],
         'CFst': [('CFst', a, v, s, x) for a in R for v in R if a != v for s in (0, 1) for x in (0, 1)],
         'WDF': [('WDF', a, v) for a in R for v in (0, 1)], 'dRDF': [('dRDF', a, v) for a in R for v in (0, 1)],
         'LCF': [('LCF', a1, a2, v, t1, t2, x) for v in R for a1 in R for a2 in R if len({a1, a2, v}) == 3 and a1 < a2
                 for t1 in (0, 1) for t2 in (0, 1) for x in (0, 1)],
         'HF': [('HF', a, v) for a in R for v in (a - 1, a + 1) if 0 <= v < N]}
    return F
def coverage(a, N=8):
    elems = g.ALGOS[a][1]; res = {}
    for cls, fl in fault_lists(N).items():
        res[cls] = 100.0 * sum(1 for f in fl if all(run(elems, N, f, i) for i in (0, 1))) / len(fl)
    res['mean_static'] = sum(res[k] for k in ('SAF', 'TF', 'AF', 'RDF', 'DRDF', 'CFin', 'CFid', 'CFst', 'WDF')) / 9
    res['mean_all'] = sum(v for k, v in res.items() if not k.startswith('mean')) / 12
    return res
if __name__ == "__main__":
    out = {}
    for a in g.ALGOS:
        c8, c16 = coverage(a, 8), coverage(a, 16); out[g.ALGOS[a][0]] = dict(c8=c8, c16=c16, ops=g.per_word(a, 1))
        print(g.ALGOS[a][0].ljust(10), f"{g.per_word(a,1):2d}N", ' '.join(f'{k}:{v:5.1f}' for k, v in c8.items()), '| N=16 all %.1f' % c16['mean_all'], flush=True)
    json.dump(out, open('fault_coverage.json', 'w'), indent=1)
