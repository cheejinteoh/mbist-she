"""Open-flow v2 dataset: sweep designs around base configs + independent random designs; area per node."""
import csv, os, random, sys, time, json, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mbist_generator as g
from synthesize import synth_area
K=json.load(open('cycle_constants.json'))
GRID=dict(n_sram=[0,1,2,4,8], n_rf=[0,1,2,4,8], n_rom=[0,1,2,4], n_excl=[0,2,8], G=[1,2,3], D=[64,128,256,512], W=[8,16,32], wp=[1,2], rp=[1,2], algo=[0,1,2,3], sr=[0,1,2,4], sc=[0,1,2])
NB, NR = 12, 90
def valid(c):
    nram=c['n_sram']+c['n_rf']
    if nram+c['n_rom']<1: return False
    if nram==0: return c['G']==0
    return 1<=c['G']<=nram
def norm(c):
    c=dict(c); 
    if c['n_sram']+c['n_rf']==0: c['G']=0
    elif c['G']==0: c['G']=1
    c['G']=min(c['G'],max(1,c['n_sram']+c['n_rf'])) if c['n_sram']+c['n_rf'] else 0
    return c
def build():
    rnd=random.Random(2027); out=[]; seen=set()
    def add(c,kind,base):
        c=norm(c)
        if not valid(c): return
        t=tuple(c[k] for k in g.KEYS)
        if t in seen: return
        seen.add(t); out.append(dict(c,kind=kind,base_id=base))
    for b in range(NB):
        while True:
            base={k:rnd.choice(GRID[k]) for k in g.KEYS}; base=norm(base)
            if valid(base) and base['n_sram']+base['n_rf']+base['n_rom']<=10: break
        add(base,'sweep',b)
        for k in g.KEYS:
            for v in GRID[k]:
                if v!=base[k]: add(dict(base,**{k:v}),'sweep',b)
    for r in range(NR):
        while True:
            c=norm({k:rnd.choice(GRID[k]) for k in g.KEYS})
            if valid(c) and c['n_sram']+c['n_rf']+c['n_rom']<=14: break
        add(c,'random',1000+r)
    for i,d in enumerate(out): d['id']=i
    return out
if __name__=="__main__":
    node=sys.argv[1]; budget=float(os.environ.get('GEN_BUDGET','270')); OUT=f'designs_{node}.csv'
    designs=build(); designs.sort(key=lambda d:(d['kind']!='random',d['base_id'],d['id']))
    done=set(int(r['id']) for r in csv.DictReader(open(OUT))) if os.path.exists(OUT) else set()
    new=not os.path.exists(OUT); f=open(OUT,'a',newline=''); w=csv.DictWriter(f,fieldnames=['id','kind','base_id']+g.KEYS+['area','cycles','synth_s'])
    if new: w.writeheader()
    t0=time.time(); n=0
    for d in designs:
        if d['id'] in done: continue
        if d['kind']=='sweep' and d['base_id']>=int(os.environ.get('MAX_BASE','99')): continue
        if time.time()-t0>budget: break
        t=time.time()
        try: a=synth_area(d,node)
        except Exception as e: print('FAIL',d['id'],str(e)[:120]); continue
        w.writerow(dict(id=d['id'],kind=d['kind'],base_id=d['base_id'],**{k:d[k] for k in g.KEYS},area=round(a,3),cycles=g.cycles_formula(d,K),synth_s=round(time.time()-t,2))); f.flush(); n+=1
    print(node,'wrote',n,'total',len(done)+n,'of',len(designs),flush=True)
