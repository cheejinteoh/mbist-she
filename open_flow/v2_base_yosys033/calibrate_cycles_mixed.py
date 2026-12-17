import sys,random,subprocess,tempfile,re,os,csv,json
sys.path.insert(0,'.')
import mbist_generator_mixed as g
def simulate(c,fault=False):
    with tempfile.TemporaryDirectory() as d:
        open(f'{d}/t.v','w').write(g.gen_testbench(c))
        subprocess.run(['iverilog','-g2012']+(['-DFAULT'] if fault else [])+['-o',f'{d}/t.vvp',f'{d}/t.v'],check=True,capture_output=True)
        out=subprocess.run(['vvp',f'{d}/t.vvp'],capture_output=True,text=True).stdout
    m=re.search(r'cycles=(\d+) fail=(\d)',out); return int(m.group(1)),int(m.group(2))
def rand_cfg(rnd,maxcyc=30000):
    while True:
        nr=rnd.randint(0,5); no=rnd.randint(0,2)
        if nr+no==0: continue
        rams=[(rnd.choice('SR'),rnd.choice([16,32,64,128,256]),rnd.choice([4,8,16,32])) for _ in range(nr)]; roms=[(rnd.choice([16,32,64,128]),rnd.choice([4,8,16])) for _ in range(no)]
        c=dict(rams=rams,roms=roms,G=rnd.randint(1,nr) if nr else 0,wp=rnd.choice([1,2]),rp=rnd.choice([1,2]),algo=rnd.choice([0,1,2,3]),sr=rnd.choice([0,1,2]),sc=rnd.choice([0,1,2]))
        if g.cycles_formula(c)<=maxcyc: return c
if __name__=='__main__':
    rnd=random.Random(21); rows=[]
    for i in range(24):
        c=rand_cfg(rnd); cy,f=simulate(c); cy2,f2=(simulate(c,True) if c['rams'] else (cy,1)); fo=g.cycles_formula(c)
        rows.append(dict(n_ram=len(c['rams']),n_rom=len(c['roms']),G=c['G'],algo=c['algo'],wp=c['wp'],sim=cy,formula=fo,match=int(cy==fo),fault_free_fail=f,fault_detected=f2,hetero=int(len(set((r[1],r[2]) for r in c['rams']))>1)))
    print('n',len(rows),'match',sum(r['match'] for r in rows),'false alarms',sum(r['fault_free_fail'] for r in rows),'faults detected',sum(r['fault_detected'] for r in rows if r['n_ram']>0),'/',sum(1 for r in rows if r['n_ram']>0),'hetero designs',sum(r['hetero'] for r in rows))
    w=csv.DictWriter(open('cycle_validation_mixed.csv','w',newline=''),fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
