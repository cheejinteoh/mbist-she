import subprocess, tempfile, re, sys, os, random, math, json, csv
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mbist_generator as g
def simulate(c, fault=False):
    with tempfile.TemporaryDirectory() as d:
        open(f"{d}/t.v","w").write(g.gen_testbench(c))
        subprocess.run(["iverilog","-g2012"]+(["-DFAULT"] if fault else [])+["-o",f"{d}/t.vvp",f"{d}/t.v"],check=True,capture_output=True)
        out=subprocess.run(["vvp",f"{d}/t.vvp"],capture_output=True,text=True).stdout
    m=re.search(r"cycles=(\d+) fail=(\d)",out); return int(m.group(1)),int(m.group(2))
def rcfg(rnd, big=False):
    Ds=[16,32,64,128] if not big else [64,128,256]; Ws=[4,8,16] if not big else [8,16,32]
    while True:
        ns,nr,no=rnd.randint(0,4),rnd.randint(0,4),rnd.randint(0,3); 
        if ns+nr+no==0: continue
        nram=ns+nr; G=rnd.randint(1,nram) if nram else 1
        return dict(n_sram=ns,n_rf=nr,n_rom=no,n_excl=rnd.randint(0,2),G=G if nram else 1,D=rnd.choice(Ds),W=rnd.choice(Ws),wp=rnd.choice([1,2]),rp=rnd.choice([1,2]),algo=rnd.choice([0,1,2,3]),sr=rnd.choice([0,1,2]),sc=rnd.choice([0,1,2]))
if __name__=="__main__":
    rnd=random.Random(11); rows=[]
    for _ in range(36):
        c=rcfg(rnd); 
        if c["n_sram"]+c["n_rf"]==0: c["G"]=1
        cy,f=simulate(c); rows.append((c,cy,f))
    ram=[(c,cy) for c,cy,_ in rows if c["n_rom"]==0 and c["n_sram"]+c["n_rf"]>0]
    best=None
    for cm in range(-3,6):
        for ce in range(-3,12):
            e=sum(abs(math.ceil((c["n_sram"]+c["n_rf"])/c["G"])*(c["D"]*g.per_word(c["algo"],c["wp"])+cm)+ce-cy) for c,cy in ram)
            if best is None or e<best[0]: best=(e,cm,ce)
    rom=[(c,cy) for c,cy,_ in rows if c["n_sram"]+c["n_rf"]==0]
    print('ram fit',best,len(ram),'rom-only configs',len(rom))
    print('fault-free fails (expect 0):',sum(f for _,_,f in rows))
    for c,cy,_ in rows[:6]: print(c['algo'],c['wp'],c['n_rom'],c['n_sram']+c['n_rf'],c['G'],c['D'],cy)
