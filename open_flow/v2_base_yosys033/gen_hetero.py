import sys,os,subprocess,tempfile,re,time,csv,json,random
sys.path.insert(0,'.')
import mbist_generator_mixed as g, synthesize as s
def area3(c):
    L=os.path.join(s.L,'nangate45.lib')
    with tempfile.TemporaryDirectory() as d:
        open(f'{d}/d.v','w').write(g.gen_verilog(c))
        sc=f"read_verilog -sv {d}/d.v; hierarchy -top mbist_top; synth -top mbist_top -flatten; dfflibmap -liberty {L}; abc -liberty {L}; opt_clean -purge; tee -o {d}/st.txt stat -liberty {L}"
        subprocess.run(['yosys','-q','-p',sc],capture_output=True,text=True)
        m=re.search(r"Chip area for (?:top )?module '\\?mbist_top': ([0-9.]+)",open(f'{d}/st.txt').read()); return float(m.group(1))
def build(n=130):
    rnd=random.Random(909); out=[]
    while len(out)<n:
        nr=rnd.randint(2,8); no=rnd.randint(0,2)
        rams=[(rnd.choice('SR'),rnd.choice([64,128,256,512]),rnd.choice([8,16,32])) for _ in range(nr)]; roms=[(rnd.choice([64,128,256,512]),rnd.choice([8,16,32])) for _ in range(no)]
        c=dict(rams=rams,roms=roms,G=rnd.randint(1,min(3,nr)),wp=rnd.choice([1,2]),rp=rnd.choice([1,2]),algo=rnd.choice([0,1,2,3]),sr=rnd.choice([0,1,2,4]),sc=rnd.choice([0,1,2]))
        if len(set((r[1],r[2]) for r in rams))>=2: out.append(c)
    return out
if __name__=='__main__':
    OUT='designs_hetero.csv'; ds=build()
    done=set(int(r['id']) for r in csv.DictReader(open(OUT))) if os.path.exists(OUT) else set()
    new=not os.path.exists(OUT); f=open(OUT,'a',newline=''); w=csv.DictWriter(f,fieldnames=['id','design','area','cycles'])
    if new: w.writeheader()
    t0=time.time(); n=0
    for i,c in enumerate(ds):
        if i in done: continue
        if time.time()-t0>float(os.environ.get('GEN_BUDGET','250')): break
        try: a=area3(c)
        except Exception as e: print('FAIL',i,str(e)[:80]); continue
        w.writerow(dict(id=i,design=json.dumps(c),area=round(a,3),cycles=g.cycles_formula(c))); f.flush(); n+=1
    print('wrote',n,'total',len(done)+n,'of',len(ds))
