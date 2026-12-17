import sys,os,subprocess,tempfile,re,time,csv
sys.path.insert(0,'.')
import mbist_generator as g, synthesize as s, gen_dataset as gd
def area_fast(c):
    L=os.path.join(s.L,'nangate45.lib')
    with tempfile.TemporaryDirectory() as d:
        open(f'{d}/d.v','w').write(g.gen_verilog(c))
        sc=f"read_verilog -sv {d}/d.v; hierarchy -top mbist_top; synth -top mbist_top -flatten; dfflibmap -liberty {L}; abc -fast -liberty {L}; opt_clean -purge; tee -o {d}/st.txt stat -liberty {L}"
        subprocess.run(['yosys','-q','-p',sc],capture_output=True,text=True)
        m=re.search(r"Chip area for (?:top )?module '\\?mbist_top': ([0-9.]+)",open(f'{d}/st.txt').read()); return float(m.group(1))
OUT='designs_nangate45_fast.csv'
ds=gd.build(); ds=[x for x in ds if x['kind']=='random' or x['base_id']<3]; ds.sort(key=lambda d:(d['kind']!='random',d['base_id'],d['id']))
done=set(int(r['id']) for r in csv.DictReader(open(OUT))) if os.path.exists(OUT) else set()
new=not os.path.exists(OUT); f=open(OUT,'a',newline=''); w=csv.DictWriter(f,fieldnames=['id','area_fast']);
if new: w.writeheader()
t0=time.time(); n=0
for d in ds:
    if d['id'] in done: continue
    if time.time()-t0>float(os.environ.get('GEN_BUDGET','250')): break
    try: a=area_fast(d)
    except Exception as e: print('FAIL',d['id']); continue
    w.writerow(dict(id=d['id'],area_fast=a)); f.flush(); n+=1
print('wrote',n,'total',len(done)+n,'of',len(ds))
