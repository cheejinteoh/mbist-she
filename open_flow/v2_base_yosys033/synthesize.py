import subprocess, tempfile, os, re, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mbist_generator as g
L=os.path.join(os.path.dirname(os.path.abspath(__file__)),'lib')
NODES={'nangate45':dict(libs=['nangate45.lib'],dff='nangate45.lib',nm=45),
       'sky130hd':dict(libs=['sky130hd.lib'],dff='sky130hd.lib',nm=130),
       'asap7':dict(libs=['asap7sc7p5t_SIMPLE_RVT_TT_nldm_211120.lib','asap7sc7p5t_INVBUF_RVT_TT_nldm_220122.lib','asap7sc7p5t_SEQ_RVT_TT_nldm_220123.lib'],dff='asap7sc7p5t_SEQ_RVT_TT_nldm_220123.lib',nm=7)}
def synth_area(c,node):
    cfg=NODES[node]; libs=[os.path.join(L,x) for x in cfg['libs']]; dff=os.path.join(L,cfg['dff'])
    abc=' '.join('-liberty '+x for x in libs); st=' '.join('-liberty '+x for x in libs)
    with tempfile.TemporaryDirectory() as d:
        open(f"{d}/d.v","w").write(g.gen_verilog(c))
        sc=(f"read_verilog -sv {d}/d.v; hierarchy -top mbist_top; synth -top mbist_top -flatten; dfflibmap -liberty {dff}; abc {abc}; opt_clean -purge; tee -o {d}/stat.txt stat {st}")
        r=subprocess.run(["yosys","-q","-p",sc],capture_output=True,text=True)
        txt=open(f"{d}/stat.txt").read() if os.path.exists(f"{d}/stat.txt") else r.stdout+r.stderr
        m=re.search(r"Chip area for (?:top )?module '\\?mbist_top': ([0-9.]+)",txt)
        if not m: raise RuntimeError(txt[-600:])
        return float(m.group(1))
if __name__=="__main__":
    c=dict(n_sram=3,n_rf=1,n_rom=1,n_excl=1,G=2,D=64,W=16,wp=1,rp=2,algo=2,sr=2,sc=1)
    for node in NODES:
        t=time.time()
        try: a=synth_area(c,node); print(node,'area',a,'%.1fs'%(time.time()-t))
        except Exception as e: print(node,'FAIL',str(e)[:400])
