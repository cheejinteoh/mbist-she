"""Open-flow v3 synthesis: Yosys 0.71 (YoWASP build) in five open technologies."""
import subprocess, tempfile, os, re, sys, time, shutil
HERE=os.path.dirname(os.path.abspath(__file__)); L=os.path.join(HERE,'lib')
YOSYS=os.environ.get('YOSYS', shutil.which('yowasp-yosys') or 'yowasp-yosys')
NODES={'nangate45':dict(libs=['nangate45.lib'],nand='NAND2_X1',nm=45),
       'sky130hd':dict(libs=['sky130hd.lib'],nand='sky130_fd_sc_hd__nand2_1',nm=130),
       'ihp130':dict(libs=['ihp130.lib'],nand='sg13g2_nand2_1',nm=130),
       'gf180':dict(libs=['gf180.lib'],nand='gf180mcu_fd_sc_mcu9t5v0__nand2_1',nm=180),
       'asap7':dict(libs=['asap7_SEQ_RVT_TT_nldm_220123.lib','asap7_SIMPLE_RVT_TT_nldm_211120.lib','asap7_INVBUF_RVT_TT_nldm_220122.lib','asap7_AO_RVT_TT_nldm_211120.lib','asap7_OA_RVT_TT_nldm_211120.lib'],nand='NAND2xp33_ASAP7_75t_R',nm=7)}
def nand_area(node):
    """Area of the library's smallest NAND2 (gate-equivalent unit). Read from the Liberty file when it is present,
    otherwise from lib/nand2_area.json (shipped), so the analyses run without the cell libraries."""
    cfg=NODES[node]
    if not os.path.exists(os.path.join(L,cfg['libs'][0])):
        import json; return float(json.load(open(os.path.join(L,'nand2_area.json')))[node])
    for lib in cfg['libs']:
        t=open(os.path.join(L,lib)).read(); h=re.search(r'cell\s*\(\s*"?%s"?\s*\)'%re.escape(cfg['nand']),t)
        m=re.search(r'\barea\s*:\s*([0-9.]+)',t[h.end():h.end()+4000]) if h else None
        if m: return float(m.group(1))
    raise KeyError(node)
def synth_area(src, node, top='mbist_top', extra='', abc_opt=''):
    libs=[os.path.join(L,x) for x in NODES[node]['libs']]; lb=' '.join('-liberty '+x for x in libs)
    with tempfile.TemporaryDirectory() as d:
        open(f"{d}/d.v","w").write(src)
        sc=(f"read_verilog -sv {d}/d.v; hierarchy -top {top}; synth -top {top} -flatten; {extra} "
            f"dfflibmap {lb}; abc {abc_opt} {lb}; opt_clean -purge; tee -q -o {d}/stat.txt stat {lb}")
        r=subprocess.run([YOSYS,"-q","-p",sc],capture_output=True,text=True,cwd=d)
        txt=open(f"{d}/stat.txt").read() if os.path.exists(f"{d}/stat.txt") else r.stdout+r.stderr
        m=re.search(r"Chip area for (?:top )?module '\\?%s': ([0-9.]+)"%top,txt)
        if not m: raise RuntimeError(txt[-800:])
        return float(m.group(1))
