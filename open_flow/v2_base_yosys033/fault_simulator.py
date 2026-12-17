"""Functional memory fault simulator (open source, pure Python).
Fault classes: SAF, TF, AF, CFin, CFid, CFst (unlinked, single-cell memory of N words).
Coverage = detected faults / injected faults, over exhaustive fault lists."""
import itertools, json, sys
sys.path.insert(0,'.')
import mbist_generator as g

def run(alg_elems, N, fault, init):
    mem=[init]*N; kind=fault[0]
    mapw=lambda a:[a]; 
    # address decoder fault descriptors
    if kind=='AFn': _,A,rv=fault         # address A accesses no cell; reads return rv
    if kind=='AFm': _,A,B,mode=fault     # address A also accesses cell B; reads OR/AND
    def cf_apply(a,old,new):
        if kind=='CFin' and fault[1]==a and old!=new and ((fault[3]==1 and new==1) or (fault[3]==0 and new==0)):
            mem[fault[2]]^=1
        if kind=='CFid' and fault[1]==a and old!=new and ((fault[3]==1 and new==1) or (fault[3]==0 and new==0)):
            mem[fault[2]]=fault[4]
    def enforce():
        if kind=='CFst' and mem[fault[1]]==fault[3]: mem[fault[2]]=fault[4]
        if kind=='SAF': mem[fault[1]]=fault[2]
    enforce()
    def write(a,x):
        if kind=='AFn' and a==A: return
        cells=[a]
        if kind=='AFm' and a==A: cells=[A,B]
        for c in cells:
            old=mem[c]; new=x
            if kind=='TF' and fault[1]==c and old!=new and new==fault[2]: new=old   # cannot make transition to fault[2]
            if kind=='SAF' and fault[1]==c: new=fault[2]
            mem[c]=new; cf_apply(c,old,new)
        enforce()
    def read(a):
        if kind=='RDF' and fault[1]==a and mem[a]==fault[2]:
            mem[a]^=1; return mem[a]
        if kind=='DRDF' and fault[1]==a and mem[a]==fault[2]:
            val=mem[a]; mem[a]^=1; return val
        if kind=='AFn' and a==A: return rv
        if kind=='AFm' and a==A: return (mem[A]|mem[B]) if mode=='or' else (mem[A]&mem[B])
        return mem[a]
    for d,ops in alg_elems:
        order=range(N) if d=='up' else range(N-1,-1,-1)
        for a in order:
            for o in ops:
                x=int(o[1])
                if o[0]=='W': write(a,x)
                else:
                    if read(a)!=x: return True
    return False

def fault_lists(N):
    F={'SAF':[('SAF',a,v) for a in range(N) for v in (0,1)],
       'TF':[('TF',a,v) for a in range(N) for v in (0,1)],
       'AF':[('AFn',a,rv) for a in range(N) for rv in (0,1)]+[('AFm',a,b,m) for a in range(N) for b in range(N) if a!=b for m in ('or','and')],
       'RDF':[('RDF',a,v) for a in range(N) for v in (0,1)],
       'DRDF':[('DRDF',a,v) for a in range(N) for v in (0,1)],
       'CFin':[('CFin',a,v,t) for a in range(N) for v in range(N) if a!=v for t in (0,1)],
       'CFid':[('CFid',a,v,t,x) for a in range(N) for v in range(N) if a!=v for t in (0,1) for x in (0,1)],
       'CFst':[('CFst',a,v,s,x) for a in range(N) for v in range(N) if a!=v for s in (0,1) for x in (0,1)]}
    return F
def coverage(a,N=8):
    elems=g.ALGOS[a][1]; res={}
    for cls,fl in fault_lists(N).items():
        det=sum(1 for f in fl if all(run(elems,N,f,i) for i in (0,1)))
        res[cls]=100.0*det/len(fl)
    res['mean']=sum(res.values())/len(res); return res
if __name__=="__main__":
    out={}
    for a in g.ALGOS:
        c8=coverage(a,8); c16=coverage(a,16); out[g.ALGOS[a][0]]=dict(c8=c8,c16=c16)
        print(g.ALGOS[a][0].ljust(9),' '.join(f'{k}:{v:5.1f}' for k,v in c8.items()),'| N=16 mean %.1f'%c16['mean'])
    json.dump(out,open('fault_coverage.json','w'),indent=1)
