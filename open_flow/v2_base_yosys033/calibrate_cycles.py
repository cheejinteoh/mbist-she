import sys, random, math, json, csv
sys.path.insert(0,'.')
import mbist_generator as g, rtl_sim
rnd=random.Random(5); rows=[]
# ROM-only calibration configs (G=0) and mixed ones
for i in range(10):
    c=rtl_sim.rcfg(rnd); c.update(n_sram=0,n_rf=0,n_rom=rnd.randint(1,4),G=0); cy,f=rtl_sim.simulate(c); rows.append(('rom',c,cy,f))
best=None
rom=[(c,cy) for t,c,cy,f in rows]
for rm in range(-3,6):
    for re_ in range(-3,12):
        e=sum(abs(c['n_rom']*(c['D']+rm)+re_-cy) for c,cy in rom)
        if best is None or e<best[0]: best=(e,rm,re_)
print('rom fit',best)
K=dict(c_mem=0,c_end=4,r_mem=best[1],r_end=best[2]); json.dump(K,open('cycle_constants.json','w'))
# validation on separate configs: mixed + big
rnd2=random.Random(77); val=[]
while len(val)<22:
    c=rtl_sim.rcfg(rnd2,big=True)
    if c['n_sram']+c['n_rf']==0: c['G']=0
    nram=c['n_sram']+c['n_rf']
    if (math.ceil(nram/c['G'])*c['D']*g.per_word(c['algo'],c['wp']) if nram else 0)>30000: continue
    cy,f=rtl_sim.simulate(c); cy2,f2=rtl_sim.simulate(c,fault=True) if nram else (cy,1)
    pred=g.cycles_formula(c,K); val.append(dict(c,sim=cy,formula=pred,match=int(cy==pred),fault_free_fail=f,fault_detected=f2))
print('validation n=%d exact match %d  false alarms %d  detected %d/%d (RAM designs)'%(len(val),sum(v['match'] for v in val),sum(v['fault_free_fail'] for v in val),sum(v['fault_detected'] for v in val if v['n_sram']+v['n_rf']>0),sum(1 for v in val if v['n_sram']+v['n_rf']>0)))
bad=[v for v in val if not v['match']]; print([(v['sim'],v['formula'],v['n_rom'],v['n_sram']+v['n_rf'],v['G'],v['D'],v['algo'],v['wp']) for v in bad][:5])
w=csv.DictWriter(open('cycle_validation.csv','w',newline=''),fieldnames=list(val[0])); w.writeheader(); w.writerows(val)
