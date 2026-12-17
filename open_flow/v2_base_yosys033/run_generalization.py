import sys; sys.path.insert(0,'.')
from analysis_lib import *
from hybrid import HY, Hybrid, HybridT, drivers_area
d=load(); SW=d[d.kind=='sweep'].reset_index(drop=True); RD=d[d.kind=='random'].reset_index(drop=True)
FE=lambda D,t: feats(D)[ENG[t]]
def hy_eval(t,Dtr,ytr,Dte,yte,resid=True):
    h=HY(t,resid).fit(Dtr,ytr); p=h.predict_lin(Dte); return met(np.log(yte),np.log(p)),p
def gb_eval(t,name,Dtr,ytr,Dte,yte):
    m=zoo(t)[name]; m.fit(FE(Dtr,t),np.log(ytr)); p=np.exp(m.predict(FE(Dte,t))); return met(np.log(yte),np.log(p)),p
MODELS=['Structural','Hybrid','GBR','XGBoost','PolyReg','Proposed']
def eval_all(t,Dtr,Dte,col=None):
    col=col or TGT[t]; ytr=Dtr[TGT[t]].values; yte=Dte[col].values; o={}
    o['Structural']=hy_eval(t,Dtr,ytr,Dte,yte,False); o['Hybrid']=hy_eval(t,Dtr,ytr,Dte,yte,True)
    for n in ('GBR','XGBoost','PolyReg','Proposed'): o[n]=gb_eval(t,n,Dtr,ytr,Dte,yte)
    return o
R={}
# ---- U-A protocols for structural/hybrid on same splits (grouped CV by base; random CV; independent) ----
for t in ('area','time'):
    y=SW[TGT[t]].values
    def runA(t=t,y=y):
        out={'random':[],'grouped':[]}
        for i,(tr,te) in enumerate(KFold(5,shuffle=True,random_state=SEED).split(SW)):
            out['random'].append({m:hy_eval(t,SW.iloc[tr],y[tr],SW.iloc[te],y[te],m=='Hybrid')[0] for m in ('Structural','Hybrid')})
        ug=np.unique(SW.base_id)
        for rep in range(2):
            perm=np.random.default_rng(SEED+rep).permutation(ug); fo={gid:i%5 for i,gid in enumerate(perm)}; f=np.array([fo[x] for x in SW.base_id])
            for k in range(5):
                tr,te=np.where(f!=k)[0],np.where(f==k)[0]
                out['grouped'].append({m:hy_eval(t,SW.iloc[tr],y[tr],SW.iloc[te],y[te],m=='Hybrid')[0] for m in ('Structural','Hybrid')})
        return out
    R[('A',t)]=unit(f'v2A_{t}',runA)
    R[('indep',t)]=unit(f'v2indep_{t}',lambda t=t:eval_all(t,SW,RD))
# ---- U-D extrapolation hold-outs & LOAO on pooled designs ----
ALL=d.reset_index(drop=True); X=feats(ALL)
schemes={'largest_count':X.n_inc>X.n_inc.quantile(.8),'deepest_D512':ALL.D==512,'widest_W32':ALL.W==32,'most_spares':(ALL.sr==4)|(ALL.sc==2),'two_ports_both':(ALL.wp==2)&(ALL.rp==2),'with_ROM_ge2':ALL.n_rom>=2,
         'LOAO_MATS+':ALL.algo==0,'LOAO_MarchC-':ALL.algo==1,'LOAO_MarchC+':ALL.algo==2,'LOAO_MarchB':ALL.algo==3}
for t in ('area','time'):
    def runD(t=t):
        o={}
        for s,mask in schemes.items():
            te=ALL[mask.values]; tr=ALL[~mask.values]
            if len(te)<15: continue
            r=eval_all(t,tr,te); o[s]=dict(n=len(te),**{m:r[m][0] for m in r})
        return o
    R[('D',t)]=unit(f'v2D_{t}',runD)
# ---- U-C learning curve ----
def runC(t):
    o={}
    for n in (20,40,80,160,272):
        accs={m:[] for m in ('Hybrid','GBR','Proposed','XGBoost')}
        for rep in range(4 if n<272 else 1):
            idx=np.random.default_rng(100+rep).permutation(len(SW))[:n]; tr=SW.iloc[idx]
            r={}
            r['Hybrid']=hy_eval(t,tr,tr[TGT[t]].values,RD,RD[TGT[t]].values,True)[0]
            for m in ('GBR','XGBoost','Proposed'): r[m]=gb_eval(t,m,tr,tr[TGT[t]].values,RD,RD[TGT[t]].values)[0]
            for m in accs: accs[m].append(r[m]['acc'])
        o[n]={m:float(np.mean(v)) for m,v in accs.items()}
    return o
for t in ('area','time'): R[('C',t)]=unit(f'v2C_{t}',lambda t=t:runC(t))
pickle.dump(R,open(f'{OUT}/v2_main.pkl','wb')); print('ALL DONE')
