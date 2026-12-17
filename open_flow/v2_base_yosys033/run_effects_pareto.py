import sys; sys.path.insert(0,'.')
from analysis_lib import *
from hybrid import HY, drivers_area
d=load(); SW=d[d.kind=='sweep'].reset_index(drop=True); RD=d[d.kind=='random'].reset_index(drop=True)
FE=lambda D,t: feats(D)[ENG[t]]
R={}
# ---- hardware effect table from sweeps (pairs differing in exactly one knob) ----
def effects():
    rows=[]
    keys=g.KEYS
    for b,gr in SW.groupby('base_id'):
        gr=gr.reset_index(drop=True)
        for i in range(len(gr)):
            for j in range(len(gr)):
                if i==j: continue
                a,c=gr.iloc[i],gr.iloc[j]; diff=[k for k in keys if a[k]!=c[k]]
                if len(diff)==1:
                    k=diff[0]; rows.append(dict(knob=k,frm=a[k],to=c[k],dA=(c.ge_n/a.ge_n-1)*100,dT=(c.cycles/a.cycles-1)*100,dCov=(c['cov']-a['cov'])*100))
    e=pd.DataFrame(rows); sel=[('rp',1,2),('wp',1,2),('sr',0,1),('sr',0,4),('sc',0,1),('sc',0,2),('n_rom',0,1),('algo',1,0),('algo',1,2),('algo',1,3),('D',64,512),('W',8,32),('G',1,3)]
    out=[]
    for k,f,t in sel:
        s=e[(e.knob==k)&(e.frm==f)&(e.to==t)]
        if len(s)>=3: out.append(dict(knob=k,frm=f,to=t,n=len(s),dA_med=float(s.dA.median()),dA_lo=float(s.dA.quantile(.1)),dA_hi=float(s.dA.quantile(.9)),dT_med=float(s.dT.median()),dCov=float(s.dCov.median())))
    return pd.DataFrame(out)
R['effects']=unit('v2effects',effects)
# ---- Pareto / constrained selection on independent designs ----
def pareto():
    pr={}
    for name in ('Hybrid','GBR'):
        P={}
        for t in ('area','time'):
            y=SW[TGT[t]].values
            if name=='Hybrid': P[t]=HY(t,True).fit(SW,y).predict_lin(RD)
            else: m=zoo(t)['GBR']; m.fit(FE(SW,t),np.log(y)); P[t]=np.exp(m.predict(FE(RD,t)))
        pr[name]=P
    A=RD.ge_n.values; T=RD.cycles.values.astype(float); C=RD['cov'].values
    def front(a,t,c):
        idx=[]
        for i in range(len(a)):
            dom=False
            for j in range(len(a)):
                if j!=i and a[j]<=a[i] and t[j]<=t[i] and c[j]>=c[i] and (a[j]<a[i] or t[j]<t[i] or c[j]>c[i]): dom=True;break
            if not dom: idx.append(i)
        return set(idx)
    rng=np.random.default_rng(1); out={}
    for name in pr:
        f1=[];sel=[];viol=[]
        for rep in range(300):
            sub=rng.choice(len(RD),30,replace=False); tf=front(A[sub],T[sub],C[sub]); pf=front(pr[name]['area'][sub],pr[name]['time'][sub],C[sub])
            tp=len(tf&pf); p=tp/max(len(pf),1); r=tp/max(len(tf),1); f1.append(0 if p+r==0 else 2*p*r/(p+r))
            covmin=rng.choice([0.67,0.87,1.0]); bud=np.quantile(T[sub],rng.uniform(.3,.9)); feas=[i for i in range(30) if C[sub][i]>=covmin-1e-6 and T[sub][i]<=bud]
            if not feas: continue
            best=min(A[sub][i] for i in feas); pf_=[i for i in range(30) if C[sub][i]>=covmin-1e-6 and pr[name]['time'][sub][i]<=bud]
            if not pf_: viol.append(1); continue
            ch=min(pf_,key=lambda i:pr[name]['area'][sub][i]); viol.append(int(T[sub][ch]>bud+1e-9)); sel.append(A[sub][ch]/best-1 if T[sub][ch]<=bud+1e-9 else np.nan)
        out[name]=dict(f1=float(np.mean(f1)),regret=float(np.nanmean(sel)*100),regret_med=float(np.nanmedian(sel)*100),viol=float(np.mean(viol)*100),n_sel=len(sel))
    return out
R['pareto']=unit('v2pareto',pareto)
# ---- significance: hybrid vs others (grouped folds) ----
def significance():
    P=pickle.load(open(f'{OUT}/protocols.pkl','rb')); H=pickle.load(open(f'{OUT}/v2_main.pkl','rb')); out={}
    for t in ('area','time'):
        df=P[(t,'grouped')]['df']; piv=df.pivot(index='fold',columns='model',values='acc'); hy=np.array([x['Hybrid']['acc'] for x in H[('A',t)]['grouped']]); piv['Hybrid']=hy
        oth=[c for c in piv.columns if c!='Hybrid']; ps=[stats.wilcoxon(piv['Hybrid'],piv[c],alternative='greater').pvalue if (piv['Hybrid']!=piv[c]).any() else 1.0 for c in oth]
        out[t]=dict(holm=dict(zip(oth,map(float,holm(ps)))),n=len(piv),friedman=float(stats.friedmanchisquare(*[piv[c].values for c in piv.columns]).pvalue),rank=piv.rank(axis=1,ascending=False).mean().to_dict())
    return out
R['sig']=unit('v2sig',significance)
pickle.dump(R,open(f'{OUT}/v2_c.pkl','wb')); print('ALL DONE')
