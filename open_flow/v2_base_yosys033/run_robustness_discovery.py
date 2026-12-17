import sys; sys.path.insert(0,'.')
from analysis_lib import *
from hybrid import HY, Hybrid, drivers_area
from scipy.optimize import nnls
from sklearn.linear_model import Lasso
import itertools
d=load(); fast=pd.read_csv('designs_nangate45_fast.csv'); d=d.merge(fast,on='id',how='left'); d['ge_f']=d.area_fast/NAND['nangate45']
SW=d[d.kind=='sweep'].reset_index(drop=True); RD=d[d.kind=='random'].reset_index(drop=True)
FE=lambda D,t: feats(D)[ENG[t]]
R={}
def recipe():
    ok=d.dropna(subset=['ge_f']); ratio=ok.ge_f/ok.ge_n; o=dict(n=len(ok),ratio_mean=float(ratio.mean()),ratio_sd=float(ratio.std()),ratio_min=float(ratio.min()),ratio_max=float(ratio.max()))
    tr=SW; te=RD; y=te.ge_f.values
    h=HY('area',True).fit(tr,tr.ge_n.values); p=h.predict_lin(te); o['zero_shot_hyb']=met(np.log(y),np.log(p))
    m=zoo('area')['GBR']; m.fit(FE(tr,'area'),np.log(tr.ge_n.values)); pg=np.exp(m.predict(FE(te,'area'))); o['zero_shot_gbr']=met(np.log(y),np.log(pg))
    small=SW.dropna(subset=['ge_f']).reset_index(drop=True)
    for k in (2,4,8):
        a=[];ag=[]
        for rep in range(20):
            idx=np.random.default_rng(rep).permutation(len(small))[:k]; sub=small.iloc[idx]
            f=np.median(sub.ge_f.values/h.predict_lin(sub)); a.append(met(np.log(y),np.log(p*f))['acc'])
            fg=np.median(sub.ge_f.values/np.exp(m.predict(FE(sub,'area')))); ag.append(met(np.log(y),np.log(pg*fg))['acc'])
        o[f'shot{k}_hyb']=float(np.mean(a)); o[f'shot{k}_gbr']=float(np.mean(ag))
    hf=HY('area',True).fit(small,small.ge_f.values); o['refit_hyb']=met(np.log(y),np.log(hf.predict_lin(te))); o['n_refit']=len(small)
    return o
R['recipe']=unit('v3recipe',recipe)
def noise():
    o={}
    for s in (0.0,0.02,0.05,0.10):
        a={m:[] for m in ('Hybrid','GBR','Proposed')}; an={m:[] for m in a}
        for rep in range(5 if s>0 else 1):
            rng=np.random.default_rng(300+rep); yn=SW.ge_n.values*np.exp(rng.normal(0,s,len(SW))); trn=SW.copy(); trn['ge_n']=yn
            ytest_noisy=RD.ge_n.values*np.exp(rng.normal(0,s,len(RD)))
            h=HY('area',True).fit(trn,yn); p={'Hybrid':h.predict_lin(RD)}
            for nm in ('GBR','Proposed'):
                m=zoo('area')[nm]; m.fit(FE(trn,'area'),np.log(yn)); p[nm]=np.exp(m.predict(FE(RD,'area')))
            for nm in a: a[nm].append(met(np.log(RD.ge_n.values),np.log(p[nm]))['acc']); an[nm].append(met(np.log(ytest_noisy),np.log(p[nm]))['acc'])
        o[s]=dict(true={k:float(np.mean(v)) for k,v in a.items()},noisy={k:float(np.mean(v)) for k,v in an.items()})
    return o
R['noise']=unit('v3noise',noise)
def library(D):
    X=feats(D); V=pd.DataFrame({'n_sram':X.n_sram,'n_rf':X.n_rf,'n_rom':X.n_rom,'G':X.G,'AW':X.AW,'W':X.W,'wp':X.wp,'rp':X.rp,'sr':X.sr,'sc':X.sc,'nW':X.nW,'nR':X.nR,'rom_on':(X.n_rom>0)*1.0,'rep_on':((X.sr+X.sc)>0)*1.0})
    cols={'const':np.ones(len(D))}; names=list(V.columns)
    for r in (1,2,3):
        for c in itertools.combinations(names,r): cols['*'.join(c)]=np.prod([V[x].values for x in c],axis=0)
    return pd.DataFrame(cols)
def discover():
    Ltr=library(SW); Lte=library(RD); keep=[c for c in Ltr.columns if Ltr[c].std()>0 or c=='const']; Ltr=Ltr[keep]; Lte=Lte[keep]; y=SW.ge_n.values
    def fit(Xl,yl,alpha):
        Z=Xl.values/yl[:,None]; sc=np.maximum(Z.max(axis=0),1e-12); Zs=Z/sc
        ls=Lasso(alpha=alpha,positive=True,fit_intercept=False,max_iter=50000,tol=1e-6).fit(Zs,np.ones(len(yl))); act=np.where(ls.coef_>1e-8)[0]
        if len(act)==0: return None,None,None
        b,_=nnls(Zs[:,act],np.ones(len(yl))); return act,b,sc
    pred=lambda Xl,act,b,sc: np.maximum(Xl.values[:,act]@(b/sc[act]),1e-6)
    best=None
    for alpha in (1e-5,1e-4,1e-3,1e-2):
        accs=[]
        for tr,te in GroupKFold(5).split(Ltr,groups=SW.base_id):
            act,b,sc=fit(Ltr.iloc[tr],y[tr],alpha)
            if act is None: accs.append(0); continue
            p=pred(Ltr.iloc[te],act,b,sc); accs.append((np.abs(p-y[te])/y[te]<=.1).mean()*100)
        if best is None or np.mean(accs)>best[0]: best=(np.mean(accs),alpha)
    alpha=best[1]; act,b,sc=fit(Ltr,y,alpha); p=pred(Lte,act,b,sc); yr=RD.ge_n.values
    terms=sorted([(Ltr.columns[a],float(bb/s_)) for a,bb,s_ in zip(act,b,sc[act])],key=lambda t:-t[1]*Ltr[t[0]].mean())[:12]
    return dict(alpha=alpha,grouped_acc=float(best[0]),indep=met(np.log(yr),np.log(p)),n_terms=int(len(act)),n_library=int(Ltr.shape[1]),top_terms=terms)
R['discover']=unit('v3discover',discover)
def active():
    Dm=drivers_area(SW).values; Dm=Dm/np.maximum(Dm.max(axis=0),1e-9); n=len(SW); y=SW.ge_n.values; res={}
    def dopt(k):
        A=np.eye(Dm.shape[1])*1e-3; sel=[]
        for _ in range(k):
            Ai=np.linalg.inv(A); gain=np.einsum('ij,jk,ik->i',Dm,Ai,Dm); gain[sel]=-1; i=int(np.argmax(gain)); sel.append(i); A=A+np.outer(Dm[i],Dm[i])
        return sel
    Z=StandardScaler().fit_transform(FE(SW,'area'))
    def kcenter(k):
        sel=[int(np.argmin(np.linalg.norm(Z-Z.mean(0),axis=1)))]; dist=np.linalg.norm(Z-Z[sel[0]],axis=1)
        for _ in range(k-1): i=int(np.argmax(dist)); sel.append(i); dist=np.minimum(dist,np.linalg.norm(Z-Z[i],axis=1))
        return sel
    for k in (8,12,16,24,40):
        r={}; rnd=[]
        for rep in range(20):
            idx=np.random.default_rng(rep).permutation(n)[:k]; h=HY('area',True).fit(SW.iloc[idx],y[idx]); rnd.append(met(np.log(RD.ge_n.values),np.log(h.predict_lin(RD)))['acc'])
        r['random']=float(np.mean(rnd)); r['random_p10']=float(np.percentile(rnd,10))
        for nm,fn in (('dopt',dopt),('kcenter',kcenter)):
            idx=fn(k); h=HY('area',True).fit(SW.iloc[idx],y[idx]); r[nm]=met(np.log(RD.ge_n.values),np.log(h.predict_lin(RD)))['acc']
        res[k]=r
    return res
R['active']=unit('v3active',active)
pickle.dump(R,open(f'{OUT}/v3.pkl','wb')); print('ALL DONE')
