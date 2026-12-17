import sys; sys.path.insert(0,'.')
from analysis_lib import *
from hybrid import HY
import optuna; optuna.logging.set_verbosity(optuna.logging.WARNING)
d=load(); SW=d[d.kind=='sweep'].reset_index(drop=True); RD=d[d.kind=='random'].reset_index(drop=True)
FE=lambda D,t: feats(D)[ENG[t]]
R={}
# ---- tuned baselines (independent designs) ----
def tuned(t):
    X=FE(SW,t); y=np.log(SW[TGT[t]].values); gk=list(GroupKFold(3).split(X,y,SW.base_id.values)); o={}
    def obj(tr_):
        prm=dict(max_depth=tr_.suggest_int('max_depth',2,8),learning_rate=tr_.suggest_float('learning_rate',0.02,0.3,log=True),n_estimators=tr_.suggest_int('n_estimators',100,400),subsample=tr_.suggest_float('subsample',0.5,1.0),colsample_bytree=tr_.suggest_float('colsample_bytree',0.5,1.0),reg_lambda=tr_.suggest_float('reg_lambda',1e-3,10,log=True))
        e=[]
        for a,b in gk: m=XGBRegressor(**prm,random_state=SEED,n_jobs=1,tree_method='hist').fit(X.iloc[a],y[a]); e.append(np.abs(m.predict(X.iloc[b])-y[b]).mean())
        return float(np.mean(e))
    st=optuna.create_study(direction='minimize',sampler=optuna.samplers.TPESampler(seed=SEED)); st.optimize(obj,n_trials=30)
    mx=XGBRegressor(**st.best_params,random_state=SEED,n_jobs=1,tree_method='hist').fit(X,y); p=mx.predict(FE(RD,t)); o['XGBoost-Optuna']=met(np.log(RD[TGT[t]].values),p)
    gs=RandomizedSearchCV(GradientBoostingRegressor(random_state=SEED),dict(n_estimators=[100,200,300],max_depth=[2,3,4,5],learning_rate=[0.03,0.05,0.1,0.2],subsample=[0.6,0.8,1.0],min_samples_leaf=[1,2,4]),n_iter=20,cv=gk,scoring='neg_mean_absolute_error',random_state=SEED,n_jobs=1).fit(X,y)
    o['GBR-Tuned']=met(np.log(RD[TGT[t]].values),gs.predict(FE(RD,t))); return o
for t in ('area','time'): R[('tuned',t)]=unit(f'v2tuned_{t}',lambda t=t:tuned(t))
# ---- technology transfer (area) ----
def transfer():
    o={}
    for src,dst,gs,gd in (('n','s','ge_n','ge_s'),('s','n','ge_s','ge_n')):
        nsrc=NAND['nangate45' if src=='n' else 'sky130hd']; ndst=NAND['nangate45' if dst=='n' else 'sky130hd']
        asrc,adst=('area_n','area_s') if src=='n' else ('area_s','area_n')
        y_true=RD[adst].values; r={}
        # naive: um^2 model trained on source node, applied unchanged
        m=zoo('area')['GBR']; m.fit(FE(SW,'area'),np.log(SW[asrc].values)); pn=np.exp(m.predict(FE(RD,'area'))); r['naive_um2_GBR']=met(np.log(y_true),np.log(pn))
        # gate-equivalent models
        h=HY('area',True).fit(SW,SW[gs].values); ph=h.predict_lin(RD)*ndst; r['GE_Hybrid']=met(np.log(y_true),np.log(ph))
        m=zoo('area')['GBR']; m.fit(FE(SW,'area'),np.log(SW[gs].values)); pg=np.exp(m.predict(FE(RD,'area')))*ndst; r['GE_GBR']=met(np.log(y_true),np.log(pg))
        # few-shot calibration with k designs measured on the target node (taken from sweeps, not from the test set)
        for k in (4,8,16):
            fs=[]
            for rep in range(10):
                idx=np.random.default_rng(rep).permutation(len(SW))[:k]; sub=SW.iloc[idx]
                f=np.median(sub[adst].values/(h.predict_lin(sub)*ndst)); fs.append(met(np.log(y_true),np.log(ph*f))['acc'])
            r[f'GE_Hybrid_fewshot{k}']=float(np.mean(fs))
        # in-node reference
        hi=HY('area',True).fit(SW,SW[asrc].values if False else SW[gd].values); r['same_node_ref']=met(np.log(y_true),np.log(hi.predict_lin(RD)*ndst))
        o[f'{src}->{dst}']=r
    return o
R['transfer']=unit('v2transfer',transfer)
# ---- conformal + OOD ----
def conformal():
    o={}
    for t in ('area','time'):
        y=SW[TGT[t]].values; oof=np.full(len(y),np.nan); oofg=np.full(len(y),np.nan)
        for tr,te in GroupKFold(5).split(SW,groups=SW.base_id):
            oof[te]=HY(t,True).fit(SW.iloc[tr],y[tr]).predict_lin(SW.iloc[te])
            m=zoo(t)['GBR']; m.fit(FE(SW.iloc[tr],t),np.log(y[tr])); oofg[te]=np.exp(m.predict(FE(SW.iloc[te],t)))
        def q(p): r=np.abs(np.log(y)-np.log(p)); n=len(r); return float(np.quantile(r,min(1,np.ceil((n+1)*0.9)/n)))
        qh,qg=q(oof),q(oofg); h=HY(t,True).fit(SW,y); ph=h.predict_lin(RD); m=zoo(t)['GBR']; m.fit(FE(SW,t),np.log(y)); pg=np.exp(m.predict(FE(RD,t))); yr=RD[TGT[t]].values
        cov=lambda p,qq,yy:float((np.abs(np.log(yy)-np.log(p))<=qq).mean()*100)
        o[t]=dict(q_hybrid=qh,q_gbr=qg,cov_hybrid=cov(ph,qh,yr),cov_gbr=cov(pg,qg,yr),width_hybrid=float((np.exp(qh)-np.exp(-qh))*100/2),width_gbr=float((np.exp(qg)-np.exp(-qg))*100/2))
        # OOD flagging: kNN distance in standardized engineered-feature space
        Z=StandardScaler().fit(FE(SW,t)); Xs=Z.transform(FE(SW,t)); nn5=NearestNeighbors(n_neighbors=6).fit(Xs)
        # leave-group-out distance: distance to nearest neighbours from other bases
        dist=[]
        for i in range(len(Xs)):
            msk=SW.base_id.values!=SW.base_id.values[i]; dd=np.sort(np.linalg.norm(Xs[msk]-Xs[i],axis=1))[:5].mean(); dist.append(dd)
        thr=float(np.quantile(dist,0.95)); ALL=d.reset_index(drop=True); XA=feats(ALL); sc={'largest_count':XA.n_inc>XA.n_inc.quantile(.8),'deepest_D512':ALL.D==512,'with_ROM_ge2':ALL.n_rom>=2,'most_spares':(ALL.sr==4)|(ALL.sc==2)}
        fl={}
        for s,mask in sc.items():
            tr=ALL[~mask.values]; te=ALL[mask.values]; Zs=StandardScaler().fit(FE(tr,t)); a=Zs.transform(FE(tr,t)); b=Zs.transform(FE(te,t))
            ref=[np.sort(np.linalg.norm(a[(tr.base_id.values!=tr.base_id.values[i])]-a[i],axis=1))[:5].mean() for i in range(0,len(a),3)]; th=float(np.quantile(ref,0.95))
            dte=np.array([np.sort(np.linalg.norm(a-b[i],axis=1))[:5].mean() for i in range(len(b))]); flagged=dte>th
            m=zoo(t)['GBR']; m.fit(FE(tr,t),np.log(tr[TGT[t]].values)); p=np.exp(m.predict(FE(te,t))); ape=np.abs(p-te[TGT[t]].values)/te[TGT[t]].values
            fl[s]=dict(n=len(te),flag_pct=float(flagged.mean()*100),acc_flag=float((ape[flagged]<=.1).mean()*100) if flagged.any() else None,acc_unflag=float((ape[~flagged]<=.1).mean()*100) if (~flagged).any() else None)
        # in-distribution false-flag rate on RD
        dRD=np.array([np.sort(np.linalg.norm(Xs-Z.transform(FE(RD,t))[i],axis=1))[:5].mean() for i in range(len(RD))]); o[t]['ood']=fl; o[t]['false_flag_pct']=float((dRD>thr).mean()*100)
    return o
R['conformal']=unit('v2conformal',conformal)
pickle.dump(R,open(f'{OUT}/v2_b.pkl','wb')); print('ALL DONE')
