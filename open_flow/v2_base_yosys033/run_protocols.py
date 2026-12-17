import sys; sys.path.insert(0,'.')
from analysis_lib import *
d=load(); SW=d[d.kind=='sweep'].reset_index(drop=True); RD=d[d.kind=='random'].reset_index(drop=True)
res={}
for t in ('area','time'):
    cols=ENG[t]; X=feats(SW)[cols]; y=np.log(SW[TGT[t]].values); Xr=feats(RD)[cols]; yr=np.log(RD[TGT[t]].values)
    # protocol splits
    splits={'random':[(0,tr,te) for tr,te in KFold(5,shuffle=True,random_state=SEED).split(X)],'grouped':[]}
    ug=np.unique(SW.base_id)
    for rep in range(2):
        perm=np.random.default_rng(SEED+rep).permutation(ug); fo={gid:i%5 for i,gid in enumerate(perm)}; f=np.array([fo[x] for x in SW.base_id])
        for k in range(5): splits['grouped'].append((rep,np.where(f!=k)[0],np.where(f==k)[0]))
    for kind,sp in splits.items():
        rows=[]; oof={m:np.full(len(y),np.nan) for m in ('Proposed','GBR','XGBoost')}
        for i,(rep,tr,te) in enumerate(sp):
            def run(i=i,rep=rep,tr=tr,te=te):
                r_,p_=[],{}
                for n,m in zoo(t).items():
                    mt,p=fe(m,X.iloc[tr],y[tr],X.iloc[te],y[te]); r_.append(dict(fold=i,rep=rep,model=n,**mt)); p_[n]=p
                return r_,p_
            r_,p_=unit(f'{t}_{kind}_f{i}',run); rows+=r_
            for n in oof:
                if rep==0: oof[n][te]=p_[n]
        df=pd.DataFrame(rows); res[(t,kind)]=dict(df=df,summ=df.groupby('model')[['acc','mape','r2','lmae']].agg(['mean','std']),sig=sig(df),oof=oof)
    def runi():
        o={}
        for n,m in zoo(t).items(): o[n]=fe(m,X,y,Xr,yr)
        return o
    ind=unit(f'{t}_indep',runi); res[(t,'indep')]=ind
pickle.dump(res,open(f'{OUT}/protocols.pkl','wb')); print('ALL DONE')
