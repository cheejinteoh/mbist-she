import sys; sys.path.insert(0,'.')
from analysis_lib import *
from scipy.optimize import nnls
def drivers_area(d):
    X=feats(d); f=pd.DataFrame(index=d.index)
    f['const']=1.0; f['ctrl']=X.G; f['ctrl_AW']=X.G*X.AW; f['ctrl_algo']=X.G*X.per_word
    f['addr_mux']=X.n_ram*X.AW*(X.wp+X.rp); f['data_mux']=X.n_ram*X.W*X.wp; f['mask']=X.n_rf*X.W*X.wp
    f['cmp']=X.n_ram*X.W*X.rp; f['flags']=X.n_ram; f['ram_sel']=X.n_ram*(X.G>0)*np.log2(np.maximum(X.n_ram/np.maximum(X.G,1),1)+1)
    f['rr_regs']=X.n_ram*X.sr*(X.AW+1); f['rr_cmp']=X.n_ram*X.sr*X.AW*(X.wp+X.rp); f['rr_alloc']=X.n_ram*X.sr
    f['rc_regs']=X.n_ram*X.sc*(X.CW+1); f['rc_dec']=X.n_ram*X.sc*X.W; f['rc_pri']=X.n_ram*X.W*(X.sc>0)
    f['rom_misr']=X.n_rom*X.W; f['rom_mux']=X.n_rom*X.AW; f['rom_ctrl']=(X.n_rom>0)*(X.AW+1.0); f['rom_n']=X.n_rom
    return f
def drivers_time(d):
    X=feats(d); f=pd.DataFrame(index=d.index); f['ram_work']=X.work; f['ram_n']=X.n_max*(X.n_ram>0); f['const']=1.0*(X.n_ram>0)
    f['rom_work']=X.rom_work; f['rom_n']=X.n_rom; return f
class HybridT(BaseEstimator,RegressorMixin):
    """Test time: max over the RAM-controller schedule and the ROM-controller schedule, each non-negative linear in its work terms."""
    def __init__(self,resid=True,seed=SEED): self.resid=resid; self.seed=seed
    def _f(self,d):
        X=feats(d); R=pd.DataFrame({'w':X.work,'n':X.n_max*(X.n_ram>0),'c':(X.n_ram>0)*1.0}); O=pd.DataFrame({'w':X.rom_work,'n':X.n_rom,'c':(X.n_rom>0)*1.0}); return X,R,O
    def fit(self,d,y):
        X,R,O=self._f(d); ri=((X.n_rom==0)&(X.n_ram>0)).values; oi=((X.n_ram==0)&(X.n_rom>0)).values
        w=1.0/np.maximum(y,1e-9)
        self.cr_,_=nnls(R.values[ri]*w[ri,None],np.ones(ri.sum()))
        self.co_,_=nnls(O.values[oi]*w[oi,None],np.ones(oi.sum())) if oi.sum()>=3 else (np.array([1.0,4.0,4.0]),0)
        base=self._base(R,O); self.rm_=None
        if self.resid: self.rm_=GradientBoostingRegressor(n_estimators=150,max_depth=3,learning_rate=0.05,subsample=0.8,random_state=self.seed).fit(X[ENG['time']],np.log(y/base))
        return self
    def _base(self,R,O): return np.maximum(np.maximum(R.values@self.cr_*(R.c.values>0),O.values@self.co_*(O.c.values>0)),1.0)
    def predict_lin(self,d):
        X,R,O=self._f(d); b=self._base(R,O); return b*np.exp(self.rm_.predict(X[ENG['time']])) if self.rm_ is not None else b
class Hybrid(BaseEstimator,RegressorMixin):
    """Structure-aware hybrid: non-negative linear model on hardware cost drivers (linear domain) x boosted residual on log ratio."""
    def __init__(self,task='area',resid=True,seed=SEED): self.task=task; self.resid=resid; self.seed=seed
    def _D(self,d): return (drivers_area if self.task=='area' else drivers_time)(d)
    def fit(self,d,y_lin):
        D=self._D(d); self.cols_=list(D.columns); w=1.0/np.maximum(y_lin,1e-9)    # relative-error weighting
        self.coef_,_=nnls((D.values*w[:,None]),np.ones(len(D)))
        base=np.maximum(D.values@self.coef_,1e-6); self.resid_m_=None
        if self.resid:
            F=feats(d)[ENG[self.task]]
            self.resid_m_=GradientBoostingRegressor(n_estimators=150,max_depth=3,learning_rate=0.05,subsample=0.8,random_state=self.seed).fit(F,np.log(y_lin/base))
        return self
    def predict_lin(self,d):
        D=self._D(d); base=np.maximum(D.values@self.coef_,1e-6)
        return base*np.exp(self.resid_m_.predict(feats(d)[ENG[self.task]])) if self.resid_m_ is not None else base
def HY(task,resid=True): return HybridT(resid) if task=='time' else Hybrid('area',resid)
if __name__=="__main__":
    d=load(); SW=d[d.kind=='sweep'].reset_index(drop=True); RD=d[d.kind=='random'].reset_index(drop=True)
    for t in ('area','time'):
        y=SW[TGT[t]].values; yr=RD[TGT[t]].values
        for resid in (False,True):
            h=HY(t,resid).fit(SW,y); p=h.predict_lin(RD); ape=np.abs(p-yr)/yr
            ug=np.unique(SW.base_id); accs=[]
            for k,(tr,te) in enumerate(GroupKFold(5).split(SW,groups=SW.base_id)):
                hh=HY(t,resid).fit(SW.iloc[tr],y[tr]); pp=hh.predict_lin(SW.iloc[te]); accs.append((np.abs(pp-y[te])/y[te]<=.1).mean()*100)
            print(t,'resid' if resid else 'linear-only','indep acc %.1f mape %.1f | grouped-cv acc %.1f'%((ape<=.1).mean()*100,ape.mean()*100,np.mean(accs)))
        pass
