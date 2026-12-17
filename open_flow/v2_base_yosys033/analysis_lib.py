"""Open-flow v2 analyses: technology transfer, algorithm/coverage, repair/ports/ROM effects, conformal intervals, Pareto selection."""
import os, sys, json, time, math, pickle, warnings
import numpy as np, pandas as pd
from scipy import stats
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.linear_model import LinearRegression, LassoCV, Ridge
from sklearn.ensemble import GradientBoostingRegressor, AdaBoostRegressor, StackingRegressor
from sklearn.neighbors import KNeighborsRegressor, NearestNeighbors
from sklearn.neural_network import MLPRegressor
from sklearn.model_selection import KFold, RandomizedSearchCV, GroupKFold
from sklearn.metrics import r2_score
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
warnings.filterwarnings("ignore")
sys.path.insert(0,'.'); import mbist_generator as g
OUT='cache'; os.makedirs(OUT,exist_ok=True); SEED=42
NAND={'nangate45':0.798,'sky130hd':3.7536}
BUDGET=float(os.environ.get('OF_BUDGET','1e9')); T0=time.time()
class Budget(Exception): pass
def unit(name,fn):
    f=f'{OUT}/u_{name}.pkl'
    if os.path.exists(f): return pickle.load(open(f,'rb'))
    if time.time()-T0>BUDGET: raise Budget(name)
    r=fn(); pickle.dump(r,open(f,'wb')); print('[unit]',name,'done',flush=True); return r
COV={a:json.load(open('fault_coverage.json'))[g.ALGOS[a][0]]['c8']['mean']/100 for a in g.ALGOS}
def load():
    a=pd.read_csv('designs_nangate45.csv'); b=pd.read_csv('designs_sky130hd.csv')
    d=a.rename(columns={'area':'area_n'}).merge(b[['id','area']].rename(columns={'area':'area_s'}),on='id')
    d['ge_n']=d.area_n/NAND['nangate45']; d['ge_s']=d.area_s/NAND['sky130hd']; d['cov']=d.algo.map(COV)
    return d
def feats(d):
    X=d[g.KEYS].astype(float).copy(); X['nW']=d.algo.map(lambda a:g.algo_counts(a)[0]); X['nR']=d.algo.map(lambda a:g.algo_counts(a)[1])
    X['per_word']=X.nW*X.wp+X.nR; X['n_ram']=X.n_sram+X.n_rf; X['n_inc']=X.n_ram+X.n_rom; X['n_max']=np.ceil(X.n_ram/np.maximum(X.G,1))
    X['AW']=np.ceil(np.log2(X.D)); X['CW']=np.ceil(np.log2(X.W))
    X['work']=X.n_max*X.D*X.per_word; X['rom_work']=X.n_rom*X.D
    X['collar']=X.n_ram*(X.AW+X.W)*(X.wp+X.rp); X['cmp']=X.n_ram*X.W*X.rp
    X['repair_bits']=X.n_ram*(X.sr*(X.AW+1)+X.sc*(X.CW+1)); X['repair_cmp']=X.n_ram*X.sr*X.AW*(X.wp+X.rp)
    X['rom_bits']=X.n_rom*X.W; X['total']=X.n_inc+X.n_excl; X['rom_frac']=X.n_rom/np.maximum(X.n_inc,1)
    X['ctrl_state']=X.G*(X.AW+3)+(X.n_rom>0)*(X.AW+2); return X
RAW=g.KEYS
ENG={'area':list(feats(load().head(3)).columns),'time':['n_ram','n_rom','G','D','W','wp','rp','algo','nW','nR','per_word','n_max','work','rom_work']}
TGT={'area':'ge_n','time':'cycles'}
AX=dict(max_depth=7,learning_rate=0.0135,n_estimators=850,subsample=0.92,colsample_bytree=0.87,reg_alpha=0.15,reg_lambda=0.35)
AL=dict(AX); AL['learning_rate']=0.013
TX=dict(max_depth=4,learning_rate=0.0278,n_estimators=719,subsample=0.65,colsample_bytree=0.85,gamma=1.083e-4,reg_alpha=7.397e-4,reg_lambda=1.4e-4)
TL=dict(max_depth=10,learning_rate=0.015,n_estimators=1500,subsample=0.8,colsample_bytree=0.85,reg_alpha=0.05,reg_lambda=0.5)
NNKW=dict(hidden_layer_sizes=(128,64),activation='relu',solver='adam',learning_rate_init=0.0015,batch_size=128,early_stopping=True,n_iter_no_change=20,max_iter=500)
def xg(t,s=SEED): return XGBRegressor(**(AX if t=='area' else TX),random_state=s,n_jobs=1,tree_method='hist',max_bin=128)
def lg(t,s=SEED): return LGBMRegressor(**(AL if t=='area' else TL),subsample_freq=1,random_state=s,verbose=-1,n_jobs=1)
def nn(s=SEED): return MLPRegressor(**NNKW,random_state=s)
def stack(t,s=SEED):
    b=[('xgb',xg(t,s)),('lgbm',lg(t,s))]+([('nn',Pipeline([('sc',StandardScaler()),('m',nn(s))]))] if t=='area' else [])
    return StackingRegressor(b,GradientBoostingRegressor(random_state=s) if t=='area' else Ridge(alpha=1.0),cv=3,n_jobs=1)
def pipe(m,poly=False): return Pipeline(([('p',PolynomialFeatures(2,include_bias=False))] if poly else [])+[('sc',StandardScaler()),('m',m)])
def zoo(t,s=SEED):
    return {'LR':pipe(LinearRegression()),'PolyReg':pipe(LinearRegression(),True) if t=='time' else Pipeline([('p',PolynomialFeatures(2,include_bias=False)),('sc',StandardScaler()),('m',Ridge(alpha=1e-3))]),
            'LassoCV':pipe(LassoCV(cv=3,random_state=s)),'AdaBoost':pipe(AdaBoostRegressor(random_state=s)),'GBR':pipe(GradientBoostingRegressor(random_state=s)),
            'KNN':pipe(KNeighborsRegressor()),'NN':pipe(nn(s)),'XGBoost':pipe(xg(t,s)),'LightGBM':pipe(lg(t,s)),'Proposed':pipe(stack(t,s),t=='area' and False)}
def met(yl,pl):
    y,p=np.exp(yl),np.exp(pl); ape=np.abs(y-p)/y
    return dict(acc=float((ape<=.1).mean()*100),mape=float(ape.mean()*100),r2=float(r2_score(y,p)),lmae=float(np.abs(yl-pl).mean()),n=len(y))
def fe(m,Xtr,ytr,Xte,yte): m=clone(m).fit(Xtr,ytr); p=m.predict(Xte); return met(yte,p),p
def holm(p):
    p=np.asarray(p); o=np.argsort(p); m=len(p); adj=np.empty(m); run=0
    for r,i in enumerate(o): run=max(run,(m-r)*p[i]); adj[i]=min(1,run)
    return adj
def sig(df):
    piv=df.pivot(index='fold',columns='model',values='acc'); fr=stats.friedmanchisquare(*[piv[c].values for c in piv.columns])
    oth=[c for c in piv.columns if c!='Proposed']; ps=[stats.wilcoxon(piv['Proposed'],piv[c],alternative='greater').pvalue if (piv['Proposed']!=piv[c]).any() else 1.0 for c in oth]
    return dict(friedman_p=float(fr.pvalue),n=len(piv),holm=dict(zip(oth,map(float,holm(ps)))),rank=piv.rank(axis=1,ascending=False).mean().to_dict())
