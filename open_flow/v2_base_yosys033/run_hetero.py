import sys,json; sys.path.insert(0,'.')
from analysis_lib import *
from hybrid import drivers_area
import mbist_generator_mixed as g3
from scipy.optimize import nnls
d=load(); SW=d[d.kind=='sweep'].reset_index(drop=True)
H=pd.read_csv('designs_hetero.csv'); H['c']=H.design.map(json.loads); H['ge_h']=H.area/NAND['nangate45']
def to_c(r):
    return dict(rams=[('S',int(r.D),int(r.W))]*int(r.n_sram)+[('R',int(r.D),int(r.W))]*int(r.n_rf),roms=[(int(r.D),int(r.W))]*int(r.n_rom),G=int(r.G) if r.n_sram+r.n_rf else 0,wp=int(r.wp),rp=int(r.rp),algo=int(r.algo),sr=int(r.sr),sc=int(r.sc))
clog=lambda x:float(np.ceil(np.log2(x)))
NAMES=['const','ctrl','ctrl_AW','ctrl_algo','addr_mux','data_mux','mask','cmp','flags','rr_regs','rr_cmp','rr_alloc','rc_regs','rc_dec','rc_pri','rom_misr','rom_mux','rom_ctrl','rom_n']
def drv(c):
    R=c['rams']; O=c['roms']; wp,rp,sr,sc,G=c['wp'],c['rp'],c['sr'],c['sc'],c['G']; pw=g3.per_word(c['algo'],wp); f=dict.fromkeys(NAMES,0.0); f['const']=1.0
    groups=[[] for _ in range(G)]
    for k,r in enumerate(R): groups[k%G].append(r)
    f['ctrl']=float(G); f['ctrl_AW']=sum(max(clog(r[1]) for r in grp) for grp in groups); f['ctrl_algo']=G*pw
    for t,D,W in R:
        AW=clog(D); CW=clog(W); f['addr_mux']+=AW*(wp+rp); f['data_mux']+=W*wp; f['mask']+=(W*wp if t=='R' else 0); f['cmp']+=W*rp; f['flags']+=1
        f['rr_regs']+=sr*(AW+1); f['rr_cmp']+=sr*AW*(wp+rp); f['rr_alloc']+=sr; f['rc_regs']+=sc*(CW+1); f['rc_dec']+=sc*W; f['rc_pri']+=W*(sc>0)
    for D,W in O: f['rom_misr']+=W; f['rom_mux']+=clog(D); f['rom_n']+=1
    if O: f['rom_ctrl']=max(clog(D) for D,W in O)+1
    return f
def Dm(cs): return pd.DataFrame([drv(c) for c in cs])
def tdrv(c):
    pw=g3.per_word(c['algo'],c['wp']); G=c['G']; R=c['rams']; O=c['roms']
    if R:
        groups=[[] for _ in range(G)]
        for k,r in enumerate(R): groups[k%G].append(r)
        work=max(sum(r[1] for r in grp)*pw for grp in groups); nmax=max(len(grp) for grp in groups)
    else: work=nmax=0
    return dict(rw=work,rn=nmax,rc=1.0 if R else 0.0,ow=sum(D for D,W in O),on=len(O),oc=1.0 if O else 0.0)
cS=[to_c(r) for r in SW.itertuples()]
old=drivers_area(SW); new=Dm(cS); common=[n for n in NAMES if n in old.columns]; print('driver equivalence max abs diff:',float(np.abs(old[common].values-new[common].values).max()))
def fit_struct(X,y):
    w=1/y; b,_=nnls(X.values*w[:,None],np.ones(len(y))); return b
yS=SW.ge_n.values; b=fit_struct(new,yS)
cH=list(H.c); XH=Dm(cH); pH=np.maximum(XH.values@b,1e-6); yH=H['ge_h'].values
res={}; res['struct_area']=met(np.log(yH),np.log(pH)); res['n']=len(H)
def agg(c):
    R=c['rams']; O=c['roms']; allm=[(r[1],r[2]) for r in R]+list(O)
    return dict(n_sram=sum(r[0]=='S' for r in R),n_rf=sum(r[0]=='R' for r in R),n_rom=len(O),n_excl=0,G=c['G'],D=float(np.mean([m[0] for m in allm])),W=float(np.mean([m[1] for m in allm])),wp=c['wp'],rp=c['rp'],algo=c['algo'],sr=c['sr'],sc=c['sc'])
aH=pd.DataFrame([agg(c) for c in cH]); aH['id']=-1
for n in ('GBR','Proposed','XGBoost','PolyReg'):
    m=zoo('area')[n]; m.fit(feats(SW)[ENG['area']],np.log(yS)); p=np.exp(m.predict(feats(aH)[ENG['area']])); res[n]=met(np.log(yH),np.log(p))
oof=np.zeros(len(H))
for tr,te in KFold(5,shuffle=True,random_state=SEED).split(aH):
    m=zoo('area')['GBR']; m.fit(feats(aH.iloc[tr])[ENG['area']],np.log(yH[tr])); oof[te]=np.exp(m.predict(feats(aH.iloc[te])[ENG['area']]))
res['GBR_trained_on_hetero_cv']=met(np.log(yH),np.log(oof))
for k in (10,20,40):
    a=[]
    for rep in range(10):
        idx=np.random.default_rng(rep).permutation(len(H)); tr,te=idx[:k],idx[k:]
        bb=fit_struct(XH.iloc[tr],yH[tr]); pp=np.maximum(XH.iloc[te].values@bb,1e-6); a.append(met(np.log(yH[te]),np.log(pp))['acc'])
    res[f'struct_hetero_only_{k}']=float(np.mean(a))
TS=pd.DataFrame([tdrv(c) for c in cS]); yT=SW.cycles.values.astype(float); ri=((SW.n_rom==0)&(SW.n_sram+SW.n_rf>0)).values; oi=((SW.n_sram+SW.n_rf==0)&(SW.n_rom>0)).values
w=1/yT; cr,_=nnls(TS[['rw','rn','rc']].values[ri]*w[ri,None],np.ones(ri.sum())); co,_=nnls(TS[['ow','on','oc']].values[oi]*w[oi,None],np.ones(oi.sum()))
TH=pd.DataFrame([tdrv(c) for c in cH]); pt=np.maximum(np.maximum(TH[['rw','rn','rc']].values@cr*(TH.rc.values>0),TH[['ow','on','oc']].values@co*(TH.oc.values>0)),1.0); yTH=H.cycles.values.astype(float)
res['struct_time']=met(np.log(yTH),np.log(pt))
for n in ('GBR','Proposed','XGBoost'):
    m=zoo('time')[n]; m.fit(feats(SW)[ENG['time']],np.log(yT)); p=np.exp(m.predict(feats(aH)[ENG['time']])); res[n+'_time']=met(np.log(yTH),np.log(p))
pickle.dump(res,open('cache/hetero.pkl','wb'))
print({k:(round(v['acc'],1),round(v['mape'],1)) if isinstance(v,dict) else round(v,1) if isinstance(v,float) else v for k,v in res.items()})
