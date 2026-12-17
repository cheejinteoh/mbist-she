import sys; sys.path.insert(0,'.')
import pickle, json, numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from analysis_lib import *; from hybrid import HY, drivers_area
P=pickle.load(open('cache/protocols.pkl','rb')); A=pickle.load(open('cache/v2_main.pkl','rb')); B=pickle.load(open('cache/v2_b.pkl','rb')); C=pickle.load(open('cache/v2_c.pkl','rb'))
d=load(); SW=d[d.kind=='sweep'].reset_index(drop=True); RD=d[d.kind=='random'].reset_index(drop=True)
plt.rcParams.update({'font.size':10,'axes.labelsize':10,'legend.fontsize':9,'figure.dpi':300,'savefig.bbox':'tight'})
M={}; f1=lambda x:f'{x:.1f}'
def put(k,v): M[k]=v
# protocol macros
for t in ('area','time'):
    T='A' if t=='area' else 'T'
    for kind,kk in (('random','Rnd'),('grouped','Grp')):
        s=P[(t,kind)]['summ']['acc']
        for m,mm in (('Proposed','Stack'),('GBR','Gbr'),('XGBoost','Xgb'),('LightGBM','Lgb'),('NN','Nn'),('PolyReg','Poly'),('LR','Lr')):
            put(f'v{T}{kk}{mm}',f"{s.loc[m,'mean']:.1f}")
        h=[x for x in A[('A',t)][kind]]
        for m,mm in (('Hybrid','Hyb'),('Structural','Str')): put(f'v{T}{kk}{mm}',f"{np.mean([x[m]['acc'] for x in h]):.1f}")
    ind=A[('indep',t)]
    for m,mm in (('Hybrid','Hyb'),('Structural','Str'),('GBR','Gbr'),('XGBoost','Xgb'),('PolyReg','Poly'),('Proposed','Stack')): put(f'v{T}Ind{mm}',f1(ind[m][0]['acc'])); put(f'v{T}IndMape{mm}',f1(ind[m][0]['mape']))
    put(f'v{T}IndLmaeHyb',f"{ind['Hybrid'][0]['lmae']:.3f}")
    for k,v in B[('tuned',t)].items(): put(f"v{T}Tuned{k.replace('-','')}",f1(v['acc']))
    sg=C['sig'][t]; put(f'v{T}HolmMax',f"{max(sg['holm'].values()):.3f}"); put(f'v{T}FriedP',f"{sg['friedman']:.0e}".replace('e-','\\times10^{-')+'}' )
    lc=A[('C',t)]
    for n in (20,40,80,272):
        for m,mm in (('Hybrid','Hyb'),('GBR','Gbr'),('Proposed','Stack')): put(f'v{T}LC{n}{mm}',f1(lc[n][m]))
# extrapolation / LOAO macros
tag={'largest_count':'Big','deepest_D512':'Deep','widest_W32':'Wide','most_spares':'Spare','two_ports_both':'Port','with_ROM_ge2':'Rom','LOAO_MATS+':'LoaoA','LOAO_MarchC-':'LoaoB','LOAO_MarchC+':'LoaoC','LOAO_MarchB':'LoaoD'}
for t in ('area','time'):
    T='A' if t=='area' else 'T'
    for s,v in A[('D',t)].items():
        put(f'v{T}X{tag[s]}N',str(v['n']))
        for m,mm in (('Hybrid','Hyb'),('GBR','Gbr'),('Proposed','Stack'),('XGBoost','Xgb')): put(f'v{T}X{tag[s]}{mm}',f1(v[m]['acc']))
# transfer
for k,kk in (('n->s','NS'),('s->n','SN')):
    r=B['transfer'][k]
    put(f'vTr{kk}Naive',f1(r['naive_um2_GBR']['acc'])); put(f'vTr{kk}NaiveMape',f1(r['naive_um2_GBR']['mape'])); put(f'vTr{kk}GeGbr',f1(r['GE_GBR']['acc'])); put(f'vTr{kk}GeHyb',f1(r['GE_Hybrid']['acc'])); put(f'vTr{kk}GeHybMape',f1(r['GE_Hybrid']['mape']))
    put(f'vTr{kk}Shot4',f1(r['GE_Hybrid_fewshot4']['acc'] if isinstance(r['GE_Hybrid_fewshot4'],dict) else r['GE_Hybrid_fewshot4'])); put(f'vTr{kk}Ref',f1(r['same_node_ref']['acc']))
lr=np.log(d.ge_s/d.ge_n); put('vGeRatio',f"{np.exp(lr.mean()):.2f}"); put('vGeRatioSd',f"{lr.std()*100:.1f}"); put('vAreaRatio',f"{(d.area_s/d.area_n).mean():.2f}"); put('vAreaRatioSd',f"{(d.area_s/d.area_n).std():.2f}"); put('vNandRatio',f"{NAND['sky130hd']/NAND['nangate45']:.2f}"); put('vGeCorr',f"{np.corrcoef(np.log(d.ge_n),np.log(d.ge_s))[0,1]:.4f}")
# conformal / ood
for t in ('area','time'):
    T='A' if t=='area' else 'T'; c=B['conformal'][t]
    put(f'v{T}CovHyb',f1(c['cov_hybrid'])); put(f'v{T}CovGbr',f1(c['cov_gbr'])); put(f'v{T}WidHyb',f"{c['width_hybrid']:.1f}"); put(f'v{T}WidGbr',f"{c['width_gbr']:.0f}"); put(f'v{T}FalseFlag',f"{c['false_flag_pct']:.0f}")
    for s,kk in (('largest_count','Big'),('deepest_D512','Deep'),('with_ROM_ge2','Rom'),('most_spares','Spare')):
        v=c['ood'][s]; put(f'v{T}Ood{kk}Flag',f"{v['flag_pct']:.0f}"); put(f'v{T}Ood{kk}AccF',f"{v['acc_flag']:.0f}" if v['acc_flag'] is not None else '--'); put(f'v{T}Ood{kk}AccU',f"{v['acc_unflag']:.0f}" if v['acc_unflag'] is not None else '--')
pf=C['pareto']; put('vParHybF',f"{pf['Hybrid']['f1']:.2f}"); put('vParGbrF',f"{pf['GBR']['f1']:.2f}"); put('vParHybReg',f"{pf['Hybrid']['regret']:.1f}"); put('vParGbrReg',f"{pf['GBR']['regret']:.1f}"); put('vParViol',f"{max(pf['Hybrid']['viol'],pf['GBR']['viol']):.0f}")
put('vN',str(len(d))); put('vNSweep',str(len(SW))); put('vNRand',str(len(RD))); put('vNBase',str(SW.base_id.nunique()))
put('vAreaMinN',f"{d.area_n.min():.0f}"); put('vAreaMaxN',f"{d.area_n.max():,.0f}".replace(',','{,}'))
open('paper_numbers.tex','w').write('% auto-generated\n'+''.join('\\newcommand{\\of%s}{%s}\n'%(k,v) for k,v in M.items())); print(len(M),'macros')
# ---- tables as tex fragments ----
cov=json.load(open('fault_coverage.json')); cls=['SAF','TF','AF','RDF','DRDF','CFin','CFid','CFst']
rows=[]
for a,(nm,_) in g.ALGOS.items():
    nw,nr=g.algo_counts(a); c=cov[nm]['c8']; eff=C['effects']
    rows.append(f"{nm} & {nw+nr}N & "+" & ".join(f"{c[k]:.0f}" for k in cls)+f" & {c['mean']:.1f} \\\\")
open('tab_cov.tex','w').write('\n'.join(rows))
eff=C['effects']; names={'rp':'Read ports 1$\\to$2','wp':'Write ports 1$\\to$2','sr':'Spare rows','sc':'Spare columns','n_rom':'ROMs 0$\\to$1','algo':'Algorithm','D':'Depth 64$\\to$512','W':'Width 8$\\to$32','G':'Controllers 1$\\to$3'}
an={0:'MATS+',1:'March C-',2:'March C+',3:'March B'}; lines=[]
for _,r in eff.iterrows():
    k=r.knob; lab=names[k] if k!='algo' else f"Algorithm {an[int(r.frm)]}$\\to${an[int(r.to)]}"
    if k in('sr','sc'): lab=f"{names[k]} 0$\\to${int(r.to)}"
    lines.append(f"{lab} & {int(r.n)} & {r.dA_med:+.0f} ({r.dA_lo:+.0f}, {r.dA_hi:+.0f}) & {r.dT_med:+.0f} & {r.dCov:+.0f} \\\\")
open('tab_effects.tex','w').write('\n'.join(lines))
h=HY('area',True).fit(SW,SW.ge_n.values); lab={'const':'fixed','ctrl':'per controller','ctrl_AW':'per controller address bit','ctrl_algo':'per controller micro-op/word','addr_mux':'collar address mux (per bit/port)','data_mux':'collar data mux (per bit/write port)','mask':'RF write mask (per bit/port)','cmp':'comparator (per bit/read port)','flags':'per tested RAM (fail flag)','ram_sel':'RAM select decode','rr_regs':'row-repair register (per bit)','rr_cmp':'row-repair comparator (per bit/port)','rr_alloc':'row-repair allocation (per entry)','rc_regs':'column-repair register (per bit)','rc_dec':'column-repair decode (per bit)','rc_pri':'column priority encoder (per bit)','rom_misr':'ROM signature register (per bit)','rom_mux':'ROM address mux (per bit)','rom_ctrl':'ROM controller (per address bit)','rom_n':'per ROM'}
rows=[f"{lab[c]} & {v:.2f} \\\\" for c,v in zip(h.cols_,h.coef_) if v>1e-6]; open('tab_coef.tex','w').write('\n'.join(rows)); print(len(rows),'coef rows')
# ---- figures ----
fig,ax=plt.subplots(1,2,figsize=(8.2,3.1)); ns=[20,40,80,160,272]
for k,(t,tt) in enumerate((('area','(a) Area'),('time','(b) Test time'))):
    lc=A[('C',t)]
    for m,c,lbl,mk in (('Hybrid','#d95f02','Structure-aware hybrid','o'),('GBR','#1b9e77','GBR','s'),('Proposed','#7570b3','Stacked ensemble','^'),('XGBoost','#999999','XGBoost','v')):
        ax[k].plot(ns,[lc[n][m] for n in ns],marker=mk,color=c,label=lbl,lw=1.6,ms=5)
    ax[k].set_xscale('log'); ax[k].set_xticks(ns); ax[k].set_xticklabels(ns); ax[k].set_xlabel('Training designs'); ax[k].set_ylabel('Accuracy within ±10% (%)'); ax[k].set_title(tt); ax[k].grid(alpha=.25); ax[k].set_ylim(0,104)
ax[0].legend(loc='lower right',frameon=False); fig.tight_layout(); fig.savefig('fig_learning.pdf'); plt.close(fig)
fig,ax=plt.subplots(1,2,figsize=(8.2,3.2))
ax[0].scatter(d.ge_n,d.ge_s,s=8,alpha=.5,color='#2b6cb0'); lim=[d.ge_n.min()*.8,d.ge_n.max()*1.2]; ax[0].plot(lim,lim,'k--',lw=.8); ax[0].set_xscale('log'); ax[0].set_yscale('log')
ax[0].set_xlabel('Area in gate equivalents, 45 nm'); ax[0].set_ylabel('Area in gate equivalents, 130 nm'); ax[0].set_title('(a) Same design, two technologies'); ax[0].grid(alpha=.25)
labs=['Naive\n(µm² model)','GE, GBR','GE, hybrid','GE, hybrid\n+4 designs']; x=np.arange(4); w=.38
for i,(k,col,nm) in enumerate((('n->s','#d95f02','45→130 nm'),('s->n','#1b9e77','130→45 nm'))):
    r=B['transfer'][k]; v=[r['naive_um2_GBR']['acc'],r['GE_GBR']['acc'],r['GE_Hybrid']['acc'],r['GE_Hybrid_fewshot4']]
    ax[1].bar(x+(i-.5)*w,v,w,color=col,label=nm)
    for xx,vv in zip(x+(i-.5)*w,v): ax[1].text(xx,vv+1.5,f'{vv:.0f}',ha='center',fontsize=8)
ax[1].set_xticks(x); ax[1].set_xticklabels(labs,fontsize=8.5); ax[1].set_ylabel('Accuracy within ±10% (%)'); ax[1].set_ylim(0,112); ax[1].set_title('(b) Train on one node, test on the other'); ax[1].legend(frameon=False,loc='upper left'); ax[1].grid(axis='y',alpha=.25)
fig.tight_layout(); fig.savefig('fig_transfer.pdf'); plt.close(fig)
# pareto scatter
Ah=HY('area',True).fit(SW,SW.ge_n.values).predict_lin(RD); Th=HY('time',True).fit(SW,SW.cycles.values).predict_lin(RD)
def front(a,t,c):
    idx=[]
    for i in range(len(a)):
        if not any(j!=i and a[j]<=a[i] and t[j]<=t[i] and c[j]>=c[i] and (a[j]<a[i] or t[j]<t[i] or c[j]>c[i]) for j in range(len(a))): idx.append(i)
    return idx
tf=front(RD.ge_n.values,RD.cycles.values.astype(float),RD['cov'].values); pf=front(Ah,Th,RD['cov'].values)
fig,ax=plt.subplots(figsize=(4.8,3.5)); sc=ax.scatter(RD.cycles,RD.ge_n,c=RD['cov']*100,cmap='viridis',s=16,vmin=60,vmax=100,alpha=.85)
ax.scatter(RD.cycles.values[tf],RD.ge_n.values[tf],s=90,facecolors='none',edgecolors='#d95f02',lw=1.5,label='True Pareto set (area, time, coverage)'); ax.scatter(Th[pf],Ah[pf],marker='x',s=28,color='k',lw=1,label='Predicted Pareto set (hybrid)')
ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlabel('Test cycles'); ax.set_ylabel('MBIST area (gate equivalents)'); cb=fig.colorbar(sc); cb.set_label('Fault coverage (%)'); ax.legend(frameon=False,fontsize=7.5,loc='lower right'); ax.grid(alpha=.25); fig.tight_layout(); fig.savefig('fig_pareto.pdf'); plt.close(fig); print('figs ok')
