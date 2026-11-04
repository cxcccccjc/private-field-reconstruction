from common import *
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from experiment_io import save_json

OUT=B.parents[1]/'outputs'/'upgrade';FIG=OUT/'figures';FIG.mkdir(parents=True,exist_ok=True)
plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial','DejaVu Sans'],'font.size':8,'svg.fonttype':'none','pdf.fonttype':42,
 'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.8,'legend.frameon':False,'xtick.direction':'out','ytick.direction':'out'})
SCENES=['beijing','metro','occupancy'];TITLES=['Air quality','Traffic flow','Indoor CO2']
METHODS=['our','TIME-DMF','TTDI','PCKV-GRR+public-prior (7 cells)','OSCAR+public-context (8 cells)']
LABELS={'our':'our','TIME-DMF':'TIME-DMF','TTDI':'TTDI','PCKV-GRR+public-prior (7 cells)':'PCKV-GRR + prior (7 cells)','OSCAR+public-context (8 cells)':'OSCAR + context (8 cells)'}
COLORS=['#0B5CAD','#0F766E','#B64040','#B7791F','#6B7280'];MARKERS=['o','s','^','D','x'];STYLES=['-','--','-.',':','--']
qa=[]

def export(fig,name,claim):
 for ext in ['svg','pdf','png']:fig.savefig(FIG/(name+'.'+ext),bbox_inches='tight',dpi=300)
 qa.append(dict(figure=name,claim=claim,width_inches=float(fig.get_size_inches()[0]),source='exported verified CSV files',formats=['SVG','PDF','PNG'],uncertainty='SD across3episode x3seed runs where shown; no claimed population significance'))
 plt.close(fig)

def main():
 d=pd.read_csv(OUT/'main_metrics.csv')
 fig,axes=plt.subplots(2,3,figsize=(7.16,4.8));handles=[]
 for c,(scene,title) in enumerate(zip(SCENES,TITLES)):
  for r,(worlds,xvals,xlab) in enumerate([([3,0],[1,4],'Per-event privacy budget epsilon'),([1,0,2],[512,2048,4096],'Invited workers per task/window')]):
   ax=axes[r,c]
   for j,m in enumerate(METHODS):
    sub=d[(d.scene==scene)&(d.method==m)];grp=sub.groupby('world').rmse
    y=[grp.mean().get(w,np.nan) for w in worlds];sd=[grp.std().get(w,np.nan) for w in worlds]
    h=ax.errorbar(xvals,y,yerr=sd,color=COLORS[j],marker=MARKERS[j],linestyle=STYLES[j],linewidth=1.3,markersize=3,capsize=2,label=LABELS[m])
    if r==0 and c==0:handles.append(h)
   ax.set_title(f'({chr(97+r*3+c)}) {title}');ax.set_xlabel(xlab);ax.set_ylabel('Standardized RMSE');ax.set_ylim(bottom=0);ax.grid(axis='y',alpha=.2)
   ax.set_xticks(xvals)
   if r==1:ax.set_xscale('log',base=2);ax.set_xticks(xvals,[str(x) for x in xvals])
 fig.legend(handles,[LABELS[m] for m in METHODS],loc='lower center',ncol=3,bbox_to_anchor=(.5,-.055),fontsize=7)
 fig.tight_layout();export(fig,'main_privacy_workers','Performance against actual paper models and stronger public-context adapters; all remaining parameters fixed by regime.')
 # Complete regime view: our vs the strongest paper-named baseline.
 comp=pd.read_csv(OUT/'comparison_by_regime.csv');data=np.array([comp[comp.scene==s].sort_values('world').gain_vs_best.to_numpy() for s in SCENES])*100
 fig,ax=plt.subplots(figsize=(7.16,2.3));im=ax.imshow(data,cmap='RdBu',vmin=-100,vmax=100,aspect='auto')
 for i in range(3):
  for j in range(6):ax.text(j,i,f'{data[i,j]:+.1f}%',ha='center',va='center',fontsize=8,color='white' if abs(data[i,j])>60 else '#172033')
 ax.set_yticks(range(3),TITLES);ax.set_xticks(range(6),['Anchor','N=512','N=4096','epsilon=1','rho=0.2','alpha=0.05']);ax.set_title('Gain over the best paper-named baseline in each regime')
 fig.colorbar(im,ax=ax,label='Relative RMSE reduction (%)');fig.tight_layout();export(fig,'regime_advantage','Exposes every operating regime, including losses; denominator is best baseline per regime, not a selected weak control.')
 # Paired component effects; retain improvements caused by removing a module.
 ab=pd.read_csv(OUT/'ablation_summary.csv');names=['our-uniform','our-innovation-only','our-fixed-rank4','our-joint-clock','our-no-public-prior','our-no-robust','our-independent-cap']
 short=['Single partition','Innovation only','Fixed order4','Joint clock','No public prior','No robust profile','Independent caps']
 fig,axes=plt.subplots(1,3,figsize=(7.16,3.5),sharey=True)
 for ax,s,title in zip(axes,SCENES,TITLES):
  sub=ab[ab.scene==s];vals=[]
  for n in names:
   z=sub[sub.method==n];vals.append(float(z.relative_change.mean())*100)
  ax.barh(range(len(names)),vals,color=['#B64040' if v>0 else '#0F766E' for v in vals],edgecolor='#172033',linewidth=.4)
  ax.axvline(0,color='#172033',lw=.8);ax.set_yticks(range(len(names)),short);ax.invert_yaxis();ax.set_title(title);ax.set_xlabel('Paired error change (%)');ax.grid(axis='x',alpha=.2)
 fig.tight_layout();export(fig,'component_effects','Each removal/replacement holds the remaining pipeline fixed; negative changes show a component that did not help on these tasks.')
 # Controlled information tradeoff, known finite model family.
 design=pd.read_csv(OUT/'measurement_design_metrics.csv');ds=['our (10 symbols)','our (16 symbols)','our (one partition)'];dl=['Interleaved10','Direct16','One partition10']
 fig,axes=plt.subplots(2,2,figsize=(7.16,4.5));h=[]
 for r,fam in enumerate(['constant innovation','seven-atom alias pair']):
  for c,eps in enumerate([1.,4.]):
   ax=axes[r,c]
   for j,m in enumerate(ds):
    z=design[(design.family==fam)&(design.epsilon==eps)&(design.method==m)].groupby('N').rmse
    xs=z.mean().index.to_numpy();p=ax.errorbar(xs,z.mean(),yerr=z.std(),color=COLORS[j],marker=MARKERS[j],linestyle=STYLES[j],capsize=2,label=dl[j])
    if r==c==0:h.append(p)
   ax.set_xscale('log',base=2);ax.set_xticks([2048,8192,32768],['2048','8192','32768']);ax.set_xlabel('Workers');ax.set_ylabel('RMSE');ax.set_title(f'{fam}; epsilon={eps:g}');ax.set_ylim(bottom=0);ax.grid(axis='y',alpha=.2)
 fig.legend(h,dl,ncol=3,loc='lower center',bbox_to_anchor=(.5,-.02));fig.tight_layout();export(fig,'measurement_tradeoff','Same4bit field and estimator: coarse-label efficiency for low order vs direct fine cells for high frequency; finite-model mechanism test only.')
 # Geometric alias explanation and analytical Fisher efficiency.
 from mechanism import CUTS,ATOMS,GI,GRID
 f=np.array([.5,-.5,.5,-.5,.5,-.5,0]);fig,axes=plt.subplots(1,2,figsize=(7.16,2.7))
 axes[0].stairs(f,ATOMS,color='#0B5CAD',label='Field +delta');axes[0].stairs(-f,ATOMS,color='#B64040',linestyle='--',label='Field -delta')
 for x in CUTS[0][1:-1]:axes[0].axvline(x,color='#6B7280',lw=.7)
 axes[0].set_xlabel('Private within-window sensing time u');axes[0].set_ylabel('Field value');axes[0].set_title('Single partition: identical report law');axes[0].legend(fontsize=7)
 xs=np.linspace(.2,8,100);ratio=[]
 for eps in xs:
  def fi(cuts,D):
   q=1/(np.exp(eps)+D-1);lam=1-D*q;m=.6*np.diff(cuts);return (lam*lam*m*m/(2*q+lam*m)).sum()
  ratio.append(.5*(fi(CUTS[0],10)+fi(CUTS[1],10))/fi(ATOMS,16))
 axes[1].plot(xs,ratio,color='#0B5CAD');axes[1].axhline(1,color='#6B7280',ls='--');axes[1].set_xlabel('Per-event privacy budget epsilon');axes[1].set_ylabel('Fisher information ratio:10 /16');axes[1].set_title('Constant innovation; uniform rho=0.6');axes[1].grid(alpha=.2)
 fig.tight_layout();export(fig,'identification_information','The alias pair is a genuine equal-law counterexample; analytical Fisher gain is conditional on the explicitly shown local model, not universal.')
 # Public prior correction is selected on public rollout validation.
 pub=pd.read_csv(B/'results/prior_public_selection/metrics.csv');fig,ax=plt.subplots(figsize=(3.5,2.6))
 x=np.arange(3);a=[pub[(pub.scene==s)&(pub['mode']=='absolute')].rollout_rmse.iloc[0] for s in SCENES];b=[pub[(pub.scene==s)&(pub['mode']=='residual')].rollout_rmse.iloc[0] for s in SCENES]
 ax.bar(x-.18,a,.36,color='#6B7280',edgecolor='black',linewidth=.4,label='Absolute head');ax.bar(x+.18,b,.36,color='#0B5CAD',edgecolor='black',linewidth=.4,label='Residual head')
 ax.set_xticks(x,['Air','Traffic','CO2']);ax.set_ylabel('Public8-window rollout RMSE');ax.legend(fontsize=7);fig.tight_layout();export(fig,'public_prior_selection','Public-only architecture selection; residual head adopted only for CO2 because validation supports it.')
 save_json(OUT/'figure_qa.json',qa)

if __name__=='__main__':main()
