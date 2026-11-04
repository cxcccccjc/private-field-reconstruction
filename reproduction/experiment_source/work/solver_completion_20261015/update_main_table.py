"""Versioned candidate main tables; archived manuscript and baseline values stay intact."""
from pathlib import Path
import json,re,shutil,hashlib
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parents[2]
OLD=ROOT/'outputs/current_manuscript'
SRC=ROOT/'outputs/solver_completion_20261015/analysis'
OUT=ROOT/'outputs/mainline_decision_20261016'
for d in [OUT,OUT/'tables',OUT/'styles',OUT/'qa']:d.mkdir(parents=True,exist_ok=True)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
protected={str(p.relative_to(OLD)):sha(p) for p in OLD.rglob('*') if p.is_file() and p.suffix in ['.tex','.pdf','.bib','.cls']}
names={'DMF':'TIME-DMF','DMF-V':'TIME-DMF+views','TTDI':'TTDI','TTDI-V':'TTDI+views',
 'OSCAR':'OSCAR','OS-C4':'OSCAR+public-context (4 cells)','OS-C8':'OSCAR+public-context (8 cells)',
 'GRR':'PCKV-GRR (7 cells)','GRR-P':'PCKV-GRR+public-prior (7 cells)',
 'GRR-C':'PCKV-GRR+calibrated-center (7 cells)','GRR-X':'PCKV-GRR+calibrated-context (7 cells)',
 'UE':'PCKV-UE (7 cells)','UE-X':'PCKV-UE+public-selected context (7 cells)','our':'our-completed'}
scenes=['metro','beijing','occupancy'];conditions=['Base','N512','N4096','epsilon1','rho0.2','alpha0.05'];metrics=['rmse','mae']
d=pd.read_csv(SRC/'cell_summary_all.csv',float_precision='round_trip');d=d[d.phase=='original']
fin=pd.read_csv(SRC/'reencoded_full_means.csv',float_precision='round_trip');fin=fin[(fin.phase=='original')&(fin.method=='our-fallback')]
check=d[d.method=='our-completed'].merge(fin,on=['dataset','condition','eps'],suffixes=('_solver','_context'),validate='one_to_one')
assert len(check)==18 and max(abs(check.rmse_solver-check.rmse_context))<1e-12
table=d[d.method.isin(names.values())].copy();reverse={v:k for k,v in names.items()};table['label']=table.method.map(reverse)
table.loc[table.label=='our','method']='our-fallback'
table=table[['dataset','condition','eps','label','method','rmse','mae']]
assert len(table)==14*18
table.to_csv(OUT/'TABLE_II_updated.csv',index=False)
summary=table.groupby(['dataset','label','method'],as_index=False)[metrics].mean()
summary.to_csv(OUT/'TABLE_I_updated.csv',index=False)
old_our=d[d.method=='our-002'][['dataset','condition',*metrics]].copy()
delta=table[table.label=='our'].merge(old_our,on=['dataset','condition'],suffixes=('_new','_002'),validate='one_to_one')
for met in metrics:delta[met+'_change_pct']=100*(delta[met+'_new']/delta[met+'_002']-1)
delta.to_csv(OUT/'our_changes_from_002.csv',index=False)
grid=table.set_index(['label','dataset','condition']);summ=summary.set_index(['label','dataset'])
oldgrid=d[d.method.isin([*names.values(),'our-002'])].copy()
oldgrid=oldgrid[oldgrid.method!='our-completed'];oldgrid['label']=oldgrid.method.map({**reverse,'our-002':'our'})
og=oldgrid.set_index(['label','dataset','condition']);os=oldgrid.groupby(['label','dataset'])[metrics].mean()
pat=re.compile(r'\\(?:textbf|underline)\{(\d+\.\d{4})\}|(?<![\d.])(\d+\.\d{4})(?![\d.])')
audit=[]
def status(label,scene,condition,metric,summarized=False):
    if summarized:vals=summary[summary.dataset==scene].set_index('label')[metric]
    else:vals=table[(table.dataset==scene)&(table.condition==condition)].set_index('label')[metric]
    distinct=sorted(vals.unique());x=float(vals[label])
    if abs(x-distinct[0])<1e-12:return 'textbf'
    if len(distinct)>1 and abs(x-distinct[1])<1e-12:return 'underline'
    return ''

for stem,summarized in [('TM01_A_BST_body',False),('TS01_A_SUM_body',True)]:
    source=(OLD/f'tables/{stem}.tex').read_text(encoding='utf8');lines=[];rowcount=0
    for line in source.splitlines():
        label=next((name for name in names if re.search(r'\\arraybackslash (?:\\textbf\{)?'+re.escape(name)+r'\}',line.split(' & ')[0])),None)
        if label is None:lines.append(line);continue
        rowcount+=1;cells=line.split(' & ');expected=6 if summarized else 18;assert len(cells)==expected+1
        for j in range(expected):
            cell=cells[j+1];prefix,content=cell.split(r'\arraybackslash ',1)
            if summarized:
                scene=scenes[j//2];cond=None;met=[metrics[j%2]]
                oldvalues=[float(os.loc[(label,scene),met[0]])];newvalues=[float(summ.loc[(label,scene),met[0]])]
            else:
                scene=scenes[j//6];cond=conditions[j%6];met=metrics
                oldvalues=[float(og.loc[(label,scene,cond),m]) for m in met]
                newvalues=[float(grid.loc[(label,scene,cond),m]) for m in met]
            matches=list(pat.finditer(content));assert len(matches)==len(met),(stem,label,j,content)
            for match,oldvalue in zip(matches,oldvalues):assert float(match.group(1) or match.group(2))==float(f'{oldvalue:.4f}'),(stem,label,scene,cond,oldvalue,match.group())
            k=[0]
            def substitute(match):
                i=k[0];k[0]+=1;n=f'{newvalues[i]:.4f}';style=status(label,scene,cond,met[i],summarized)
                return '\\'+style+'{'+n+'}' if style else n
            newcontent=pat.sub(substitute,content)
            cells[j+1]=prefix+r'\arraybackslash '+newcontent
            audit.append(dict(table=stem,method=label,scene=scene,condition=cond,old=oldvalues,new=newvalues,baseline_unchanged=label=='our' or oldvalues==newvalues))
        lines.append(' & '.join(cells))
    assert rowcount==14
    (OUT/f'tables/{stem}.tex').write_text('\n'.join(lines)+'\n',encoding='utf8')
for path in (OLD/'styles').glob('*.tex'):shutil.copy2(path,OUT/'styles'/path.name)
shutil.copy2(OLD/'IEEEtran.cls',OUT/'IEEEtran.cls')
wins={}
for met in metrics:
    pivot=table.pivot(index=['dataset','condition'],columns='label',values=met)
    wins[met]=int((pivot.our<=pivot.drop(columns='our').min(axis=1)+1e-12).sum())
head=[]
for sc in scenes:
    ss=summary[summary.dataset==sc].set_index('label');best=ss.drop(index='our').rmse.idxmin();oldmean=float(d[(d.dataset==sc)&(d.method=='our-002')].rmse.mean())
    head.append(dict(dataset=sc,old_nrmse=oldmean,new_nrmse=float(ss.loc['our','rmse']),new_mae=float(ss.loc['our','mae']),best_literature=best,baseline_nrmse=float(ss.loc[best,'rmse']),reduction_pct=float(100*(1-ss.loc['our','rmse']/ss.loc[best,'rmse']))))
info=dict(selected_candidate='our-fallback: completed inherited solver plus public upper-bound context fallback',gate_fired_original=0,wins=wins,scene_summary=head,baseline_numeric_cells_checked=sum(len(x['old']) for x in audit if x['method']!='our'),protected_unchanged=all(sha(OLD/k)==h for k,h in protected.items()),scope='Reaggregated existing measured outputs; no new model runs. Archived manuscript unchanged. New-context repair equals completed solver on all original primary inputs.')
assert info['protected_unchanged'] and all(x['baseline_unchanged'] for x in audit)
(OUT/'table_update_audit.json').write_text(json.dumps(dict(summary=info,cells=audit),indent=2),encoding='utf8')
(OUT/'headline.json').write_text(json.dumps(info,indent=2),encoding='utf8')

tex=r'''\documentclass[10pt,journal]{IEEEtran}
\input{styles/asset_dependencies.tex}
\usepackage{newtxtext,newtxmath,microtype}
\usepackage[hidelinks]{hyperref}
\makeatletter
\newcommand{\tablecaption}[1]{\def\@captype{table}\caption{#1}}
\makeatother
\raggedbottom
\begin{document}
\twocolumn[{
\begin{center}\Large Candidate Main-Table Update after Reconstruction Repair\end{center}
\begin{minipage}{\textwidth}
\setcounter{table}{1}
\tablecaption{Overall results under complete-event privacy}
\centering\resizebox{\textwidth}{!}{\input{tables/TM01_A_BST_body.tex}}
\par\vspace{2pt}
\begin{minipage}{\textwidth}\fontsize{7.05}{8.25}\selectfont
Each cell lists training-standardized NRMSE above MAE; lower is better. The 13 literature-based configurations, column widths, row heights, and numeric badges are retained. Our row uses the repaired candidate. Bold and underline indicate the best and next distinct means for each metric. Base in the column header denotes the default experimental condition.
\end{minipage}
\end{minipage}\vspace{10pt}
}]
\noindent\textbf{Updated scene summaries.} The following table averages the six declared conditions with equal weights. It is a replacement candidate, not an edit to the archived PDF.
\begin{center}
\setcounter{table}{0}\tablecaption{Main comparison}
\input{tables/TS01_A_SUM_body.tex}
\end{center}
\noindent\textbf{What changed.} Our denotes the retained complete framework with the constraint and solver repairs, plus the conditional public-context fallback. The fallback does not trigger on these original 1,800 inputs, so its values equal the solver-completed version. No baseline requires a new encoding in this table.

\noindent\textbf{Measured effect.} Scene-average NRMSE is 0.4400/0.1512/0.1904 for air/traffic/CO$_2$. Reductions relative to the best literature means are 18.46\%/12.82\%/26.99\%. The candidate has the lowest NRMSE in 15/18 conditions and MAE in 17/18. Traffic changes from 0.1491 in archived 002 to 0.1512; its advantage remains but is smaller than the archived 14.04\%.

\noindent\textbf{Where the latest gain belongs.} Conditional context repair improves failed-rollout tests on SML2010 and the new temperature episodes. Those conditions differ from this benchmark and belong in a separate robustness/generalization comparison. Their gains must not be substituted into this table.

\noindent\textbf{Before manuscript integration.} Replay affected confirmation, native-timestamp, mechanism-ablation, budget-sweep, and timing experiments under the same frozen rule. Preserve independent public selection and matched controls. The latest context repair has development evidence; independent-environment confirmation remains outstanding.
\end{document}
'''
assert wins=={'rmse':15,'mae':17},wins
(OUT/'main_table_update.tex').write_text(tex,encoding='utf8')
print(json.dumps(info,ensure_ascii=False,indent=2))
