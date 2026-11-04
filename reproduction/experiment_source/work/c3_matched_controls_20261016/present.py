"""Render measured C3 results with the retained IEEE table house style."""
from pathlib import Path
import html, json, shutil
import pandas as pd
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/c3_matched_controls_20261016'
PAPER=ROOT/'outputs/current_manuscript'
SCENES=['metro','beijing','occupancy']
SC={'metro':'Traffic','beijing':'Air','occupancy':r'CO$_2$'}
CN={'metro':'交通','beijing':'空气','occupancy':'室内 CO₂'}
CONDS=['Base','N512','N4096','epsilon1','rho0.2','alpha0.05']
CO={'Base':'Default','N512':r'$N=512$','N4096':r'$N=4096$','epsilon1':r'$\epsilon=1$','rho0.2':r'$\rho=0.2$','alpha0.05':r'$\alpha=0.05$'}
CO_CN={'Base':'默认','N512':'N=512','N4096':'N=4096','epsilon1':'ε=1','rho0.2':'ρ=0.2','alpha0.05':'α=0.05'}
METHODS=['Public forecast','Public bias','Persistence','GLS','Scalar-D10','our']
SHORT={'Public forecast':'Forecast','Public bias':'Public bias','Persistence':'Persistence','GLS':'GLS','Scalar-D10':'Scalar-D10','our':'our'}
cells=pd.read_csv(OUT/'cell_means.csv',float_precision='round_trip')
pair=pd.read_csv(OUT/'paired_cells.csv',float_precision='round_trip')
scene=pd.read_csv(OUT/'paired_scenes.csv',float_precision='round_trip')
overall=pd.read_csv(OUT/'paired_overall.csv',float_precision='round_trip')
risk=pd.read_csv(OUT/'risk_summary.csv',float_precision='round_trip')
pol=json.loads((OUT/'public_bias_policy.json').read_text())['rules']
for folder in ['tables','styles','source','preview']:(OUT/folder).mkdir(exist_ok=True)
shutil.copy2(PAPER/'IEEEtran.cls',OUT/'IEEEtran.cls')
for name in ['asset_dependencies.tex','Ours_C.tex','evidence_tables.tex']:
    shutil.copy2(PAPER/'styles'/name,OUT/'styles'/name)


def wrap_table(body,name):
    return r'\apptablebody{'+name+'}{'+body+'}\n'


def matrix(metric):
    p=cells[cells.method.isin(METHODS)].pivot(index=['scene','condition'],columns='method',values=metric)
    rows=[r'\begin{tabular}{|l|l|'+'r|'*len(METHODS)+r'}\hline',
          r'Scene & Condition & '+ ' & '.join(SHORT[m] for m in METHODS)+r'\\\hline']
    for sc in SCENES:
        for i,cond in enumerate(CONDS):
            rr=p.loc[(sc,cond),METHODS]
            vals=[]
            for m in METHODS:
                value=f'{rr[m]:.4f}'
                if rr[m]<=rr.min()+1e-12:value=r'\textbf{'+value+'}'
                if m=='our':value=r'\oursnum{'+value+'}'
                vals.append(value)
            rows.append((SC[sc] if i==0 else '')+' & '+CO[cond]+' & '+' & '.join(vals)+r'\\')
        rows.append(r'\hline')
    rows.append(r'\end{tabular}')
    return wrap_table('\n'.join(rows),metric)


def scene_means():
    p=cells[cells.method.isin(METHODS)].groupby(['scene','method']).rmse.mean().unstack()
    rows=[r'\begin{tabular}{|l|r|r|r|}\hline',r'Method & Traffic & Air & CO$_2$\\\hline']
    for m in METHODS:
        vv=[f'{p.loc[sc,m]:.4f}' for sc in SCENES]
        if m=='our':vv=[r'\oursnum{\textbf{'+v+'}}' for v in vv]
        rows.append(SHORT[m]+' & '+' & '.join(vv)+r'\\\hline')
    rows.append(r'\end{tabular}')
    return wrap_table('\n'.join(rows),'scene')


def support_table():
    sub=overall[(overall.metric=='rmse')&(overall.block_length==4)&overall.reference.isin(METHODS[:-1])].set_index('reference')
    rows=[r'\begin{tabular}{|l|r|r|r|}\hline',r'Reference & Mean wins & Pointwise & Simultaneous\\\hline']
    for m in ['GLS','Scalar-D10','Public forecast','Public bias','Persistence']:
        x=sub.loc[m]
        rows.append(SHORT[m]+f' & {int(x.cells_with_lower_mean)}/18 & {int(x.cells_pointwise_positive)}/18 & {int(x.cells_simultaneously_positive)}/18'+r'\\\hline')
    rows.append(r'\end{tabular}')
    return wrap_table('\n'.join(rows),'support')


def paired_table():
    d=pair[pair.metric=='rmse'].set_index(['scene','condition','reference'])
    rows=[r'\begin{tabular}{|l|l|r|r|r|r|r|r|}\hline',
          r' & & \multicolumn{3}{c|}{our versus GLS} & \multicolumn{3}{c|}{our versus Scalar-D10}\\\hline',
          r'Scene & Condition & Reduction (\%) & Paired interval (\%) & Wins & Reduction (\%) & Paired interval (\%) & Wins\\\hline']
    for sc in SCENES:
        for i,cond in enumerate(CONDS):
            parts=[]
            for ref in ['GLS','Scalar-D10']:
                x=d.loc[(sc,cond,ref)]
                mark=r'$^{\ast}$' if x.simultaneous_low>0 else ''
                parts += [f'{x.reduction_pct:.2f}'+mark,f'[{x.ci_low:.2f}, {x.ci_high:.2f}]',f'{int(x.block_wins)}/20']
            rows.append((SC[sc] if i==0 else '')+' & '+CO[cond]+' & '+' & '.join(parts)+r'\\')
        rows.append(r'\hline')
    rows.append(r'\end{tabular}')
    return wrap_table('\n'.join(rows),'paired')


def secondary():
    rows=[r'\begin{tabular}{|l|r|r|}\hline',r'Endpoint & Versus GLS (\%) & Versus Scalar (\%)\\\hline']
    for met,label in [('rmse','NRMSE'),('mae','MAE'),('mse','Pooled MSE'),('shape_rmse','Shape'),('increment_rmse','Increments')]:
        vals=[]
        for ref in ['GLS','Scalar-D10']:
            x=overall[(overall.metric==met)&(overall.block_length==4)&(overall.reference==ref)].iloc[0]
            vals.append(r'\shortstack{'+f'{x.equal_cell_mean_gain_pct:.2f}'+r'\\{}'+f'[{x.ci_low:.2f}, {x.ci_high:.2f}]'+'}')
        rows.append(label+' & '+' & '.join(vals)+r'\\\hline')
    rows.append(r'\end{tabular}')
    return wrap_table('\n'.join(rows),'endpoints')


def risk_table():
    pp=risk[risk.method.isin(['our','GLS','Scalar-D10'])].groupby(['scene','method'])[['top10_block_nrmse','worst_block_nrmse','pooled_mse']].mean()
    rows=[r'\begin{tabular}{|l|l|r|r|r|}\hline',r'Scene & Method & Top 10\% & Worst & MSE\\\hline']
    for sc in SCENES:
        for i,m in enumerate(['GLS','Scalar-D10','our']):
            x=pp.loc[(sc,m)];vals=[f'{v:.4f}' for v in x]
            if m=='our':vals=[r'\oursnum{'+v+'}' for v in vals]
            rows.append((SC[sc] if i==0 else '')+' & '+m+' & '+' & '.join(vals)+r'\\')
        rows.append(r'\hline')
    rows.append(r'\end{tabular}')
    return wrap_table('\n'.join(rows),'risk')


def bias_table():
    mm=cells.groupby(['scene','method']).rmse.mean().unstack()
    rows=[r'\begin{tabular}{|l|r|r|r|}\hline',r'Public correction & Traffic & Air & CO$_2$\\\hline']
    for m,label in [('Public bias','Selected public rule'),('Public bias horizon=1','Unshrunk horizon'),('Public bias field=1','Unshrunk field')]:
        rows.append(label+' & '+' & '.join(f'{mm.loc[sc,m]:.4f}' for sc in SCENES)+r'\\\hline')
    rows.append(r'\end{tabular}')
    return wrap_table('\n'.join(rows),'bias')


for name,body in [('nrmse',matrix('rmse')),('mae',matrix('mae')),('scene',scene_means()),('support',support_table()),('paired',paired_table()),('endpoints',secondary()),('risk',risk_table()),('bias',bias_table())]:
    (OUT/'tables'/f'{name}.tex').write_text(body,encoding='utf8')

tex=r'''\documentclass[10pt,journal]{IEEEtran}
\input{styles/asset_dependencies.tex}
\input{styles/evidence_tables.tex}
\usepackage{newtxtext,newtxmath,microtype}
\usepackage[hidelinks]{hyperref}
\hypersetup{pdftitle={C3: Exact-Primary Matched Strong Controls},pdfauthor={}}
\makeatletter
\newcommand{\tablecaption}[1]{\def\@captype{table}\caption{#1}}
\makeatother
\newcommand{\inlineTable}[2]{\begin{center}\tablecaption{#1}\input{tables/#2.tex}\end{center}}
\raggedbottom
\begin{document}
\twocolumn[{
\begin{center}{\Large\bfseries Matched Strong Controls on the Complete Primary Benchmark}\par\vspace{4pt}
{\normalsize C3 evidence supplement for manuscript 003 -- 16 October 2026}\end{center}
\begin{minipage}{\textwidth}\centering
\tablecaption{NRMSE on all six original conditions. Lower is better. Bold marks the lowest mean among the six methods; the retained pale fill identifies our method.}
\input{tables/nrmse.tex}
\par\vspace{3pt}\footnotesize
The default is $(N,\epsilon,\rho,\alpha)=(2048,4,0.6,0)$. Each other condition changes one parameter.
Each entry averages 20 reference episodes and five report executions, exactly matching the original main table.
Forecast, public bias, and persistence use no current private reports; their repeated values across conditions are expected.
\end{minipage}\vspace{8pt}
}]

\section{The Question and the Result}
Does the complete reconstruction improve on strong decoders and public history under the same six primary conditions? The matched comparison supports that claim within this benchmark. Our method has the lowest mean NRMSE in 17 of 18 scene--condition cells. It improves over GLS in all 18 means and over Scalar-D10 in 17. Low-budget air is the one exception: Scalar-D10 gives 0.6068 and our method 0.6084. Their paired interval includes zero.

\inlineTable{Scene-average NRMSE, with equal weight for the six conditions.}{scene}

Relative to GLS, the scene-average reductions are 4.43\% for traffic, 4.96\% for air, and 44.67\% for CO$_2$. The corresponding reductions relative to Scalar-D10 are 21.72\%, 12.69\%, and 14.84\%. Reporting these separately prevents the large CO$_2$ difference from obscuring the smaller but consistent traffic and air improvements.

\section{Matched Inputs and Public Calibration}
We retain the original 13 literature configurations and the current manuscript's \emph{our} rule. The three report-based methods use identical D10 counts, public forecasts, radii, physical bounds, and eight-window targets. Their auxiliary and regularization policies remain fixed per scene and budget and transfer to the other conditions. No new target-driven method selection is performed.

The no-report controls receive the same public history. Forecast uses the frozen neural rollout. Persistence holds the last scalar of the last public window throughout the target episode; it is not updated from target observations. Public bias uses the earlier forecast-error tensor already available to the private methods. A preceding public policy-validation set contains eight blocks and two predictor repetitions per scene. It selects one of 13 bias rules: no correction, or a site, horizon, or full-field mean correction with strength 0.25, 0.5, 0.75, or 1. Selection minimizes mean public NRMSE. The rule is then frozen for every target condition.

Traffic selects the unshrunk site mean; air selects the full-field mean with strength 0.75; CO$_2$ selects the unshrunk horizon mean. These controls test whether private reconstruction can be replaced by a simple public correction. The answer is negative on these primary episodes: our method improves on both raw and corrected public forecasts in every cell.

\inlineTable{NRMSE support counts. Mean wins, positive pointwise intervals, and positive simultaneous bands are different statements.}{support}

\clearpage
\twocolumn[{
\begin{minipage}{\textwidth}\centering
\tablecaption{Paired NRMSE reductions relative to the two report-based controls. Positive values favor our method. Intervals resample temporal blocks; wins count matched reference episodes after averaging report executions.}
\input{tables/paired.tex}
\par\vspace{3pt}\footnotesize
Intervals are conditional 95\% circular moving-block bootstrap intervals with length four and 20,000 draws.
An asterisk denotes a positive lower bound in the approximate simultaneous band covering all 90 primary contrasts (18 cells by five references).
No asterisk is not evidence of equality. The 20 episodes, not the 100 report executions, form the resampling units.
\end{minipage}\vspace{8pt}
}]

\section{What the Paired Evidence Establishes}
Seventeen cells have positive pointwise intervals against GLS, and 17 against Scalar-D10. Thirteen cells against each control also have positive simultaneous bands. Repeating the pointwise analysis with block lengths one, two, and eight retains the same 17 positive cells against each. Air at $\epsilon=1$ is unresolved throughout; its 0.07\% mean difference from GLS is too small to support a practical superiority claim.

At the scene level, the reductions relative to GLS have intervals [3.15\%, 5.83\%] for traffic, [3.58\%, 6.78\%] for air, and [21.54\%, 69.43\%] for CO$_2$. Traffic's contamination condition improves by 1.83\%, below the prespecified 2\% diagnostic threshold. It has a positive pointwise interval but not a positive simultaneous lower bound. This is a useful gain, with weaker evidence than the other traffic conditions.

For equal-weighted scene--condition percentage reductions, NRMSE improves by 17.63\% relative to GLS and 16.86\% relative to Scalar-D10. This average of relative cell reductions differs from a ratio of pooled or scene-average errors; it must not be substituted for the original literature-comparison percentages.

\inlineTable{Equal-cell mean relative error reduction and paired interval across endpoints. Positive is better. Scalar denotes Scalar-D10.}{endpoints}

\section{Which Advantage Is Supported?}
The evidence is strongest for complete-episode reconstruction accuracy and the value of current private measurements. A simple public bias correction does not account for the gains. Against Scalar-D10, temporal shape error improves by 29.93\% on average, supporting the value of a correction that can change the within-window profile. Against GLS, shape improves by 4.02\%, while the 1.51\% increment improvement has an interval spanning zero. The results therefore do not establish uniformly superior temporal detail over GLS.

The CO$_2$ results need a block-level reading. Our method wins only 9--17 of 20 episodes against GLS, depending on condition, despite lower cell means throughout. Its average advantage includes avoiding some large GLS errors. At low participation it loses to GLS on 11 episodes, including eight losses larger than 5\%. The mechanism should not be described as improving every local case.

Persistence is particularly informative for CO$_2$. Our method has a 27.71\% lower scene mean, but the paired interval is [-8.04\%, 52.42\%]. At $\epsilon=1$, it beats persistence on only seven of 20 episodes. The primary means favor private correction, but a blanket claim of stable superiority to persistence on indoor signals is not supported.

\clearpage
\twocolumn[{
\begin{minipage}{\textwidth}\centering
\tablecaption{Normalized MAE on the same 1,800 executions and frozen policies. All methods and conditions are identical to Table I.}
\input{tables/mae.tex}
\par\vspace{3pt}\footnotesize
Both NRMSE and MAE are normalized by the original training scale. These tables complement the unchanged 13 literature configurations; they do not replace those methods with newly named baselines.
\end{minipage}\vspace{8pt}
}]

\section{Risk and Calibration Checks}
\inlineTable{Risk summaries averaged over six conditions. Top 10\% averages the two largest block NRMSEs per cell; Worst is the largest block NRMSE per cell. MSE pools squared errors before averaging.}{risk}

Mean pooled MSE decreases relative to GLS in 17 cells and relative to Scalar-D10 in 17. The exception is air at $\epsilon=1$, where squared risk rises by 0.77\% and 0.36\%, respectively; both paired intervals span zero. The scene-averaged upper-tail summaries also favor our method over these two controls. These descriptive summaries do not provide a worst-case error guarantee.

\inlineTable{Public-bias sensitivity: scene-average NRMSE for the frozen selected rule and two unshrunk alternatives.}{bias}

The unshrunk horizon and full-field public corrections are retained as prespecified sensitivity controls. Our method has lower NRMSE in all 18 cells against each, with positive pointwise intervals. Thus the conclusion is not tied to a weakly shrunk public-bias reference. The selected air correction is slightly worse than the raw public forecast on target episodes, illustrating why public-validation rankings cannot guarantee a target improvement.

\section{Statistical Scope and Reuse}
Five report executions are first averaged within each reference episode. The six conditions share the same 20 episode indices in each scene, so they are resampled jointly, along with all methods. Scenes are resampled separately. Pointwise intervals use percentile bootstrap draws; simultaneous bands use the maximum absolute standardized centered bootstrap error across the 90 planned NRMSE contrasts. Block-length sensitivity is supplied in the result package. These are approximate conditional intervals on the existing sources, not independent-environment or post-development guarantees.

The historical our, GLS, and Scalar-D10 arrays are reused after input matching. All metrics are recalculated. One case in each of the 18 cells is independently reexecuted through the frozen decoders, reproducing all 54 checked arrays exactly. The current manuscript's 18 our means match the recomputed means, and all original literature values are retained. Public-control predictions are newly assembled, and the public-bias policy is selected before their target aggregation.

\section{Implication for the Manuscript}
The completed evidence answers C3 for the original six-condition benchmark: private temporal reconstruction provides an increment over strong statistical decoding and public history, with a precisely identified low-budget air exception. The strongest main-text use is an adjacent matched-control table plus a short discussion of paired support and the three scene-level reductions.

This experiment does not replace the recorded-timestamp, related-channel, or untouched-environment tests. In particular, previously reported SML CO$_2$ and other channel failures remain part of the evidence. No new mechanism or independent physical environment is introduced here. The justified contribution is the demonstrated reconstruction increment under the complete-event interface on the declared benchmark, with its measured operating limits.
\end{document}
'''
(OUT/'c3_matched_controls.tex').write_text(tex,encoding='utf8')

def html_matrix(metric):
    pp=cells[cells.method.isin(METHODS)].pivot(index=['scene','condition'],columns='method',values=metric)
    rows=['<table><thead><tr><th>场景</th><th>条件</th>'+''.join('<th>'+html.escape(SHORT[m])+'</th>' for m in METHODS)+'</tr></thead><tbody>']
    for sc in SCENES:
        for cond in CONDS:
            vv=pp.loc[(sc,cond),METHODS]
            rows.append('<tr><td>'+CN[sc]+'</td><td>'+CO_CN[cond]+'</td>')
            for m in METHODS:
                val=f'{vv[m]:.4f}'
                if vv[m]<=vv.min()+1e-12:val='<b>'+val+'</b>'
                rows.append(('<td class="our">' if m=='our' else '<td>')+val+'</td>')
            rows.append('</tr>')
    return ''.join(rows)+'</tbody></table>'

scavg=cells[cells.method.isin(METHODS)].groupby(['scene','method']).rmse.mean().unstack().reindex(SCENES)[METHODS]
scavg.index=[CN[sc] for sc in SCENES]
st=overall[(overall.metric=='rmse')&(overall.block_length==4)&overall.reference.isin(METHODS[:-1])].copy()
st=st[['reference','equal_cell_mean_gain_pct','ci_low','ci_high','cells_with_lower_mean','cells_pointwise_positive','cells_simultaneously_positive']]
st.columns=['对照','18单元等权平均降幅(%)','区间下界','区间上界','均值胜出','配对支持','同时区间支持']
details=pair[(pair.metric=='rmse')&pair.reference.isin(['GLS','Scalar-D10'])].copy()
details=details[['scene','condition','reference','reduction_pct','ci_low','ci_high','block_wins','blocks_worse_by_5pct']]
details.scene=details.scene.map(CN);details.condition=details.condition.map(CO_CN)
details.columns=['场景','条件','对照','NRMSE降幅(%)','区间下界','区间上界','胜出块/20','退化超5%的块/20']
web='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>C3 完整同条件强对照结果</title>
<style>body{font-family:"Microsoft YaHei",sans-serif;max-width:1120px;margin:38px auto;color:#171717;line-height:1.75;padding:0 24px}h1{font-size:27px}h2{font-size:20px;margin-top:34px}table{border-collapse:collapse;margin:18px 0;width:100%;font:15px "Times New Roman","Microsoft YaHei",serif}th,td{border:1px solid #555;padding:5px 9px;text-align:right}th:first-child,td:first-child,td:nth-child(2){text-align:left}thead{background:#f1f4f6}.our{background:#fff0d3}.lead{background:#eef4f7;border-left:4px solid #37586e;padding:14px 18px}.note{color:#454545}a{color:#214f73}li{margin-bottom:7px}</style>
<h1>C3：主表六条件下的完整强对照</h1><p>2026-10-16 · 当前 manuscript 003 · 正文与附录未改动</p>
<p class="lead"><b>结果支持现有方法在原主表任务中的增量：</b>18 个场景×条件单元中，our 有 17 个 NRMSE 最低；对 GLS 为 18 个均值更低、17 个配对区间支持更好；对 Scalar-D10 为 17 个均值更低、17 个配对区间支持更好。空气 ε=1 接近持平。不能将这些结果解释为所有测量通道或所有独立环境均占优。</p>
<h2>实验究竟补了什么</h2><p>使用原主表全部 1,800 个执行案例：3 个场景 × 20 个时间块 × 5 次报告执行 × 6 种条件。our、GLS、Scalar-D10 使用原有冻结配置和完全相同的 D10 私有报告；新增统一的公共预测、仅依赖公共历史的偏差修正、最后公共标量 persistence。原来 13 个文献配置保留，不重复训练或改写数值。</p>
<p>公共偏差修正使用与当前方法共享的早期公共误差张量；在前序 8 个公共块、2 个预测器重复上，从“不修正”以及按站点、预测时距、完整曲线修正的 13 种固定候选中选择。交通选择整体偏差强度 1，空气选择完整曲线强度 0.75，CO₂ 选择时距偏差强度 1。选择后才汇总测试表现，同一规则用于全部预算和条件。</p>
<h2>六条件平均 NRMSE</h2>'''+scavg.to_html(float_format=lambda v:f'{v:.4f}',border=0)+'''
<p>与 GLS 相比，交通、空气、CO₂ 的场景平均 NRMSE 分别下降 <b>4.43%、4.96%、44.67%</b>，条件配对区间分别为 [3.15%,5.83%]、[3.58%,6.78%]、[21.54%,69.43%]。与 Scalar-D10 相比分别下降 <b>21.72%、12.69%、14.84%</b>。CO₂ 的较大差距不应掩盖另外两个场景约 4%—5% 的增益。</p>
<h2>完整 NRMSE 表</h2><p>数值越小越好；粗体为该行最低；黄色标识 our。默认条件为 N=2048、ε=4、ρ=0.6、α=0，其他列只改变对应变量。</p>'''+html_matrix('rmse')+'''
<h2>如何区分均值优势与稳定支持</h2><p>先把同一时间块的 5 次报告执行平均，再按时间块进行 20,000 次配对移动块重采样。主块长为 4，同时检查 1、2、8。六条件使用同一组重采样块，不把共享场景、共享真实信号或随机报告重复当作新的独立环境。</p>'''+st.to_html(index=False,float_format=lambda v:f'{v:.2f}',border=0)+'''
<p>“配对支持”为逐项 95% 区间下界大于零。“同时区间支持”为联合考虑 18×5=90 个预定比较后的近似同时区间下界大于零。两种方法不同，不能把 18 个均值胜出写成 18 个稳定显著胜出。GLS 和 Scalar-D10 的 17 个逐项正向结论在四种块长下均保留。</p>
<h2>对 GLS 与 Scalar-D10 的逐条件配对结果</h2>'''+details.to_html(index=False,float_format=lambda v:f'{v:.2f}',border=0)+'''
<h2>哪些结论最适合写进论文</h2><ul>
<li><b>主表范围内的总体精度优势有支持。</b>六条件覆盖补全后，优势不只来自文献配置的接口差异；相同报告上的 GLS 和 Scalar-D10 仍有明确差距。</li>
<li><b>收益不能由简单公共偏差修正解释。</b>相对公共预测与公共偏差修正，18 个单元全部占优并具有配对支持；另列未收缩的时距偏差、完整曲线偏差，也得到同方向结果。</li>
<li><b>时序表达能力的证据有层次。</b>相对 Scalar-D10，形状误差平均下降 29.93%；相对 GLS，形状误差下降 4.02%，但增量误差的 1.51% 改善区间跨零。不能宣称每种时序细节指标全面领先 GLS。</li></ul>
<h2>需要如实保留的边界</h2><ul>
<li>空气 ε=1：our=0.6084、GLS=0.6088、Scalar-D10=0.6068。差距小且区间跨零，按接近持平处理。</li>
<li>交通污染条件：相对 GLS 降低 1.83%，逐项区间支持改善，但未超过预定 2% 诊断幅度、也未通过全部比较的同时区间筛查。</li>
<li>CO₂：相对 GLS 的平均优势包含对较大错误的抑制；各条件只赢 9—17/20 个时间块。低参与条件下有 8 个块比 GLS 差超过 5%。不能写成逐块均优。</li>
<li>CO₂ 相对 persistence：六条件均值均低，场景平均改善 27.71%，但场景级区间为 [-8.04%,52.42%]。低预算下只赢 7/20 个时间块，稳定室内信号仍可能更适合 persistence。</li>
<li>这里的 60 个真实时间片段属于已有开发环境。本次没有新增独立物理环境，也没有推翻 recorded-time 和 SML 等不同测试中的负结果。</li></ul>
<h2>完整 MAE 表</h2>'''+html_matrix('mae')+'''
<h2>数值与材料检查</h2><p>所有 14,400 个方法输出（含两项公共偏差敏感性）重新计算误差。当前 our 与原主表的 18 单元数值完全一致；保存的 GLS、Scalar-D10 和公共预测结果与历史记录一致。按每个场景×条件抽取首个时间块独立重执行三种解码器，共 54 个数组，均与缓存精确一致。正文、附录及原文献配置未改动。</p>
<p><a href="c3_matched_controls.pdf">IEEE 表格报告 PDF</a> · <a href="cell_means.csv">完整均值 CSV</a> · <a href="paired_cells.csv">逐项配对结果</a> · <a href="risk_summary.csv">尾部与平方风险</a> · <a href="README.txt">数据与复现说明</a></p></html>'''
(OUT/'C3实验结果与解读.html').write_text(web,encoding='utf8')

readme='''C3 exact-primary matched comparison, manuscript 003, 2026-10-16

Purpose
Complete all six original main-table conditions for our, GLS, Scalar-D10,
raw public forecast, publicly selected bias-corrected forecast, and persistence.
No manuscript text, figure, table, method, or literature baseline is modified.

Scope and data
3 scenes x 20 temporal episodes x 5 report executions x 6 conditions = 1,800.
The five executions share three public predictors and are averaged within each
temporal episode for uncertainty analysis. There are 60 distinct source episodes,
not 1,800 independent environments. Each episode contains eight windows and
each window eight query nodes. Values are training-standardized.

Files
c3_matched_controls.pdf / .tex   IEEE-style complete evidence supplement
C3实验结果与解读.html            Chinese explanation and full numerical tables
contract.json                    Protocol frozen before new target aggregation
public_bias_policy.json          Frozen public-only correction rule
public_calibration_*.csv          All 13 public candidates and their scores
execution_manifest.csv           Exact mapping to existing primary inputs
predictions/*.npz                Truth and eight arrays per primary case
runs.csv                         Metrics for all 14,400 method executions
cell_means.csv                   18 cells x 8 methods, full precision
block_metrics.csv                Report-averaged temporal-block metrics
paired_cells.csv                 Five metrics, seven reference comparisons
paired_scenes.csv                Scene summaries and paired intervals
paired_overall.csv               Equal-cell relative gains and block-length tests
paired_blocklength_sensitivity.csv  NRMSE at block lengths 1,2,4,8
nrmse_support_sensitivity.csv    Whether interval signs persist across lengths
risk_summary.csv                 Pooled MSE and upper-tail summaries
best_reference_diagnostic.csv   Descriptive lowest-mean reference; not deployed
retained_literature_main_table.csv  Exact original 13 literature rows and our
decoder_reexecution_check.*      54 independently rerun decoder outputs
integrity_audit.json             Independent arithmetic/protocol verification
source/                          Experiment, statistics, audit and report code
tables/ styles/ IEEEtran.cls      Editable PDF table sources with retained style

Methods
our: exact final 003 method; cached our-completed arrays and fixed public blend.
GLS / Scalar-D10: same D10 reports, separately selected public configurations.
Public forecast: physically bounded frozen neural prediction, no new reports.
Persistence: last scalar before the episode, held through all target queries.
Public bias: errors from the earlier public residual tensor are averaged by
site, by site/horizon, or by site/horizon/query. Candidate strengths are
0.25,0.5,0.75,1, plus one no-correction candidate. Selection uses mean NRMSE
on the same 8 preceding policy blocks and 2 predictors per scene as the retained
methods. The public forecasts are identical across budgets, so the two budget
copies are not double-counted. No current private data enter the correction.
Unshrunk horizon/field corrections are prespecified secondary checks.

Statistics
Pointwise paired 95% intervals: 20,000 circular moving-block draws, length 4.
The six conditions and every method share resampling indices within each scene.
Scenes resample separately. Supplementary block lengths: 1,2,8.
Simultaneous NRMSE bands use the maximum absolute standardized centered
bootstrap error across all 90 primary contrasts. They are approximate bands
conditional on these existing sources, not a post-selection or environment-level
guarantee. Mean wins, positive pointwise intervals and positive simultaneous
bands are reported separately. 2% gain / 5% loss are diagnostic thresholds.

Metric dictionary
rmse: mean per-execution normalized RMSE (NRMSE), NOT pooled RMSE.
mae: mean normalized absolute error.
mse: mean squared normalized error; averaging yields pooled squared risk.
shape_rmse: remove each window's mean error, then compute RMSE.
increment_rmse: RMSE of adjacent query error differences within a window.
p95 / maximum: within-execution absolute normalized error statistics.
physical_rmse: RMSE after multiplying errors by each source's training std.
block_wins: our NRMSE lower after averaging five executions within a block.
reduction_pct: 100*(reference mean - our mean)/reference mean.
paired_overall equal_cell_mean_gain_pct: mean of 18 cell percentage reductions.
paired_scenes reduction_pct: percentage reduction of six-condition scene means.
The two estimands differ and must not be interchanged.

Local rerun
Use Python 3.12 with numpy and pandas for analysis. From the original project:
  python work/c3_matched_controls_20261016/analyze.py
  python work/c3_matched_controls_20261016/audit.py
  python work/c3_matched_controls_20261016/present.py
Full rule evaluation/reexecution uses existing project-specific numpy/scipy/torch
runtime and original input archive; run.py resolves it from the project root.
The archive includes all prediction arrays and metrics needed to independently
recompute the tables. It is not a complete training/data/report-generation archive.
The standalone reproduce_tables.py checks prediction metrics, cell means and
block means from the portable arrays without the original research workspace.
Compile the editable report with pdflatex twice inside this directory.

Portable numerical rerun after unzipping:
  python reproduce_tables.py
  python source/analyze.py --data-dir .
The second command regenerates the complete paired analysis from block_metrics.csv.
Install numpy and pandas if needed.
'''
(OUT/'README.txt').write_text(readme,encoding='utf8')
for src in Path(__file__).parent.glob('*.py'):
    shutil.copy2(src,OUT/'source'/src.name)
print('PRESENTATION SOURCES WRITTEN',OUT)
