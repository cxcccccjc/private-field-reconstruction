"""Extend the evidence report with the completed matched context experiment."""
from runtime import *
import runpy,re
runpy.run_path(str(Path(__file__).with_name('build_report.py')),run_name='__main__')
A=OUT/'analysis';D=OUT/'report';path=D/'solver_completion.tex';text=path.read_text(encoding='utf8')
df=pd.read_csv(A/'final_stage_means.csv');sat=pd.read_csv(A/'reencoded_saturation.csv');pa=pd.read_csv(A/'reencoded_paired.csv')
df=df[((df.scope=='regression')&(df.dataset=='indoor_co2'))|((df.scope=='temporal')&(df.dataset=='outdoor_temperature'))]
v=df.set_index(['scope','dataset','eps','method']).rmse
def value(scope,key,e,method):return float(v.loc[(scope,key,float(e),method)])
def val(key,e,method):return value('regression' if key=='indoor_co2' else 'temporal',key,e,method)
eps=[1.,4.];sml=[val('indoor_co2',e,'our-fallback') for e in eps];tmp=[val('outdoor_temperature',e,'our-fallback') for e in eps]
gain=[100*(1-val('outdoor_temperature',e,'our-fallback')/val('outdoor_temperature',e,'our-completed')) for e in eps]
gs=[100*(1-val('outdoor_temperature',e,'our-fallback')/val('outdoor_temperature',e,'GLS-fallback')) for e in eps]
pc=[100*(1-val('outdoor_temperature',e,'our-fallback')/val('outdoor_temperature',e,'Guard-to-persistence')) for e in eps]
ss=sat.groupby(['dataset','eps'])[['old_active_event_saturation','new_active_event_saturation']].mean()
sc=ss.loc['indoor_co2'].mean();tc=ss.loc['outdoor_temperature'].mean()
text=text.replace('Completing the Inherited Solver:\\\\Matched Regression and Temporal Replication',
                  'Reliable Reconstruction of Private Crowdsensing:\\\\Solver Completion and Matched Context Repair')
text=text.replace('The report separates these evidence stages. The retained manuscript and its primary table are not modified.',
    f'A further conditional encoder-context repair is evaluated with 96 new public calibration inputs and 20 matched target re-encodings. On the affected temperature source, complete-system NRMSE is {tmp[0]:.4f}/{tmp[1]:.4f}. Each follow-up retains its development status. The manuscript and its primary table are not modified.')
text=text.replace('The neural architecture, encoder centers and radii, cohort membership, privacy unit, and existing report arrays remain fixed.',
    'The solver-completion stage fixes the neural architecture, encoder centers and radii, cohort membership, privacy unit, and report arrays. A later, separately reported context repair changes only a publicly triggered encoding context and regenerates every affected comparison.')
text=text.replace('Original three scenes and six conditions. Positive change denotes regression versus the preceding anchor correction.',
    'Original three scenes and six conditions. Positive change denotes regression versus archived version 002; the Anchor and Completed columns agree.')
text=text.replace('two repetitions, twenty blocks, and two budgets per scene.',
    'two declared predictor/report runs, twenty blocks, and two budgets per scene.')
text=text.replace('TIME-DMF, TTDI, and PCKV-GRR retain author names',
    r'TIME-DMF~\cite{time_dmf}, TTDI~\cite{ttdi}, and PCKV-GRR~\cite{pckv} retain author names')
text=text.replace('The old curve is excluded only from the zoomed panel.',
    'The old curve is excluded only from the zoomed panel. Guarded and GLS outputs coincide in this selected episode; this figure precedes the encoder-context repair.')

extra=rf'''
\section{{Conditional Encoder-Context Repair}}
\subsection{{Why Decoder-Only Protection Is Insufficient}}
A server-side safeguard cannot recover residual amplitude that was clipped before reporting. The completed temperature replication revealed this limitation: retaining the same upper-limit trigger but returning public persistence beat the auxiliary-only safeguard. This motivates a local upstream repair. The public neural predictor, complementary partitions, D10 alphabet, latent sampling reconstruction, and private decoder objectives remain intact. Only an already failed public rollout changes before collection.

For the same upper-limit event $S_c$, let $P_c$ repeat the last legitimate public observation. Before encoding, set
\begin{{align}}
 \mu'_c&=(1-S_c)\mu_c+S_cP_c,\\
 R'_{{c,h}}&=\max\{{0.15,Q_{{.9}}(|E^P_{{c,h}}|)\}},\\
 V'_{{c,h}}&=\max\{{0.03,\mathbb E_{{\rm pub}}[(E^P_{{c,h}})^2]\}}.
\end{{align}}
The last two lines apply only when $S_c=1$, using persistence errors $E^P$ on the original preceding public error-calibration split. Healthy episodes retain their original radii, variances, policies, and predictions exactly. These are the existing range/variance formulas, not target-fitted thresholds. The complete public rollout is computable before collecting current reports.

The fallback mode retains the primary auxiliary family and its non-GLS configuration. GLS and Scalar-D10 independently reselect their original 24/10 configurations using the fallback public packets. Author networks retain their original architectures and regularization, choose raw/calibrated public bases again, and fit for 1500 epochs; PCKV-GRR chooses between its original four/seven-cell interfaces. The same ridge mixture rule is refitted. This distinction matters: a valid new-center experiment cannot retain competitors' old-center measurements.

\subsection{{Matched Re-encoding and Privacy}}
The experiment completes 96 fallback-mode public inputs and 20 flagged target inputs: four repeated SML2010 inputs and sixteen temperature inputs. Underlying events and random draws match the old protocol. Re-encoding with the old context first reproduces its exact D10 counts in all 116 public/target checks. Only then is the repaired context substituted. The full conditional candidate covers 3,200 target inputs, with 3,180 predictions reused unchanged. The author-network conditional comparison covers 1,400 later-source/temporal inputs; original primary-table author rows remain in their separate unchanged files.

The original and repaired encoders are exclusive counterfactual protocols. Deployment selects one public context before collection and transmits one report at the same event budget. Releasing both reports would require composition and is not the proposed protocol. Conditional on legitimate public information, the gate and context are identical for any pair of protected events, so the original LDP proof applies to the selected encoder; decoder post-processing preserves it. If the historical context itself needs privacy, its previously required separate accounting still applies.

Both earlier evaluation stages had been inspected when this follow-up was designed. These are development results, not an independent confirmation set. No target value enters inference or parameter selection; the distinction is between honest local repair and an unseen final test.

\resulttable{{context}}{{Full conditional-system NRMSE on SML2010 (72 inputs per budget) and the new temperature times (76 per budget). The first three rows are preceding repair stages. Base, auxiliary, GLS, Scalar-D10, and author methods below our context-repair row all use the corresponding repaired context when the public trigger fires.}}{{context_full}}

\subsection{{Measured Benefit and Remaining Alternatives}}
SML2010 mean NRMSE is {sml[0]:.4f}/{sml[1]:.4f}. The known failed episode now reconstructs 200.57--209.19 ppm, against a 199.80--210.39 ppm reference range. Its former 7398.76 ppm peak is absent. Completed GLS still has slightly lower full-source mean error, {val('indoor_co2',1,'GLS-fallback'):.4f}/{val('indoor_co2',4,'GLS-fallback'):.4f}; persistence alone is stronger at budget 1. Thus the repair resolves the identified failure without establishing universal estimator dominance.

On the newly evaluated temperature times, the full-system means become {tmp[0]:.4f}/{tmp[1]:.4f}, reductions of {gain[0]:.2f}\%/{gain[1]:.2f}\% relative to the completed solver-only rule. They are {gs[0]:.2f}\%/{gs[1]:.2f}\% below equally repaired, publicly selected GLS and {pc[0]:.2f}\%/{pc[1]:.2f}\% below the same-trigger persistence-output fallback. The complete-system comparison, rather than the flagged subset alone, supports these statements.

\resulttable{{contexttail}}{{Worst temporal block and mean of the worst 10\% of blocks after context repair. Predictor/report repetitions are averaged inside each block before ordering.}}{{context_tail}}

The strongest reduction occurs in two of nineteen temperature blocks; the other blocks are unchanged. Individual-input maxima decrease from 6.1735/7.0912 to 2.7991/2.7892. The paired adjacent-block interval against GLS crosses zero at budget 1 and remains positive at budget 4 in this development analysis. These exploratory intervals do not establish future-success probabilities or familywise significance. All block values and interval endpoints are provided with the results.

\widefigure{{event_saturation}}{{Clipping of actual active event residuals on the same flagged inputs before and after the public-context repair. A residual counts as saturated when its magnitude exceeds its encoding radius. Values use simulated event amplitudes only for evaluation, never as a deployment trigger. Budgets share underlying real-field episodes but have their own registered simulation draws.}}{{saturation}}

Across the two budgets, the average flagged-event saturation falls from {100*sc.old_active_event_saturation:.2f}\% to {100*sc.new_active_event_saturation:.2f}\% in SML2010 and from {100*tc.old_active_event_saturation:.2f}\% to {100*tc.new_active_event_saturation:.2f}\% in temperature. High residual saturation remains in temperature. The mechanism improves the centering of retained information; it does not make clipped amplitudes identifiable. Public persistence alone also retains lower shape/increment error in that slowly varying temperature series, despite worse full-level NRMSE. Mean-level correction is therefore not presented as a new general proof of fine-time recovery.

\resulttable{{contextsaturation}}{{Actual active-event saturation on flagged inputs and mean new/old radius ratio. Repeated reports and budgets are not independent physical failures.}}{{context_saturation}}

\subsection{{Integration Decision}}
Retain solver completion as the numerical implementation repair. Keep conditional public-context repair as a supported local reliability candidate, with its matched author/strong controls and stated development scope. Do not promote full seven-family reselection: on room CO$_2$ at budget 4 it changes mean NRMSE from 0.0699 to 0.1752. The final candidate's original eighteen scene-condition means remain identical to the preceding anchor repair, but that anchor already differs from archived 002 in some traffic conditions (up to 4.45\% NRMSE). The retained PDF and its historical numbers must not be interpreted as an already revised manuscript.

The remaining decisive experiment is independent confirmation of the frozen context rule, especially on air-pollution and CO$_2$ environments with failed public rollouts. Additional unused time blocks meeting the full-history exclusion rule are unavailable in the retained local splits for those sources. Controlled forecast-shift tests and matched native-timestamp replay are the next targeted checks if this upstream repair is elevated to a broad robustness claim. Decoder-adaptive poisoning and live phone radio measurements are not completed here; neither is asserted as a new result.

'''
text=text.replace(r'\section{Cost, Reuse, and Manuscript Integration}',extra+r'\section{Cost, Reuse, and Manuscript Integration}')
text=text.replace('Public forecast stabilization, if adopted later, changes encoder centers and requires regenerated reports and matched affected baselines; it cannot be assessed by editing only our decoder input.',
    'The conditional public-context repair has now been tested with regenerated reports and matched affected controls. Its unknown-environment confirmation remains separate from the fixed-report solver evidence.')
text=text.replace('Isolated timing records the added auxiliary and fusion cost after a frozen Base, and standalone GLS/Scalar costs.',
    'The 162 isolated measurements, following 54 warmups, record added auxiliary/fusion cost after a frozen Base and standalone GLS/Scalar costs. These timings describe solver completion, not newly measured end-to-end latency for every context-repair branch.')
text=text.replace(r'\end{document}',r'\bibliographystyle{IEEEtran}'+'\n'+r'\bibliography{refs}'+'\n'+r'\end{document}')
path.write_text(text,encoding='utf8')
bib=(PAPER/'refs.bib').read_text(encoding='utf8');entries=[]
for key in ['time_dmf','ttdi','pckv']:
    mt=re.search(r'@\w+\{'+key+r',.*?\n\}',bib,re.S);assert mt,key;entries.append(mt.group())
(D/'refs.bib').write_text('\n\n'.join(entries)+'\n',encoding='utf8')

info=read(A/'headline_results.json');info.update(context_sml=sml,context_temperature=tmp,temperature_reduction_vs_completed_pct=gain,temperature_reduction_vs_matched_gls_pct=gs,temperature_reduction_vs_guard_persistence_pct=pc,context_summary=read(A/'reencoding_summary.json'))
save(A/'headline_results.json',info)
readme=OUT/'README_结果说明.txt';old=readme.read_text(encoding='utf8')
old=old.replace('若进一步修正公开预测，须完整重新编码并重跑受影响对照。','本轮已完成条件性公开上下文修复的完整重新编码和受影响对照，见下文第六项；独立确认仍待补齐。')
old+=f'''
六、随后完成的编码前公开上下文修复（本轮最终结果）
our-fallback / our (context repair)：保留全部原核心机制；只在公开完整预测触及既有物理上界时，改用上一公开观测作为编码中心，并按原公式重算公开量程/方差与公开权重。健康输入使用 our-completed 原输出。
完成96个公开校准输入、20个触发输入的同事件重新编码和全部受影响对照。116次旧上下文回放精确复现原D10计数。整体候选覆盖3200个输入，其中3180个未触发输入数值完全不变。作者方法在后续来源和新时段的条件版本覆盖1400个输入，原1800输入上的主表文献行仍单独保留。
完整来源均值（不是只统计触发样本）：
SML2010，预算1/4：{sml[0]:.6f}/{sml[1]:.6f}；匹配GLS为{val('indoor_co2',1,'GLS-fallback'):.6f}/{val('indoor_co2',4,'GLS-fallback'):.6f}。GLS仍略占优，且公开持久性在预算1更好。
温度新时段，预算1/4：{tmp[0]:.6f}/{tmp[1]:.6f}；相对求解完成版下降{gain[0]:.2f}%/{gain[1]:.2f}%，相对同上下文GLS下降{gs[0]:.2f}%/{gs[1]:.2f}%。
已知SML失效段的our输出为200.57--209.19 ppm，参考真值199.80--210.39 ppm；原7398.76 ppm极端峰值已消失。
温度改善主要来自19块中的2块；预算1与GLS的描述性配对区间仍跨零。不能据此宣布所有场景达到SOTA或95%以上未来成功率。
该轮是在查看之前结果后开发的修复验证，不作为新独立确认。新校准从此前公开数据拟合，但开发决策看过失败案例，两件事在报告中分别说明。
旧编码和新编码是互斥实验执行；实际部署只发送一个epsilon预算的报告，不能同时发送两个还宣称总预算不变。

七、最终文件补充索引
analysis/final_stage_cases.csv、final_stage_means.csv：主要修复阶段及最终条件版本逐输入/均值。
analysis/reencoded_full_cases.csv、reencoded_full_means.csv：新上下文下的完整条件协议比较。
analysis/reencoded_affected_*.csv：仅触发子集，不能替代完整来源均值。
analysis/reencoded_saturation.csv：实际活动事件超出编码半径的比例；区别于 earlier field-node proxy。
analysis/reencoded_paired.csv、reencoded_tail.csv、reencoded_components.csv：时间块配对、尾部及形状/增量归因。
analysis/reencoded_noninterference.csv：未触发预测逐项不变检查。
reencoding/contract.json、policies.json：最终修复机制、公开选参、开发证据边界。
reencoding/public_*、target_*及对应数组：重新编码输入、输出与原计数复现检查。
report/figures/context_repair.*、event_saturation.*：新增同风格图；tables/context_*.tex为对应表。
未修改论文正文、附录或主表。对外投稿前仍需独立环境确认、版本统一和与采用该修复有关的原生时间戳检查；这些不能以已完成的旧数据回归替代。
'''
readme.write_text(old,encoding='utf8')
print('Report extended with completed matched context experiment and three retained literature references.')
