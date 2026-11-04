from core import *
import importlib.util
spec=importlib.util.spec_from_file_location('constraint_repair_presentation',Path(__file__).with_name('present.py'))
presentation=importlib.util.module_from_spec(spec);spec.loader.exec_module(presentation)
data,REPORT,TAB,table,NAMES,fmt=[getattr(presentation,n) for n in ['data','REPORT','TAB','table','NAMES','fmt']]

def write(name,text):
    (REPORT/name).write_text(text.strip()+'\n',encoding='utf8')

def row(phase,ref='Base',metric='rmse'):
    df=data(phase,'macro_intervals');return df[(df.block_length==4)&(df.metric==metric)&(df.reference==ref)].iloc[0]

def run():
    assert (OUT/'fresh_complete.json').exists()
    orig,ext,fresh=[row(s) for s in ['original','external','fresh']]
    extm=data('external','cell_means').set_index(['dataset','eps','method'])
    old=float(extm.loc[('traffic_la',4.,'our-002'),'rmse']);new=float(extm.loc[('traffic_la',4.,'our'),'rmse'])
    oldorig=row('original','our-002');post=row('fresh','Postclip-only')
    fr=data('fresh','cell_means');fv=fr.pivot(index=['dataset','eps'],columns='method',values='rmse');wins=int((fv['our']<fv['Base']).sum())
    write('abstract_results.tex',rf'''On 480 exposed external inputs, the traffic mean episode NRMSE at $\epsilon=4$ changes from {old:.5f} to {new:.5f}. The repaired method improves all eighteen original main-table conditions relative to Base and has an original-condition macro reduction of {orig.point_pct:.2f}\%. On 464 fresh-source inputs, its macro reduction relative to Base is {fresh.point_pct:.2f}\%, with improvements in {wins} of six source-budget means.''')
    meta={k:read(OUT/f'fresh/external/data/{k}.json') for k in ['bike','outdoor_temperature','indoor_co2']}
    write('fresh_protocol.tex',r'''The chronological split is 50\% training, 20\% public calibration, and 30\% testing after timestamp/missingness eligibility. The first public half calibrates forecast errors/radii; the second selects policies. Every episode has eight windows and eight nodes per window. Bike and temperature each provide twenty nonoverlapping targets, while SML2010 provides eighteen. Two independently initialized public predictors and two report draws at each of $\epsilon\in\{1,4\}$ yield 464 paired inputs. Public selection uses eight episodes for bike/temperature and four for SML2010. The latter also has only five error-calibration episodes, which limits evidence for its public range. Each predictor uses the inherited TimePrior architecture and scene-specific absolute/residual head with 500 training updates. Strictly preceding authorized reference history initializes each rollout; target values do not update the frozen policy. Reports are simulated from real measured fields with $N=2048$, $\rho=.6$, and no malicious contributors. This extends the reconstruction test, not a physical crowdsensing deployment.''')
    diag=read(OUT/'external/target/traffic_la_101_0_1_4.0.json')['metrics']
    write('regression_results.tex',rf'''For the known failed episode, the final recalibrated correction reduces NRMSE from {diag['our-002']['rmse']:.6f} to {diag['our']['rmse']:.6f}, compared with Base {diag['Base']['rmse']:.6f}. Across all twenty traffic episodes and all repetitions, the $\epsilon=4$ mean changes from {old:.6f} to {new:.6f}. All six exposed source-budget means improve over Base; their equal-cell macro NRMSE reduction is {ext.point_pct:.2f}\%, with a paired block-bootstrap interval [{ext.lower_pct:.2f}, {ext.upper_pct:.2f}]\%.

All eighteen original-condition means remain below Base. The macro reduction is {orig.point_pct:.2f}\%; the macro change relative to the old mixture is {oldorig.point_pct:+.4f}\%, with interval [{oldorig.lower_pct:.2f}, {oldorig.upper_pct:.2f}]\%. Thus the original average benefit is retained to the resolution of this comparison, while individual cells move in both directions. In particular, the original traffic reference condition changes from 0.125414 to 0.130895, still below Base 0.136928. The correction is a stability repair with measurable local tradeoffs, not an across-the-board improvement over the preceding mixture.''')
    strong=[]
    for method in ['GLS-refit','Scalar-D10','Scalar-D6']:
        z=row('fresh',method);strong.append(f"{method}: {z.point_pct:+.2f}\\%")
    freshold=row('fresh','our-002')
    write('fresh_results.tex',rf'''Across the six fresh source-budget cells, repaired our has a macro NRMSE reduction of {fresh.point_pct:.2f}\% relative to Base, with paired block-bootstrap interval [{fresh.lower_pct:.2f}, {fresh.upper_pct:.2f}]\%. It improves {wins}/6 cell means. However, it has a {abs(freshold.point_pct):.2f}\% macro deterioration relative to the old mixture; the signed reduction interval is [{freshold.lower_pct:.2f}, {freshold.upper_pct:.2f}]\%. The hard public range can suppress useful extrapolation, so closing the stability defect does not by itself justify replacing the old accuracy claims.

The independently selected strong-control macro comparisons are {', '.join(strong)}. The large negative GLS comparisons are driven by SML2010: GLS-refined obtains NRMSE 0.27648 and 0.12099 at $\epsilon=1,4$, while repaired our obtains 3.36180 and 3.28746. The old mixture was already weak there (2.84798 and 2.75186), and the envelope increases that gap. These results identify a remaining generalization/decoding weakness, separate from unbounded extrapolation. All unfavorable cells and pooled errors remain in the report.''')
    extpost=row('external','Postclip-only');origpost=row('original','Postclip-only')
    write('ablation_results.tex',rf'''Simple projection is a meaningful stability competitor. Relative to Postclip-only, the full correction's macro NRMSE changes are {origpost.point_pct:+.2f}\% on original conditions, {extpost.point_pct:+.2f}\% on exposed external sources, and {post.point_pct:+.2f}\% on fresh sources. Positive means that full repair improves accuracy. Its extra prior therefore must be justified by control of unpenalized internal directions and numerical behavior, not by claiming an established universal accuracy advantage over clipping. Envelope-only isolates the hard constraint; Anchor-only isolates statistical regularization. Both remain in the report.

The public envelope is not an empirical confidence band. Its coverage table explicitly reports out-of-envelope truth. An extreme old prediction can be removed even if the residual reconstruction is still biased. Pooled MSE and worst-case rows reveal this distinction, while the $k=2,8$ controls show sensitivity to range width without changing the registered primary $k=4$ rule.''')
    td=pd.read_csv(OUT/'timing_summary.csv');rows=[['Source','$\\epsilon$','Old aux. (ms)','Repaired (ms)']]
    for (key,ep),g in td.groupby(['dataset','eps']):
        z=g.set_index('method');rows.append([NAMES[key],str(int(ep)),f"{1000*z.loc['original','median_seconds']:.1f}",f"{1000*z.loc['repaired','median_seconds']:.1f}"])
    table('timing',['l','c','r','r'],rows)
    write('timing_results.tex',r'''The correction adds no participant message, upload bit, private event, or privacy expenditure. For $Q$ reconstruction nodes, a dense public nullspace/covariance factorization costs $O(Q^3)$; here $Q=8$. Envelope formation and fusion are linear in the node count after public moments are available. These statements concern computation, not a measured phone-energy benefit. The local timing comparison performs 72 serial auxiliary-decoder measurements after warm-up on twelve paired inputs, alternating implementation order and using one numerical thread. It includes each decoder's design/clock computation and excludes unchanged Base inference, public training, and communication. Multistart convergence can dominate the small matrix operations, so no uniform runtime improvement is inferred from complexity alone.
\resulttable{timing}{Isolated local auxiliary-decoding median latency. Six measurements per source-budget-method cell; the two tested episodes and three timing repetitions are paired.}{timing}''')
    write('decision_results.tex',r'''The implemented decoder closes the specific saturated runaway while retaining acquisition and event privacy. Its structural benefit is bounded reconstruction with controlled formerly unpenalized directions. Fresh-source accuracy regression and the SML2010 gap to refined GLS prevent an unconditional performance-upgrade claim. Simple output projection is a valid smaller correction. Neither it nor another ablation is promoted post hoc to a new primary policy. Keep the complete evidence and the old manuscript until the accuracy tradeoff is resolved for the intended application.''')
    # Chinese explanation and factual summary, generated from the same numeric sources.
    stext=f'''# 饱和报告约束修正：完成结果与使用说明

## 结论
已经在服务器重建端落实约束修正，并完成 1,800 组原主表回归、480 组已暴露外部回归和 464 组新来源验证，共 2,744 组匹配输入；另有 144 组有效数值压力测试和 24 组同时触发 Base/辅助求解失败的注入测试。

这里的“解决”有精确含义：对于固定、有限、有效的公开上下文，返回预测必在事先确定的公开可行范围内，报告饱和不能再把输出推到宽泛物理边界上的极端值。它不意味着饱和后丢失的幅度信息被恢复，也不意味着任何分布变化下都准确。

## 原因与实质修改
旧辅助目标只惩罚二阶差分时，整体水平与线性斜率不受惩罚；截断报告在饱和后也不再识别幅度。优化器因而可能正确收敛到幅度极大的解。修改分两部分：

1. 仅给旧先验与差分项共同遗漏的方向补上公开协方差缩放的先验；已有受约束方向不重复加罚。
2. 由公开预测、编码量程和公开历史误差构造可行范围，在辅助优化中执行，并在融合前保护 Base。数值异常退回可行公开中心。公开权重沿用原公式重新校准。

公开深度网络、D10 采集、互补分区、事件隐私预算及上传量均不变。相应公式、证明、输入输出和算法在 repair.pdf 中。

## 实测结果

| 比较层级 | 输入数 | 相对 Base 的宏平均 NRMSE 降幅 | 时间块重采样区间 |
|---|---:|---:|---:|
| 原主表 18 条件 | 1,800 | {orig.point_pct:.2f}% | [{orig.lower_pct:.2f}%, {orig.upper_pct:.2f}%] |
| 已暴露外部 6 条件 | 480 | {ext.point_pct:.2f}% | [{ext.lower_pct:.2f}%, {ext.upper_pct:.2f}%] |
| 新来源 6 条件 | 464 | {fresh.point_pct:.2f}% | [{fresh.lower_pct:.2f}%, {fresh.upper_pct:.2f}%] |

区间来自有限来源上的配对时间块 bootstrap，不能解释为未来成功概率。先在 episode 内平均预测器和报告重复，避免把重复当作独立数据集。

最严重旧交通 episode：NRMSE {diag['our-002']['rmse']:.6f} → {diag['our']['rmse']:.6f}，Base 为 {diag['Base']['rmse']:.6f}。完整外部交通 ε=4 单元均值：{old:.6f} → {new:.6f}。

原主表 18/18 单元、已暴露外部 6/6 单元保持低于 Base；新来源 {wins}/6 单元低于 Base。与旧版相比，原主表宏平均差异为 {oldorig.point_pct:+.4f}%，总体基本持平，并非每一个旧优势单元都扩大。原交通参考条件从 0.125414 变为 0.130895（Base 0.136928）；这个代价保留在结果中。

**必须明确的新证据：新来源相对旧融合版的宏平均 NRMSE 恶化 {abs(freshold.point_pct):.2f}%。** 在 SML2010，GLS-refined 两个预算的 NRMSE 为 0.27648、0.12099，而修正版为 3.36180、3.28746；旧融合版也已有 2.84798、2.75186 的明显差距。约束漏洞修复成功，不能据此宣称整体泛化或 SOTA 问题也已解决。建议保留这版稳定性实现和完整对照证据，不直接覆盖论文中的普遍性能主张。

## 怎样使用这个修改
建议把这次修改写为“饱和条件下有界、可回退的重建约束”，而不是新的万能校准或已证实的 SOTA。完整修正对简单事后裁剪的宏平均 NRMSE变化：原主表 {origpost.point_pct:+.2f}%，已暴露外部 {extpost.point_pct:+.2f}%，新来源 {post.point_pct:+.2f}%；正数才表示完整修正更准。若只追求最小改动，事后裁剪也是有效的输出边界保护；完整修正还处理辅助内部的无惩罚方向，但不能据此虚称精度必然更高。

先保留未修改的 002 正文与附录，本轮修正代码和独立报告单独交付，避免把旧表格悄悄替换成不同方法。

## 数据与文件对应
- `report/repair.pdf`：IEEE 双栏完整修正报告、理论与所有核心表格；`repair.tex` 及同目录生成片段可编辑。
- `report/figures/`：沿用原图风格的 SVG、矢量 PDF、600 dpi PNG；`report/tables/`：原表格宏、紧凑 LaTeX 表格。
- `original/analysis/`：原 1,800 组、18 条件及所有原作者名称主基线；`external/analysis/`：480 组原外部回归；`fresh/external/analysis/`：464 组新来源。
- 各 analysis 下 `case_metrics.csv` 是逐次执行；`episode_metrics.csv` 是重复内平均；`cell_means.csv` 为正文表格均值；`tails.csv` 为极端误差；`coverage_summary.csv` 为公开范围覆盖。
- `paired_intervals.csv` 和 `macro_intervals.csv` 包含 1/2/4/8 块长敏感性。正降幅表示修正版更好。
- `core.py`：统计约束修正；`deployment.py`：部署边界及异常回退；`test_deployment.py`、`stress.py`：有效回归与失败注入。
- `contract.json`：预先固定规则；`*/policies.json`：公开选参；`fresh/external/repair_policies.json`：新来源目标预测之前冻结的修正版权重。
- `timing_runs.csv` 与 `timing_summary.csv`：本机隔离测时；只代表辅助解码，不混称整机或手机能耗。

`our` 统一表示本轮修正版；`our-002` 是旧融合方法；`Base` 是融合前残差重建。`Anchor-only` 无公开硬范围，`Envelope-only` 无补充先验，`Postclip-only` 仅对旧融合输出投影，`Frozen-weight` 不重新校准旧权重，`k2/k8` 是预先声明的敏感性，不是新主线。

三个新来源来自 UCI 官方档案。SML2010 可用目标 episode 为18个，不足20个时使用全部合格时间段；未通过结果筛选。所有源数据仍通过相同模拟事件协议生成私有报告，并非新手机实地采集。

没有新增独立审稿分数，也没有把预期结果写成事实。
'''
    (OUT/'修正结果与数据说明.md').write_text(stext,encoding='utf8')
    print('FACTUAL FINDINGS GENERATED',flush=True)

if __name__=='__main__':run()
