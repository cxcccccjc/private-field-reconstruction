from common import *
from experiment_io import save_json
import csv,json
OUT=B.parents[1]/'outputs'/'upgrade';OUT.mkdir(parents=True,exist_ok=True)
registry=[
 {'name':'OSCAR','title':'Locally Differentially Private Truth Discovery for Sparse Crowdsensing','venue':'IEEE TKDE','year':2026,'doi':'10.1109/TKDE.2025.3639070','implementation':'paper route reproduction','source':'user supplied full PDF','modules':'RR mask; BerRR; SpaIE; private values; LapCRH','original_scope':'task participation and values','main_adapter':'complete-event RR bit epsilon/4, value vector sensitivity2; stronger neutral-padding sensitivity1 and8cells','numerical_deviation':'printed log cost undefined/negative; transparent piecewise nonnegative interpretation or Eq12 LaplaceMLE selected publicly','fidelity_status':'full functional pipeline; original reported numbers not claimed'},
 {'name':'NANO','title':'Locally Differentially Private Truth Discovery Over Data Streams','venue':'IEEE TMC','year':2026,'doi':'10.1109/TMC.2025.3642569','implementation':'paper route numerical reproduction','source':'user supplied full PDF','modules':'Eq3 MixTD; CUD; budget bank; reuse','original_scope':'value-private stream, support public in this reproduction','main_adapter':'separate native privacy track, total epsilon32 for8windows','numerical_deviation':'Eq3 numerical likelihood and masked variance; current-weight pre-upload gate underdefined, history-only gate interpretation; literal formulas diagnosed','fidelity_status':'all functional phases present; gating ambiguity prevents claim of exact original scheduling reproduction'},
 {'name':'TIME-DMF','title':'Toward Time-Continuous Data Inference in Sparse Urban CrowdSensing','venue':'AAAI','year':2026,'doi':'10.1609/aaai.v40i1.36985','implementation':'pinned original author network + CPU port','source':'https://github.com/JLUDhhh/Time-DMF/tree/81119ed33ff8b0f4c976b87311a9393db2dec5d4','modules':'learnable Z; author MambaDmf; external time gate; ELU DMF; native QG audit','original_scope':'raw sampled values and physical submission times; no complete-eventDP','main_adapter':'classic PCKV uniform four-cell report; public query-grid latent sequence; functional maskedMSE loss family; public prior and regularization tuned at epsilon1/4','numerical_deviation':'optional import tuple fixes; batch time broadcast; associative CPU recurrence checked against sequential; no raw private tau input','fidelity_status':'full author architecture; complete private-input adapter; native QG executed separately, no original benchmark replication claim'},
 {'name':'TTDI','title':'TTDI: Transformer Based Truthful Data Inference in Sparse Mobile Crowdsensing','venue':'IEEE TMC','year':2026,'doi':'10.1109/TMC.2025.3635141','implementation':'pinned original author network + explicit task adapter','source':'https://github.com/fuxiangwan/TTDI/tree/31e9e689dab00a07ffa1f5dd56ba5edae61118db','modules':'temporal/spatial Transformers; position embeddings; fusion; trust loss; native recruitment verification/history audit','original_scope':'public sparse support and worker trust; no complete-eventDP','main_adapter':'classic PCKV four-cell input; functional trust-weightedMSE; neutral trust for new attacks; stronger verified-public-history comparator','numerical_deviation':'AST loading skips CLI only; single-site zero FF width lifted to1; original Xavier initialization and dropout/lr family retained','fidelity_status':'author network and full inference/trust path; native acquisition checked separately; fixed common recruitment in matched protocol'},
 {'name':'PCKV-GRR','title':'PCKV: Locally Differentially Private Correlated Key-Value Data Collection with Optimized Utility','venue':'USENIX Security','year':2020,'doi':'','implementation':'Algorithms1/3/4 and optimized Lemma3 single-event reproduction','source':'https://www.usenix.org/conference/usenixsecurity20/presentation/gu','modules':'null padding; value discretization; optimized correlatedGRR; calibrated count correction; mean estimate','original_scope':'key-value dataset privacy; ell1 gives whole-event guarantee','main_adapter':'seven fine cells plusnull:16symbols4bits; fullN raw and public-prior residual tracks','numerical_deviation':'field query interpolation adapter explicit; no numerical-stage removal','fidelity_status':'complete relevant single-event baseline; same4bit strong baseline, not an invented control'}]
save_json(OUT/'baseline_registry.json',registry)
with (OUT/'baseline_registry.csv').open('w',newline='',encoding='utf-8-sig') as f:
 w=csv.DictWriter(f,fieldnames=list(registry[0]));w.writeheader();w.writerows(registry)
vendors=[
 ('Time-DMF','81119ed33ff8b0f4c976b87311a9393db2dec5d4','model_package/Mamba.py'),
 ('Time-DMF','81119ed33ff8b0f4c976b87311a9393db2dec5d4','model_package/mamba_dmf_module.py'),
 ('Time-DMF','81119ed33ff8b0f4c976b87311a9393db2dec5d4','train_package/train_module.py'),
 ('TTDI','31e9e689dab00a07ffa1f5dd56ba5edae61118db','compared_experiment/alg/TTDI.py'),
 ('TTDI','31e9e689dab00a07ffa1f5dd56ba5edae61118db','ENV/Platform.py')]
manifest=[]
for repo,commit,path in vendors:
 owner='JLUDhhh/Time-DMF' if repo=='Time-DMF' else 'fuxiangwan/TTDI'
 manifest.append(dict(repository=owner,commit=commit,path=path,sha256=sha(B/'vendor'/repo/path),download_url=f'https://raw.githubusercontent.com/{owner}/{commit}/{path}',redistribution='omit source, pinned local download' if repo=='Time-DMF' else 'MIT, retain LICENSE'))
save_json(OUT/'author_source_manifest.json',manifest)
bib='''@inproceedings{TIME_DMF2026,
 author={Hao Du and Wenbin Liu and Ziyu Sun and Haoyang Su and En Wang and Yuanbo Xu},
 title={Toward Time-Continuous Data Inference in Sparse Urban CrowdSensing},
 booktitle={Proceedings of the AAAI Conference on Artificial Intelligence},
 year={2026}, volume={40}, number={1}, pages={246--254}, doi={10.1609/aaai.v40i1.36985}}
@inproceedings{Gu2020PCKV,
 author={Xiaolan Gu and Ming Li and Yueqiang Cheng and Li Xiong and Yang Cao},
 title={PCKV: Locally Differentially Private Correlated Key-Value Data Collection with Optimized Utility},
 booktitle={29th USENIX Security Symposium}, year={2020},
 url={https://www.usenix.org/conference/usenixsecurity20/presentation/gu}}
'''
# Keep verified metadata for the cited nearest works, not the whole old survey.
old=(B.parents[1]/'outputs/proposal_references.bib').read_text(encoding='utf-8')
import re
patterns=['Locally Differentially Private Truth Discovery','TTDI: Transformer','Spatiotemporal Non-Aligned','CAA-TDI:','Privacy-Preserving Data Completion With Location','Data Poisoning Attacks and Defenses to LDP','Privacy-Preserving Yet Vulnerable','PEFL:','Pattern-Sensitive Local Differential Privacy']
for block in re.findall(r'@(?:article|inproceedings)\{[\s\S]*?\n\}',old):
 if any(s in block for s in patterns):bib+=block+'\n\n'
(OUT/'references.bib').write_text(bib,encoding='utf-8')
print('REGISTRY',len(registry),'author source files',len(manifest))
