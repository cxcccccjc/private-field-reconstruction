from supplement_runtime import *
import re

def run():
    root=OUT/'report';rows=pd.read_csv(OUT/'external/analysis/dataset_metadata.csv').set_index('dataset')
    labels={'traffic_la':'Traffic (LA)','air_italy':'AQ (Italy)','co2_room':'CO$_2$ (room)'}
    body=[]
    for key in ['traffic_la','air_italy','co2_room']:
        z=rows.loc[key];body.append(f"{labels[key]} & {int(z.valid_windows)} & {int(z.train_windows)} & {int(z.public_selection_episodes)} & 20 & {int(z.target_calendar_days)} \\\\\\hline")
    text=r'''\begin{table}[!tbp]\centering
\caption{External-data coverage. A window contains eight valid observations. Public denotes selection episodes, separate from error-calibration episodes; days counts target calendar days, not independent sites.}\label{tab:data}
\apptablebody{datasets}{\begin{tabular}{|l|r|r|r|r|r|}\hline
Source & Windows & Train & Public & Target & Days\\\hline
'''+ '\n'.join(body)+r'''
\end{tabular}}
\end{table}
'''
    (root/'tables/datasets.tex').write_text(text,encoding='utf8')
    bib=(ROOT/'outputs/current_manuscript/references_verified.bib').read_text(encoding='utf8')
    entries=re.split(r'(?=^@)',bib,flags=re.M);keep=[]
    for key in ['time_dmf','ttdi','pckv']:
        found=[s for s in entries if re.match(r'@\w+\{'+key+r',',s)];assert len(found)==1;keep+=found
    data=read(OUT/'contract.json')['datasets']
    for key,label in [('air_italy','newair'),('traffic_la','newtraffic'),('co2_room','newroom')]:
        z=data[key];keep.append('@misc{'+label+',\n  author = {{UCI Machine Learning Repository}},\n  title = {{'+z['title']+'}},\n  doi = {'+z['doi']+'},\n  url = {'+z['page']+'},\n  note = {Public dataset, accessed October 15, 2026}\n}\n')
    (root/'supplement_refs.bib').write_text('\n'.join(keep),encoding='utf8')
    print('REPORT METADATA WRITTEN')

if __name__=='__main__':run()
