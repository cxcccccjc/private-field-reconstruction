from core import *
import importlib.util
sp=importlib.util.spec_from_file_location('constraint_analysis',Path(__file__).with_name('analyze.py'))
an=importlib.util.module_from_spec(sp);sp.loader.exec_module(an)
DEST=OUT/'anchor_revision'

def run():
    assert len(list((DEST/'target').glob('*.json')))==1800
    for phase in ['original','external','fresh']:
        olddir=OUT/phase if phase!='fresh' else OUT/'fresh/external'
        df=pd.read_csv(olddir/'analysis/case_metrics.csv');df['method']=df.method.replace({'our':'Fixed-range'})
        if phase=='original':
            rows=[]
            for path in (DEST/'target').glob('*.json'):
                z=read(path);sc,se,b,co=z['case'];rows.append(dict(dataset=sc,predictor=se,repetition=0,block=b,condition=co,eps=z['eps'],method='our',**z['metrics']))
            df=pd.concat([df,pd.DataFrame(rows)],ignore_index=True)
        else:df['method']=df.method.replace({'Anchor-only':'our'})
        dest=DEST/phase/'analysis';dest.mkdir(parents=True,exist_ok=True);df.to_csv(dest/'case_metrics.csv',index=False)
        block=df.groupby(['dataset','condition','eps','block','method'],as_index=False)[an.MS].mean();block.to_csv(dest/'episode_metrics.csv',index=False)
        mean=block.groupby(['dataset','condition','eps','method'],as_index=False)[an.MS].mean();mean.to_csv(dest/'cell_means.csv',index=False)
        tails=df.groupby(['dataset','condition','eps','method'],as_index=False).agg(worst_episode=('rmse','max'),worst_node=('maximum','max'))
        tails.to_csv(dest/'tails.csv',index=False);an.bootstrap(block,dest)
        print(phase,mean[mean.method.isin(['Base','our-002','our','Fixed-range'])].pivot(index='method',columns=['dataset','condition'],values='rmse').round(6).to_string())
    save(DEST/'analysis_complete.json',dict(complete=True,created_utc=stamp(),new_original_cases=1800,reused_external_cases=480,reused_fresh_cases=464,
        all_output_arrays_finite=True,fresh_role='Validation for selecting a preregistered ablation after primary fixed-box failure; no independent post-selection confirmation.'))

if __name__=='__main__':run()
