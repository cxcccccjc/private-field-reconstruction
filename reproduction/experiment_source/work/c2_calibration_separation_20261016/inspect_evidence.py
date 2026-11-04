from pathlib import Path
import pandas as pd
root=Path(__file__).resolve().parents[2]
d=root/'outputs/comprehensive_completion_20261016/analysis'
r=pd.read_csv(d/'replay_means.csv')
print('FAMILIES',r.family.unique().tolist())
print('PREFIX',r[r.family=='causal'].head(12).to_string(index=False))
c3=root/'outputs/c3_matched_controls_20261016'
s=pd.read_csv(c3/'paired_scenes.csv')
print('PAIR COLS',s.columns.tolist())
print(s[(s.metric=='rmse')&s.reference.isin(['GLS','Scalar-D10','Persistence'])].to_string(index=False))
print('CELL COLS',pd.read_csv(c3/'paired_cells.csv').columns.tolist())
print('PUBLIC COMPLETE',len(list((root/'outputs/c2_calibration_separation_20261016/public').glob('*.json'))))
