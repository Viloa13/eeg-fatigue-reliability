from pathlib import Path
import json,numpy as np,pandas as pd

from seedvig_offline import score,qualified
rows=[]
for f in sorted(Path('artifacts/seedvig_full/full_outputs').glob('loeo_primary_EEGNet_*.npz')):
 with np.load(f) as v:
  y=v['truth'];m=json.loads(str(v['metadata']));start=m['budgets']['10']['start']
  if not all(qualified(y[j:]) for j in (0,150,start)):continue
  for label,j in [('fixed',150),('immediate',start)]:
   rows.append([m['experiment'],m['seed'],label,score(y[j:],v['adabn_10'][j-start:].argmax(1),True),score(y[j:],v['source_0'][j:].argmax(1),True)])
d=pd.DataFrame(rows,columns=['experiment','seed','suffix','adapted','frozen'])
assert d.groupby(['experiment','suffix']).seed.nunique().eq(3).all() and len(d)==132
d.to_csv('seed_pairs.csv',index=False)

