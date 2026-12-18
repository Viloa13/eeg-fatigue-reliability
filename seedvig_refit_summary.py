"""Aggregate complete whole-label retraining replicates for primary zero-shot classification."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

root=Path('artifacts/seedvig_full')
out=root/'phase5'
observed=pd.read_csv(out/'classification_scores.csv')
observed=observed[observed.view.eq('local')]
rows=[]
for folder in sorted((root/'refit_null').glob('shift_*')):
    if len(list(folder.glob('loeo_primary_local_*.npz'))) != 69:
        continue
    for model,group in observed.groupby('model'):
        gains=[]
        for e in group.experiment:
            with np.load(folder/f'loeo_primary_local_{model}_{e}.npz') as f:
                meta=json.loads(str(f['metadata']))
                assert (meta['shift'],meta['experiment'],meta['model'])==(int(folder.name.split('_')[1]),e,model)
                gains.append(float(f['source_0_start0']-f['reference_start0']))
        assert len(gains)==23 and np.isfinite(gains).all()
        rows.append(dict(replicate=folder.name,model=model,median_gain=np.median(gains)))
d=pd.DataFrame(rows)
d.to_csv(out/'refit_draws.csv',index=False)
summary=[]
for model,g in d.groupby('model'):
    obs=observed[observed.model.eq(model)].src_gain.median()
    exceeds=(g.median_gain>=obs-1e-12).sum()
    summary.append(dict(model=model,completed=len(g),observed=obs,exceeds=exceeds,
                        final_tail=(1+exceeds)/101 if len(g)==100 else None))
pd.DataFrame(summary).to_csv(out/'refit_status.csv',index=False)
print(summary)
