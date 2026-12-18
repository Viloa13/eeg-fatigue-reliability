from pathlib import Path
import pandas as pd,numpy as np
from seedvig_exact_stats import evaluate,tails,holm
root=Path('artifacts/sadt/integrity')
out=Path('artifacts/revision_v2');out.mkdir(exist_ok=True)
x,y=[pd.read_csv(root/str(n)/'audit/sessions.csv') for n in (61,54)]
keys=['subject','session','task','model','method','suffix']
m=x.merge(y,on=keys,suffixes=('_61','_54'),validate='one_to_one')
assert len(m)==len(y) and (m.n_61==m.n_54).all()
assert (m.qualified_61==m.qualified_54).all()
for col in ('score','gain','diag_gain'):
    np.testing.assert_allclose(m[col+'_54'].isna(),m[col+'_61'].isna())
results=[]
for key,g in m.groupby(keys[2:]):
    b=g.groupby('subject').mean(numeric_only=True)
    assert len(b)==25
    sign=1 if key[0]=='classification' else -1
    d=sign*(b.score_54-b.score_61)
    v=evaluate(d.values)
    results.append(dict(zip(keys[2:],key),subjects=len(b),sessions=len(g),score61=b.score_61.median(),score54=b.score_54.median(),hl_54_better=v['hl'],lo=v['ci95'][0],hi=v['ci95'][1],p_two=min(1,2*min(tails(d,0))),diag_gain61=evaluate(b.diag_gain_61.values)['hl'] if key[0]=='classification' else None))
a=pd.DataFrame(results)
a['holm_54_contrasts']=holm(a.p_two)
a.to_csv(out/'shared_sessions.csv',index=False)
print(a[a.suffix=='full'].round(4).to_string(index=False))
print(a.holm_54_contrasts.min())
