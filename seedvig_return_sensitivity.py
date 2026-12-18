from pathlib import Path
import io,json,zipfile,itertools
import numpy as np
import pandas as pd
from scipy.io import loadmat
from seedvig_offline import qualified,score
from seedvig_exact_stats import interval, tails, holm

root=Path('artifacts/seedvig_full')
week=Path('artifacts/seedvig_week1')
manifest=json.loads((week/'data_and_folds.json').read_text())
names=manifest['experiments']
raw={e:loadmat(Path('SEED-VIG/perclos_labels')/(e+'.mat'))['perclos'].ravel() for e in names}
families=[('loeo','old'),('grouped','primary'),('grouped','old'),('grouped','regression')]
nets=['EEGNet','ShallowConvNet']
rows=[]
def audit(f):
    m=json.loads(str(f['metadata']))
    fam,t,e,model=[m[k] for k in ['family','task','experiment','model']]
    fold=next(v for v in manifest[fam] if e in v['test'])
    assert set(m['test'])==set(fold['test'])
    cls=t!='regression'
    y=f['truth']
    np.testing.assert_array_equal(f['epoch'],np.arange(885))
    np.testing.assert_array_equal(f['perclos'],raw[e])
    cuts=[.15,.35] if t=='old' else [.35,.70]
    np.testing.assert_allclose(y,np.digitize(raw[e],cuts) if cls else raw[e])
    source=f['source_0']
    source=source.argmax(1) if cls else source
    ref=np.full(885,np.argmax(m['source_prior']) if cls else m['source_mean'])
    preds=set(f.files)-{'perclos','truth','metadata','epoch'}
    if model in nets:
        assert preds=={'source_0'}|{f'{a}_{k}' for a in ['head','adabn']+(['prior'] if cls else []) for k in [5,10,15,20]}
    for key in preds:
        method,k=key.split('_');k=int(k)
        b=m['budgets'][str(k)]
        n=k*60//8; start=(k*60+7)//8
        assert b['n']==n and b['start']==start
        pred=f[key]
        assert pred.shape==((885-start,3) if cls else (885-start,)) and np.isfinite(pred).all()
        if cls:
            assert b['counts']==np.bincount(y[:n].astype(int),minlength=3).tolist()
            assert pred.min()>=0
            np.testing.assert_allclose(pred.sum(1),1,atol=1e-5)
            pred=pred.argmax(1)
        if k not in [0,10]:continue
        ok=not cls or (qualified(y) and (k==0 or (qualified(y[75:]) and qualified(y[150:]))))
        for j in ([0] if not k else [75,150]):
            gain=score(y[j:],pred[j-start:],cls)-score(y[j:],(source if k else ref)[j:],cls)
            rows.append(dict(family=fam,task=t,experiment=e,model=model,method=method,start=j,eligible=ok,gain=gain))
with zipfile.ZipFile(week/'seedvig_sensitivity_results.zip') as z:
    expected={f'{fam}_{t}_{m}_20261203_{e}.npz' for fam,t in families for m,e in itertools.product(nets,names)}
    assert len(z.namelist())==len(expected) and set(z.namelist())==expected
    for filename in sorted(expected):
        with np.load(io.BytesIO(z.read(filename))) as f:
            m=json.loads(str(f['metadata']))
            assert filename=='{family}_{task}_{model}_{seed}_{experiment}.npz'.format(**m)
            audit(f)
for p in list((root/'cpu').glob('*_local_*.npz'))+list((root/'full_outputs').glob('*_20261203_*.npz')):
    with np.load(p) as f:audit(f)
df=pd.DataFrame(rows)
df.to_csv(root/'sensitivity_units.csv',index=False)
cols=['family','model','method','start','experiment']
good=df[df.eligible]
paired=good[good.task=='primary'].merge(good[good.task=='old'],on=cols)
paired['gain']=paired.gain_x-paired.gain_y
paired['task']='primary_minus_old'
allrows=pd.concat([good,paired],ignore_index=True)
allrows['unit']=[e.split('_')[0] if fam=='grouped' else e for fam,e in zip(allrows.family,allrows.experiment)]
keys=['family','task','model','method','start']
units=allrows.groupby(keys+['unit']).gain.mean().reset_index()
results=[]
for vals,g in units.groupby(keys):
    d=g.gain.to_numpy()
    w=(d[:,None]+d)/2
    hl=np.median(w[np.triu_indices(len(d))])
    lo,hi=interval(d,.025)
    results.append(dict(zip(keys,vals),n=len(d),hl=hl,lower=lo,upper=hi,median=np.median(d),p=tails(d,.02)[0] if vals[1] in ['primary','old'] else np.nan))
s=pd.DataFrame(results)
for (fam,t),g in s[s.task.isin(['primary','old'])].groupby(['family','task']):
    for block in [g[g.method=='source'],g[g.method!='source']]:
        ps=block.groupby(['model','method']).p.max()
        adj=dict(zip(ps.index,holm(ps.values)))
        for i,r in block.iterrows():s.loc[i,'holm']=adj[r.model,r.method]
s.to_csv(root/'sensitivity_summary.csv',index=False)
print(s[(s.method=='source')&(s.model.isin(nets))].round(4).to_string(index=False))
print(s[(s.method!='source')&(s.holm<.025)].groupby(['family','task','model','method']).size())
