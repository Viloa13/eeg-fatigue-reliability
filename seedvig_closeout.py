from pathlib import Path
import io,json,zipfile
import pandas as pd
import numpy as np
from seedvig_offline import score,qualified
from seedvig_exact_stats import evaluate,holm,tails,interval
root=Path('artifacts/seedvig_full')
out=root/'phase5'
def save(frame,name):
    frame.to_csv(out/(name+'.csv'),index=False)
    print(frame.round(5).to_string(index=False))
def effect(d):
    v=evaluate(np.asarray(d))
    return dict(hl=v['hl'],lo=v['ci95'][0],hi=v['ci95'][1],p0=tails(d,0)[0],p02=v['superiority_p'])
a=pd.read_csv(out/'classification_scores.csv')
a=a[a.view!='moving'].groupby(['model','experiment']).mean(numeric_only=True).reset_index()
d=pd.DataFrame([dict(model=m,**effect(g.tgt_gain)) for m,g in a.groupby('model')])
for col in ['p0','p02']:d[col+'_holm']=holm(d[col])
save(d,'target_majority')
reg=[]; old=[]; match=[]; moving=[]
def collect(f):
    meta=json.loads(str(f['metadata']))
    task=meta['task'];model=meta['model'];e=meta['experiment']
    y=f['truth'].astype(float);p=f['source_0']
    if task=='regression':
        base=np.sqrt(np.mean((y-meta['source_mean'])**2))
        rmse=np.sqrt(np.mean((y-p)**2))
        clipped=np.sqrt(np.mean((y-p.clip(0,1))**2))
        reg.append(dict(model=model,e=e,rmse=rmse,gain=base-rmse,clipped=clipped,clip_gain=base-clipped))
        return
    if task=='old':
        if qualified(y):old.append(dict(model=model,e=e,f1=score(y,p.argmax(1),True)))
        return
    if not all(qualified(y[j:]) for j in (0,75,150)):return
    for start in [75,150]:
        if meta.get('representation')=='moving':
            for key in f.files:
                if key.endswith('_10'):
                    gain=score(y[start:],f[key][start-75:].argmax(1),True)-score(y[start:],p[start:].argmax(1),True)
                    moving.append(dict(model=model,method=key[:-3],start=start,e=e,gain=gain))
        elif model in ['EEGNet','histC','LR']:
            pred=f['adabn_10'][start-75:] if model=='EEGNet' else p[start:]
            match.append(dict(model=model,e=e,start=start,f1=score(y[start:],pred.argmax(1),True)))
for path in list((root/'cpu').glob('loeo_*_local_*.npz'))+list((root/'cpu').glob('loeo_primary_moving_*.npz'))+list((root/'full_outputs').glob('loeo_*.npz')):
    with np.load(path) as f:collect(f)
with zipfile.ZipFile('artifacts/seedvig_week1/seedvig_sensitivity_results.zip') as z:
    for key in z.namelist():
        if key.startswith('loeo_old'):
            with np.load(io.BytesIO(z.read(key))) as f:collect(f)
r=pd.DataFrame(reg).groupby(['model','e']).mean().reset_index()
rr=pd.DataFrame([dict(model=m,**g[['rmse','gain','clipped','clip_gain']].median(),**effect(g.gain)) for m,g in r.groupby('model')]).drop(columns='p02')
rr['holm']=holm(rr.p0)
save(rr,'regression_clipping')
s=pd.read_csv(root/'sensitivity_summary.csv')
s=s[s.method.eq('source')]
o=s[(s.family=='loeo')&(s.task=='old')].merge(pd.DataFrame(old).groupby('model').f1.median(),on='model')
save(o,'old_threshold')
save(s[(s.family=='grouped')&(s.task=='primary_minus_old')].drop(columns=['p','holm']),'paired_threshold')
q=pd.DataFrame(match).pivot_table(index=['start','e'],columns='model',values='f1').reset_index()
save(pd.DataFrame([dict(start=j,n=len(g),EEGNet=g.EEGNet.median(),against=m,reference=g[m].median(),**effect(g.EEGNet-g[m])) for j,g in q.groupby('start') for m in ['LR','histC']]),'adapted_vs_source')
v=pd.DataFrame([dict(model=m,method=b,start=j,n=len(g),**effect(g.gain)) for (m,b,j),g in pd.DataFrame(moving).groupby(['model','method','start'])])
groups=v.groupby(['model','method'])
w=groups.p02.max().to_frame()
w['holm']=holm(w.p02)
w['status']=np.where(w.holm<.025,'Pass',np.where(groups.hi.min()<=.02,'Not Met','Insufficient Evidence'))
save(v.merge(w.drop(columns='p02'),on=['model','method']),'moving_calibration')
