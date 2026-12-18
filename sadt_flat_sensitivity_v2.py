from pathlib import Path
import argparse,json
import numpy as np
import pandas as pd
from seedvig_exact_stats import evaluate,holm,tails
from seedvig_offline import score
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

ap=argparse.ArgumentParser()
ap.add_argument('--data',type=Path,default=Path('SADT_pilot'))
ap.add_argument('cohort',choices=['61','54'])
args=ap.parse_args()
out=Path('artifacts/sadt/integrity')/args.cohort/'audit'
base=out.parent/'sadt_outputs'
sessions=pd.read_csv(out.parents[1]/'sadt_v2'/args.cohort/'trials.csv').session.unique()
features={};rt={};bad={};counts=[];ridge=[]
for s in sessions:
    with np.load(args.data/(s+'.npz')) as f:
        features[s]=f['de'].astype(float);rt[s]=np.log(f['rt'])
        floor=np.float32(.5*np.log(2*np.pi*np.e*np.finfo(float).tiny))
        flat=(features[s].reshape(-1,30,5)==floor).all(2)
        wave=f['wave']
        np.testing.assert_array_equal(flat,np.ptp(wave,axis=2)==0)
        bad[s]=flat.any(1)
        counts.append(dict(session=s,subject=s.split('_')[0],total=len(flat),flat=bad[s].sum(),channel_windows=flat.sum(),
            prefix=sum(bad[s]&f['prefix']),fixed=sum(bad[s]&f['fixed']),immediate=sum(bad[s]&f['immediate'])))
counts=pd.DataFrame(counts)
counts.to_csv(out/'flat_sessions.csv',index=False)
print(counts.query('flat>0').to_string(index=False),counts.sum(numeric_only=True),flush=True)
def power(x,q,lam):
    vals,v=np.linalg.eigh(np.cov(x,rowvar=False)+lam*np.eye(150))
    return (v*vals**q)@v.T
rows=[]
with threadpool_limits(1):
 for path in sorted(base.glob('*.npz')):
    with np.load(path) as f:a={k:f[k] for k in f.files}
    h=json.loads(str(a['metadata']));sub=h['subject'];cls=h['task']=='classification'
    if h['model']=='ridge':
        train=[i for i in sessions if not i.startswith(sub+'_')]
        x=np.vstack([features[i] for i in train])
        sc=StandardScaler().fit(x);z=sc.transform(x)
        reg=Ridge(alpha=h['selected']['param']).fit(z,np.concatenate([rt[i] for i in train]))
        roots={l:power(z,.5,l) for l in [.01,.1,1.]}
    for s in h['sessions']:
        g=a['session']==s
        if h['model']=='ridge':
            u=sc.transform(features[s])
            pref=u[a['prefix'][g]]
            mask=a['fixed'][g]
            for lam,sr in roots.items():
                transform=power(pref,-.5,lam)@sr
                p=reg.predict((u[mask]-pref.mean(0))@transform+z.mean(0))
                if lam==.01:np.testing.assert_allclose(p,a['coral'][(g&a['fixed'])[a['immediate']]],atol=1e-7)
                for view,t in [('all',np.ones(len(p),bool)),('nonflat',~bad[s][mask])]:
                    y=rt[s][mask][t]
                    r=np.sqrt(np.mean((p[t]-y)**2));b=np.sqrt(np.mean((a['source'][g][mask][t]-y)**2))
                    ridge.append(dict(subject=sub,session=s,lam=lam,view=view,rmse=r,baseline=b,gain=b-r,norm=np.linalg.norm(transform,2)))
        for interval in ('full','fixed','immediate'):
            ok=~bad[s]
            if cls:ok=ok&(a['label'][g]>=0)
            if interval!='full':ok=ok&a[interval][g]
            y=a['label'][g][ok] if cls else rt[s][ok]
            assert len(y)>0
            raw=a['source'][g][ok]
            for k in ('source','adabn','head','prior','coral'):
                if k not in a or (k!='source' and interval=='full'):continue
                p=raw if k=='source' else a[k][g[a['immediate']]][ok[a['immediate'][g]]]
                if cls:
                    p=p.argmax(1)
                    ref=raw.argmax(1) if k!='source' else np.full_like(y,np.argmax(h['source_prior']))
                else:ref=raw if k!='source' else np.full_like(y,h['source_mean'])
                val=score(y,p,cls);b=score(y,ref,cls)
                rows.append(dict(subject=sub,session=s,task=h['task'],model=h['model'],method=k,suffix=interval,n=len(y),absolute=val if cls else -val,baseline=b if cls else -b,gain=val-b))
pd.DataFrame(rows).to_csv(out/'nonflat_sessions.csv',index=False)
def summarize(g):
    u=g.groupby('subject').mean(numeric_only=True);d=u.gain.values
    v=evaluate(d)
    return dict(subjects=len(d),sessions=len(g),absolute=u.absolute.median(),baseline=u.baseline.median(),hl=v['hl'],lo=v['ci95'][0],hi=v['ci95'][1],p_zero=tails(d,0)[0],p_sup=v['superiority_p'] if 'task' in g and g.task.iloc[0]=='classification' else np.nan)
ridge=pd.DataFrame(ridge).rename(columns={'rmse':'absolute'})
rr=pd.DataFrame([dict(view=v,lam=l,**summarize(g),median_norm=g.norm.median(),max_rmse=g.absolute.max()) for (v,l),g in ridge.groupby(['view','lam'])])
rr.to_csv(out/'ridge_lambda.csv',index=False)
print(rr.round(4).to_string(index=False))
df=pd.DataFrame(rows)
q=set(pd.read_csv(base.parent/'subjects.csv').query('not fixed_causal_degenerate and not immediate_causal_degenerate').unit)
df=df[(df.task=='logRT')|df.subject.isin(q)]
keys=['task','model','method','suffix']
t=pd.DataFrame([dict(zip(keys,k),**summarize(g)) for k,g in df.groupby(keys)])
for _,g in t[t.method=='source'].groupby(['task','suffix']):
    t.loc[g.index,'p_zero_holm']=holm(g.p_zero)
    if g.task.iloc[0]=='classification':t.loc[g.index,'p_sup_holm']=holm(g.p_sup)
for _,g in t[t.method!='source'].groupby('task'):
    pairs=g.groupby(['model','method'])
    p=holm(pairs.p_zero.max())
    sup=holm(pairs.p_sup.max()) if g.task.iloc[0]=='classification' else None
    for i,(_,b) in enumerate(pairs):
        t.loc[b.index,'p_zero_joint']=p[i]
        if sup is not None:t.loc[b.index,'p_sup_joint']=sup[i]
t.to_csv(out/'nonflat_tests.csv',index=False)
print(t.query("suffix=='full' or (method=='coral' and suffix=='fixed')").round(4).to_string(index=False))
