from pathlib import Path
import json
from collections import defaultdict
import numpy as np
import pandas as pd
from seedvig_exact_stats import evaluate,tails,holm
from seedvig_offline import score

import sys
n_cohort=int(sys.argv[1])
assert n_cohort in (61,54)
root=Path('artifacts/sadt/integrity')/str(n_cohort)
out=root/'audit'
out.mkdir(exist_ok=True)
def save(name,df):
    pd.DataFrame(df).to_csv(out/(name+".csv"),index=False)

from sadt_followup_core import shifted

def paired(d):
    v=evaluate(d)
    return dict(n=len(d),positive=int((d>0).sum()),median=d.median(),hl=v['hl'],lo=v['ci95'][0],hi=v['ci95'][1],
                lo90=v['ci90'][0],hi90=v['ci90'][1],p_two=min(1,2*min(tails(d,0))),p_tost=v['equivalence_p'])

sessions=pd.read_csv(root/'audit/sessions.csv')
subjects=pd.read_csv(root/'audit/subjects.csv')
checks=[]; draws=defaultdict(lambda:defaultdict(list)); errors=[]
for path in sorted((root/'sadt_outputs').glob('*.npz')):
    with np.load(path) as f:a={k:f[k] for k in f.files}
    h=json.loads(str(a['metadata']))
    s=h['subject']; cls=h['task']=='classification'
    for session,info in h['sessions'].items():
        g=a['session']==session
        if h['model']=='LR':
            data=json.loads((Path('artifacts/sadt/blind')/(session+'.json')).read_text())
            events=[r for r in data['rows'] if 'rt' in r]
            on=np.array([r['onset'] for r in events])
            resp=np.array([r['response'] for r in events])
            rt=(resp-on)/500
            ref=np.percentile(rt[resp<=300000],5)
            labels=[]
            for r in events:
                if r['reason']!='ok': continue
                t=r['onset']; history=rt[(on>=t-45000)&(on<t)&(resp<t)]
                labels.append(-1 if not len(history) else 2 if max(r['rt'],history.mean())<1.5*ref else 1 if min(r['rt'],history.mean())>2.5*ref else 0)
            np.testing.assert_array_equal(labels,a['label'][g])
            checks.append(dict(session=session,subject=s,retained=g.sum(),no_history=labels.count(-1),prefix=sum(g&a['prefix']),classified=sum(g&(a['label']>=0)),reference=ref))
        if cls and not sessions.loc[sessions.subject==s,'qualified'].iloc[0]:continue
        for suffix in ['full','fixed','immediate']:
            mask=g.copy()
            if suffix!='full':mask &= a[suffix]
            if cls:mask &= a['label']>=0
            y=a['label'][mask] if cls else np.log(a['rt'][mask])
            onset=a['onset'][mask]
            # Largest trial count in any 90 s window bounds the minimum index lag in both directions.
            gap=int(np.max(np.searchsorted(onset,onset+45000)-np.arange(len(y))))
            assert 2*gap<=len(y),(session,suffix,gap)
            rng=np.random.default_rng([20261203,*session.encode(),int(cls),len(y)])
            idx=rng.integers(gap,len(y)-gap+1,1000)
            base=a['source'][mask]
            base=base.argmax(1) if cls else base.astype(float)
            for method in ['source','coral','prior','adabn','head']:
                if method not in a or (method!='source' and suffix=='full'):continue
                if method=='source':
                    pred=base
                    ref=np.full(len(y),np.argmax(h['source_prior']) if cls else h['source_mean'],dtype=y.dtype)
                else:
                    ref=base
                    pred=a[method][mask[a['immediate']]]
                    pred=pred.argmax(1) if cls else pred.astype(float)
                if not cls:
                    err=pred-y
                    errors.append(dict(subject=s,session=session,model=h['model'],method=method,suffix=suffix,bias=err.mean(),abs_bias=abs(err.mean()),bias2=err.mean()**2,centered_mse=err.var(),mse=np.mean(err**2),rmse=np.sqrt(np.mean(err**2)),min_pred=pred.min(),max_pred=pred.max()))
                dk=shifted(y,pred,cls)-shifted(y,ref,cls)
                for j in (0,gap):
                    t=np.roll(y,j)
                    np.testing.assert_allclose(dk[j],score(t,pred,cls)-score(t,ref,cls),atol=1e-8)
                draws[h['task'],h['model'],method,suffix][s].append(np.r_[dk[0],dk[idx]])
checks=pd.DataFrame(checks)
assert checks.no_history.sum()=={61:107,54:89}[n_cohort] and len(checks)==n_cohort
save('trial_audit',checks)
errors=pd.DataFrame(errors)
save('error_components',errors)
null=[]
for key,by_subject in draws.items():
    v=np.median([np.mean(x,axis=0) for x in by_subject.values()],axis=0)
    obs=v[0]; b=v[1:]; hits=sum(b>=obs-1e-12)
    null.append(dict(zip(['task','model','method','suffix'],key),n=len(by_subject),median=obs,exceeds=hits,tail=(hits+1)/1001,lo=np.quantile(b,.025),hi=np.quantile(b,.975)))
save('sadt_shift',null)
contrasts=[];mech=[]
for suffix in ['fixed','immediate']:
    c=subjects.query("task=='classification' and qualified and suffix==@suffix").pivot(index='subject',columns=['model','method'],values='score')
    for l,r in [(('EEGNet','adabn'),(m,'source')) for m in ['LR','histC']]+[((m,'head'),(m,'prior')) for m in ['EEGNet','ShallowConvNet']]:
        contrasts.append(dict(suffix=suffix,left=' '.join(l),right=' '.join(r),lhs=c[l].median(),rhs=c[r].median(),**paired(c[l]-c[r])))
    q=subjects.query("task=='logRT' and model=='EEGNet' and suffix==@suffix")
    raw=errors.query("model=='EEGNet' and suffix==@suffix").groupby(['subject','method'],as_index=False).mean(numeric_only=True)
    for metric in ['r','offset','abs_bias','bias2','centered_mse','mse']:
        frame=(q if metric in ['r','offset'] else raw).pivot(index='subject',columns='method',values=metric)
        d=frame.adabn-frame.source
        result=paired(d);result.pop('p_tost')
        mech.append(dict(suffix=suffix,metric=metric,source=frame.source.median(),adapted=frame.adabn.median(),mean_change=d.mean(),**result))
save('paired',contrasts);save('mechanism',mech)
routes=sessions.query("task=='classification' and method=='head' and suffix!='full'")
assert len(routes)==4*n_cohort
save('fallback',routes[routes.route=='prior'])
print(pd.DataFrame(mech)[['suffix','metric','median','positive','mean_change','p_two']].round(6).to_string(index=False))
print(pd.DataFrame(contrasts)[['left','right','hl','lo','hi','p_two','p_tost']].round(5).to_string(index=False))
