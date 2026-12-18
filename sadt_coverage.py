"""Blind per-subject and per-session coverage for the external driving cohort."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

root=Path('artifacts/sadt')
cache=Path('SADT_pilot')
def classify(rt, trailing, reference):
    best=(rt<1.5*reference)&(trailing<1.5*reference)
    poor=(rt>2.5*reference)&(trailing>2.5*reference)
    return np.where(best,2,np.where(poor,1,0))

def summarize(frame):
    rows=[]
    for unit,g in frame:
        row=dict(unit=unit)
        for period in ['prefix','immediate','fixed']:
            h=g[g[period]]
            row[period+'_rt']=len(h)
            for key in ['causal']:
                counts=np.bincount(h.loc[h[key]>=0,key].astype(int),minlength=3)
                row[period+'_'+key]=int(counts.sum())
                row[period+'_'+key+'_counts']=counts.tolist()
                row[period+'_'+key+'_single']=np.count_nonzero(counts)==1
                row[period+'_'+key+'_degenerate']=counts.max()>.95*counts.sum()
        rows.append(row)
    return pd.DataFrame(rows)

def build():
    records=[json.loads(p.read_text()) for p in sorted((root/'blind').glob('*.json'))]
    all_rows=[];inventory=[]
    for rec in records:
        sid=rec['subject'];session=rec['session']
        events=pd.DataFrame([r for r in rec['rows'] if 'rt' in r])
        pre=events[events.response<=300000]
        rt=events.rt.to_numpy()
        onset=events.onset.to_numpy()
        response=events.response.to_numpy()
        trailing=np.array([rt[(onset>=t-45000)&(onset<t)&(response<t)].mean() if ((onset>=t-45000)&(onset<t)&(response<t)).any() else np.nan for t in onset])
        for key,ref in [('causal',pre.rt.quantile(.05))]:
            events[key]=np.where(np.isfinite(trailing)&np.isfinite(ref),classify(rt,trailing,ref),-1)
        g=events[events.reason=='ok'].copy()
        for col in ['prefix','immediate','fixed']:g[col]=g[col].astype(bool)
        g['session']=session;g['subject']=sid
        g['idx']=np.arange(len(g))
        with np.load(cache/(session+'.npz')) as f:
            assert np.array_equal(f['onset'],g.onset)
            assert (f['response'][f['prefix']]<=300000).all()
            assert (f['start'][f['fixed']]>=600000).all()
            assert (f['start'][f['immediate']]>=300000).all()
        all_rows.append(g)
        inventory.append(dict(session=session,subject=sid,minutes=rec['minutes'],deviations=len(rec['rows']),valid_rt=len(events),retained=len(g),ica=rec['ica_size'],codes=str(rec['event_codes'])))
    data=pd.concat(all_rows,ignore_index=True)
    sessions=summarize(data.groupby('session')).merge(pd.DataFrame(inventory),left_on='unit',right_on='session')
    sessions['eligible']=(sessions.prefix_causal>=10)&(sessions.fixed_causal>=50)
    sessions.to_csv(root/'sessions.csv',index=False)
    data=data[data.session.isin(sessions.loc[sessions.eligible,'session'])]
    subjects=summarize(data.groupby('subject'))
    subjects.to_csv(root/'subjects.csv',index=False)
    print(len(sessions),sessions.eligible.sum(),len(subjects),len(data))
    print(subjects.filter(regex='single|degenerate').sum())
    print(sessions[['minutes','prefix_causal','fixed_causal']].agg(['min','median','max']))
    data[['session','subject','idx','causal','prefix','fixed','immediate']].to_csv(cache/'trials.csv',index=False)
    out=root/'integrity'
    pkg=out/'sadt_v2'
    pkg.mkdir(exist_ok=True)
    d=pd.read_csv(cache/'trials.csv')
    d=d[d.session!='s04_051130m']
    cohorts=[]
    r=pd.read_csv(out/'prefix_rt.csv')
    for n,frame in [(61,d),(54,d[~d.session.isin(r[r.short].session)])]:
        folder=pkg/str(n);folder.mkdir(exist_ok=True)
        ids=sorted(frame.subject.unique())
        folds={}
        for held in ids:
            source=np.array([i for i in ids if i!=held])
            folds[held]=[dict(train=source[a].tolist(),valid=source[b].tolist()) for a,b in GroupKFold(3).split(source,groups=source)]
        (folder/'folds.json').write_text(json.dumps(dict(folds=folds,cohort=n),indent=2))
        frame.to_csv(folder/'trials.csv',index=False)
        summary=summarize(data[data.session.isin(frame.session)].groupby('subject'))
        eligible=summary.loc[~(summary.fixed_causal_degenerate|summary.immediate_causal_degenerate),'unit']
        q=frame[(frame.causal>=0)&frame.subject.isin(eligible)]
        cohorts.append(dict(rule='remove_s04' if n==61 else 'omit_short',sessions=frame.session.nunique(),subjects=len(ids),qualified=len(eligible),rt=len(frame),classified=(frame.causal>=0).sum(),qualified_trials=len(q),fixed=q.fixed.sum()))
        assert frame.session.nunique()==n and len(eligible)==25
    pd.DataFrame(cohorts).to_csv(out/'cohorts.csv',index=False)
if __name__=='__main__':build()
