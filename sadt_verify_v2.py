from pathlib import Path
import json,zipfile,io
import pandas as pd,numpy as np
from sadt_coverage import summarize
root=Path('artifacts/sadt/integrity')
for n,ns,nt,nc in [(61,26,25014,24907),(54,25,23442,23353)]:
    meta=root/'sadt_v2'/str(n)
    out=root/str(n)
    dest=out/'sadt_outputs'
    dest.mkdir(exist_ok=True,parents=True)
    d=pd.read_csv(meta/'trials.csv')
    folds=json.loads((meta/'folds.json').read_text())['folds']
    assert len(d)==nt and (d.causal>=0).sum()==nc and set(d.subject)==set(folds) and 's04' not in folds
    assert len(folds)==ns and d.session.nunique()==n
    refs=pd.read_csv(root/'prefix_rt.csv')
    assert set(d.session)==set(refs.loc[refs.unique_record & ((n==61)|~refs.short),'session'])
    stats=[]
    for s,g in d.groupby('subject'):
        r=dict(unit=s)
        for key in ['fixed','immediate','prefix']:
            y=g.loc[g[key]&(g.causal>=0),'causal']
            r[key+'_rt']=g[key].sum();r[key+'_causal']=len(y)
            r[key+'_causal_degenerate']=y.value_counts(normalize=True).max()>.95
        stats.append(r)
        parts=folds[s]
        assert sorted(i for k in parts for i in k['valid'])==sorted(set(folds)-{s})
        assert all(set(k['train']+k['valid'])==set(folds)-{s} and not set(k['train'])&set(k['valid']) for k in parts)
    pd.DataFrame(stats).to_csv(out/'subjects.csv',index=False)
    tasks={'classification':['LR','histC','EEGNet','ShallowConvNet'],'logRT':['ridge','histR','EEGNet','ShallowConvNet']}
    expected={f'{s}_{task}_{m}.npz':(s,task,m) for s in folds for task in tasks for m in tasks[task]}
    with zipfile.ZipFile(f'sadt_results_{n}.zip') as z:
        assert sorted(z.namelist())==sorted([*expected,'complete.json'])
        report=json.loads(z.read('complete.json'))
        assert report['complete'] and report['files']==8*ns and report['subjects']==ns and report['sessions']==n
        for file,(s,task,m) in expected.items():
            blob=z.read(file)
            with np.load(io.BytesIO(blob)) as f:a={k:f[k] for k in f.files}
            h=json.loads(str(a['metadata']))
            assert (h['subject'],h['task'],h['model'],h['seed'])==(s,task,m,20261203) and h['inner']==folds[s]
            g=d[d.subject==s]
            for k in ('session','idx','prefix','fixed','immediate','label'):
                assert np.array_equal(a[k],g['causal' if k=='label' else k].values)
            assert set(h['sessions'])==set(g.session)
            assert (a['rt']>0).all() and np.array_equal(a['onset']-a['start'],np.full(len(g),1500))
            np.testing.assert_allclose(a['rt'],(a['response']-a['onset'])/500)
            assert np.array_equal(a['response']<=300000,a['prefix'])
            for k,t in [('fixed',600000),('immediate',300000)]:assert np.array_equal(a['start']>=t,a[k])
            cls=task=='classification'
            for k in ['source']+(['head','adabn'] if m in ['EEGNet','ShallowConvNet'] else ['coral'])+(['prior'] if cls and m!='histC' else []):
                x=a[k];l=len(g) if k=='source' else g.immediate.sum()
                assert x.shape==((l,3) if cls else (l,)) and np.isfinite(x).all()
                if cls:assert x.min()>=0 and np.allclose(x.sum(1),1,atol=1e-5)
            (dest/file).write_bytes(blob)
        (out/'complete.json').write_text(json.dumps(report,indent=2))
    print(n,'passed',len(expected),flush=True)
