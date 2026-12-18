"""SADT subject LOSO. Run beside the pilot scripts with the existing SADT_pilot cache."""
import argparse
import csv
import json
import time
from pathlib import Path
import numpy as np
from sadt_pilot import (torch, train, forward, fit_head, prior_model, prefix_adabn,
                        StandardScaler, model, covariance_root, predict, threadpool_limits,
                        peak_ram_gib)

SEED = 20261203
NETS = ('EEGNet','ShallowConvNet')
TASKS = {'logRT': ('ridge','histR',*NETS), 'classification': ('LR','histC',*NETS)}

def load_cache(folder, device, cohort):
    index=Path('artifacts/sadt/integrity/sadt_v2')/str(cohort)
    spec = json.loads((index/'folds.json').read_text())
    with (index/'trials.csv').open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    subjects = np.array([r['subject'] for r in rows])
    sessions = np.array([r['session'] for r in rows])
    assert set(subjects)==set(spec['folds']) and 's04' not in subjects
    assert ('s05_051120m' in sessions)==(cohort==61)
    included=set(sessions)
    with (folder/'trials.csv').open(newline='') as f:
        existing=[row for row in csv.DictReader(f) if row['session'] in included]
    assert existing==rows
    arrays = {k: np.array([r[k]=='True' for r in rows]) for k in ('prefix','immediate','fixed')}
    arrays['label'] = np.array([int(r['causal']) for r in rows])
    arrays['idx'] = np.array([int(r['idx']) for r in rows])
    wave = torch.empty((len(rows),30,1500),device=device)
    de = np.empty((len(rows),150))
    parts = {k:[] for k in ('rt','start','onset','response','offset')}
    for session in dict.fromkeys(sessions):
        ids = np.flatnonzero(sessions==session)
        assert np.all(subjects[ids]==session.split('_')[0])
        assert np.array_equal(ids,np.arange(ids[0],ids[-1]+1))
        assert np.array_equal(arrays['idx'][ids],np.arange(len(ids)))
        with np.load(folder/(session+'.npz')) as f:
            for key in parts:
                parts[key].append(f[key])
            for key in ('prefix','immediate','fixed'):
                assert np.array_equal(arrays[key][ids],f[key])
            x = f['wave']
            assert np.isfinite(x).all()
            wave[ids[0]:ids[-1]+1].copy_(torch.from_numpy(x))
            de[ids] = f['de']
    arrays.update({k:np.concatenate(v) for k,v in parts.items()})
    assert np.isfinite(de).all() and (arrays['rt']>0).all()
    assert np.array_equal(arrays['prefix'],arrays['response']<=300000)
    assert np.array_equal(arrays['immediate'],arrays['start']>=300000)
    assert np.array_equal(arrays['fixed'],arrays['start']>=600000)
    assert np.all(arrays['onset']-arrays['start']==1500)
    np.testing.assert_allclose(arrays['rt'],(arrays['response']-arrays['onset'])/500)
    return spec,subjects,sessions,arrays,wave,de

def partitions(subjects, held, valid, parts):
    source = np.flatnonzero((subjects!=held)&valid)
    splits = []
    for part in parts:
        tr,va = [np.flatnonzero(valid&np.isin(subjects,part[k])) for k in ('train','valid')]
        assert not set(subjects[tr]) & set(subjects[va])
        assert np.array_equal(np.sort(np.r_[tr,va]),source)
        splits.append((tr,va))
    assert len(splits)==3
    assert np.array_equal(np.sort(np.concatenate([va for _,va in splits])),source)
    return source,splits

def deep_fit(name,wave,y,source,splits,cls):
    yt = torch.as_tensor(y,device=wave.device,dtype=torch.long if cls else torch.float32)
    candidates = []
    curves = []
    for lr in (.001,.0003):
        group = []
        for tr,va in splits:
            net,_,_,loss = train(name,wave,yt,tr,va,cls,lr,20 if cls else 60)
            group.append(loss)
        curves.append(group)
        candidates.append((float(np.mean([min(x) for x in group])),lr,
                           int(np.median([np.argmin(x)+1 for x in group]))))
    _,lr,epochs = min(candidates)
    net,norm,prior,_ = train(name,wave,yt,source,[],cls,lr,epochs)
    def infer(pref,all_ids,test,unlabeled):
        x = norm(wave[pref])
        head,route = fit_head(net,x,yt[pref],prior,.1,.0003,20)
        def output(network,ids):
            values = forward(network,norm(wave[ids]))
            return (values.softmax(1) if cls else values[:,0]).cpu().numpy()
        predictions = dict(source=output(net,all_ids),adabn=output(prefix_adabn(net,norm(wave[unlabeled]),32),test),
                           head=output(head,test))
        if cls:
            predictions['prior'] = output(prior_model(net,prior,yt[pref]),test)
        return predictions,route
    return infer,dict(lr=lr,epochs=epochs,candidates=candidates,validation=curves,
                      head_gamma=.1,head_lr=.0003,head_steps=20)

def classical_fit(name,de,y,source,splits,cls):
    params = [7,15] if name.startswith('hist') else [.1,1.]
    curves = []
    for param in params:
        losses = []
        for tr,va in splits:
            scale = StandardScaler().fit(de[tr])
            estimator = model(name,param).fit(scale.transform(de[tr]),y[tr])
            pred = predict(estimator,scale.transform(de[va]))
            if cls:
                assert np.array_equal(estimator.classes_,[0,1,2])
                losses.append(float(-np.log(pred[np.arange(len(va)),y[va]].clip(1e-15)).mean()))
            else:
                losses.append(float(np.mean((pred-y[va])**2)))
        curves.append(losses)
    best = params[np.argmin(np.mean(curves,axis=1))]
    scale = StandardScaler().fit(de[source])
    z = scale.transform(de[source])
    estimator = model(name,best).fit(z,y[source])
    root = covariance_root(z,.5)
    def infer(pref,all_ids,test,unlabeled):
        x = scale.transform(de[unlabeled])
        u = scale.transform(de[test])
        target = (u-x.mean(0))@covariance_root(x,-.5)@root+z.mean(0)
        predictions = dict(source=predict(estimator,scale.transform(de[all_ids])),
                           coral=predict(estimator,target))
        if name=='LR':
            prior = np.bincount(y[source],minlength=3)/len(source)
            q = predict(estimator,u)*(np.bincount(y[pref],minlength=3)+75*prior)/prior
            predictions['prior'] = q/q.sum(1,keepdims=True)
        return predictions,None
    return infer,dict(param=best,candidates=params,validation=curves)

def validate(path,held,task,name,ids,arrays,sessions):
    cls = task=='classification'
    methods = ['source']+(['adabn','head'] if name in NETS else ['coral'])
    if cls and name!='histC':
        methods.append('prior')
    with np.load(path) as f:
        meta = json.loads(str(f['metadata']))
        assert (meta['subject'],meta['task'],meta['model'])==(held,task,name)
        assert np.array_equal(f['session'],sessions[ids])
        for key in arrays:
            assert np.array_equal(f[key],arrays[key][ids])
        for key in methods:
            count = len(ids) if key=='source' else int(arrays['immediate'][ids].sum())
            a = f[key]
            assert a.shape==((count,3) if cls else (count,)) and np.isfinite(a).all()
            if cls:
                assert a.min()>=0 and np.allclose(a.sum(1),1,atol=1e-5)

def run(cache,out):
    spec,subjects,sessions,arrays,wave,de = cache
    out.mkdir(exist_ok=True,parents=True)
    expected = []
    for held,parts in spec['folds'].items():
        outer = subjects==held
        ids = np.flatnonzero(outer)
        for task,names in TASKS.items():
            cls = task=='classification'
            y = arrays['label'].copy() if cls else np.log(arrays['rt'])
            y[outer & ~arrays['prefix']] = -1 if cls else np.nan
            valid = y>=0 if cls else np.isfinite(y)
            source,splits = partitions(subjects,held,valid,parts)
            for name in names:
                path = out/f'{held}_{task}_{name}.npz'
                expected.append(path.name)
                if path.exists():
                    with np.load(path) as prev:
                        assert json.loads(str(prev['metadata']))['inner']==parts
                    validate(path,held,task,name,ids,arrays,sessions)
                    continue
                print('Starting',path.stem,flush=True)
                start = time.perf_counter()
                deep = name in NETS
                fit = deep_fit if deep else classical_fit
                infer,hp = fit(name,wave if deep else de,y,source,splits,cls)
                meta = dict(subject=held,task=task,model=name,seed=SEED,selected=hp,
                            source_prior=(np.bincount(y[source],minlength=3)/len(source)).tolist() if cls else None,
                            source_mean=None if cls else float(y[source].mean()),sessions={},inner=parts)
                outputs = {}
                for s in dict.fromkeys(sessions[ids]):
                    group = ids[sessions[ids]==s]
                    pref = group[arrays['prefix'][group]&valid[group]]
                    test = group[arrays['immediate'][group]]
                    assert len(pref) and len(test) and np.all(outer[pref])
                    assert arrays['response'][pref].max()<=300000<=arrays['start'][test].min()
                    predictions,route = infer(pref,group,test,group[arrays["prefix"][group]])
                    meta['sessions'][s]=dict(n=int(len(pref)),route=route,
                        counts=np.bincount(y[pref],minlength=3).tolist() if cls else None)
                    for key,value in predictions.items():
                        outputs.setdefault(key,[]).append(value)
                del infer
                meta['seconds'] = time.perf_counter()-start
                payload = {k:np.concatenate(v) for k,v in outputs.items()}
                payload.update({k:v[ids] for k,v in arrays.items()})
                temp = path.with_suffix('.tmp')
                with temp.open('wb') as stream:
                    np.savez_compressed(stream,metadata=json.dumps(meta,allow_nan=False),
                                        session=sessions[ids],**payload)
                validate(temp,held,task,name,ids,arrays,sessions)
                temp.replace(path)
                print('Saved',path.name,round(meta['seconds'],1),'s',flush=True)
    assert set(expected)=={p.name for p in out.glob('*.npz')}
    return len(expected)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--data',type=Path,default=Path('SADT_pilot'))
    parser.add_argument('--cohort',type=int,required=True,choices=(61,54))
    args=parser.parse_args()
    size=args.cohort
    subjects,events,labels={61:(26,25014,24907),54:(25,23442,23353)}[size]
    dest=Path(f'sadt_outputs_{size}')
    if not torch.cuda.is_available() or not __debug__:
        raise RuntimeError('CUDA and Python assertions required')
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    started=time.perf_counter()
    with threadpool_limits(1):
        cache=load_cache(args.data,'cuda',size)
        assert len(cache[0]['folds'])==subjects and len(cache[1])==events and len(set(cache[2]))==size
        assert (cache[3]['label']>=0).sum()==labels
        print('LOSO',subjects,'subjects',size,'sessions',events,'trials',flush=True)
        count=run(cache,dest)
    assert count==subjects*8
    report=dict(complete=True,files=count,seed=SEED,subjects=subjects,sessions=size,
                device=torch.cuda.get_device_name(),version=str(torch.__version__),
                peak_gpu_gib=torch.cuda.max_memory_allocated()/2**30,peak_ram_gib=peak_ram_gib(),
                invocation_seconds=time.perf_counter()-started)
    (dest/'complete.json').write_text(json.dumps(report,indent=2))
    import zipfile
    with zipfile.ZipFile(f'sadt_results_{size}.zip','w') as archive:
        for file in sorted(dest.iterdir()):
            if file.suffix in ('.npz','.json'):archive.write(file,file.name)
    print('Completed SADT LOSO',count,'validated files',f'sadt_results_{size}.zip')
