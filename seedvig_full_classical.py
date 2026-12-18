"""Grouped nested CV and matched prefix adaptation on the two released feature views."""
import argparse,json
from pathlib import Path
import numpy as np
from scipy.io import loadmat
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression,Ridge
from sklearn.ensemble import HistGradientBoostingClassifier,HistGradientBoostingRegressor
from sklearn.metrics import f1_score
from threadpoolctl import threadpool_limits

BUDGETS=[(5,37,38),(10,75,75),(15,112,113),(20,150,150)]

def model(name,param):
    if name in ('LR','balancedLR'):
        return LogisticRegression(C=param,class_weight='balanced' if name=='balancedLR' else None,max_iter=1000)
    if name=='ridge':return Ridge(alpha=param)
    cls=HistGradientBoostingClassifier if name=='histC' else HistGradientBoostingRegressor
    return cls(max_leaf_nodes=param,max_iter=60,early_stopping=False,random_state=20261203)

def predict(m,x):
    return m.predict_proba(x) if hasattr(m,'predict_proba') else m.predict(x)

def covariance_root(x,power):
    values,vec=np.linalg.eigh(np.cov(x,rowvar=False)+.01*np.eye(x.shape[1]))
    return (vec*values**power)@vec.T

def run(args):
    inv=json.loads(Path(args.manifest).read_text())
    names=inv['experiments']
    raw={s:loadmat(args.data/'perclos_labels'/(s+'.mat'))['perclos'].ravel() for s in names}
    shifts={s:int(np.random.default_rng([20261203,args.shift,i]).integers(75,811)) for i,s in enumerate(names)}
    if args.shift:raw={s:np.roll(v,shifts[s]) for s,v in raw.items()}
    for view in ['local','moving']:
        if view=='local':
            x={s:np.load(args.data/'derived_epoch_local_de_5bands'/(s+'.npz'))['features'].reshape(885,85) for s in names}
        else:
            x={s:loadmat(args.data/'EEG_Feature_5Bands'/(s+'.mat'))['de_movingAve'].transpose(1,0,2).reshape(885,85) for s in names}
        for family in ['loeo','grouped']:
            for task in ['primary','regression','old']:
                cls=task!='regression'
                cuts=[.15,.35] if task=='old' else [.35,.70]
                y={s:np.digitize(v,cuts) if cls else v for s,v in raw.items()}
                for fold in inv[family]:
                    tests=fold['test'];sources=sorted(set(names)-set(tests))
                    for name in (['LR','balancedLR','histC'] if cls else ['ridge','histR']):
                        def output_path(s):
                            return args.out/f'{family}_{task}_{view}_{name}_{s}.npz'
                        if all(output_path(s).exists() for s in tests):continue
                        grid=([7,15] if name.startswith('hist') else [.1,1.])
                        scores=[]
                        for param in grid:
                            scores_by_exp=[]
                            for inner in fold['inner']:
                                tr=inner['train']; X=np.concatenate([x[s] for s in tr])
                                sc=StandardScaler().fit(X)
                                m=model(name,param).fit(sc.transform(X),np.concatenate([y[s] for s in tr]))
                                for s in inner['valid']:
                                    pred=m.predict(sc.transform(x[s]))
                                    scores_by_exp.append(f1_score(y[s],pred,labels=[0,1,2],average='macro',zero_division=0) if cls else -np.mean((y[s]-pred)**2)**.5)
                            scores.append(float(np.mean(scores_by_exp)))
                        param=grid[np.argmax(scores)]
                        X=np.concatenate([x[s] for s in sources]); Y=np.concatenate([y[s] for s in sources])
                        sc=StandardScaler().fit(X); Z=sc.transform(X)
                        m=model(name,param).fit(Z,Y); sr=covariance_root(Z,.5)
                        prior=np.bincount(Y,minlength=3)/len(Y) if cls else None
                        for s in tests:
                            z=sc.transform(x[s])
                            a=dict(epoch=np.arange(885),truth=y[s],perclos=raw[s],source_0=predict(m,z))
                            budget={0:dict(n=0,start=0,route='source',counts=[0]*3 if cls else None,mean=None,sd=None)}
                            for k,n,start in BUDGETS:
                                # Map target into frozen source coordinates via regularized whitening/recoloring.
                                target=(z[start:]-z[:n].mean(0))@covariance_root(z[:n],-.5)@sr+Z.mean(0)
                                a[f'coral_{k}']=predict(m,target)
                                joint=np.concatenate([X,x[s][:n]])
                                scale=StandardScaler().fit(joint)
                                refit=model(name,param).fit(scale.transform(joint),np.r_[Y,y[s][:n]])
                                a[f'concat_{k}']=predict(refit,scale.transform(x[s][start:]))
                                counts=np.bincount(y[s][:n],minlength=3) if cls else None
                                if name=='LR':
                                    q=a['source_0'][start:]*(counts+75*prior)/((n+75)*prior)
                                    a[f'prior_{k}']=q/q.sum(1,keepdims=True)
                                budget[k]=dict(n=n,start=start,fixed_start=150,counts=counts.tolist() if cls else None,
                                               mean=float(raw[s][:n].mean()),sd=float(raw[s][:n].std()),route='method_key')
                            path=output_path(s)
                            meta=dict(family=family,task=task,model=name,representation=view,experiment=s,
                                      seed=20261203,test=tests,selected=dict(grid=grid,scores=scores,param=param),
                                      shift=args.shift,budgets=budget,source_prior=prior.tolist() if cls else None,
                                      source_mean=float(np.concatenate([raw[j] for j in sources]).mean()))
                            assert all(np.isfinite(v).all() for v in a.values())
                            if args.shift:
                                # Retain per-experiment null scores; discard bulky null-epoch arrays.
                                summary={}
                                constant = int(prior.argmax()) if cls else meta['source_mean']
                                for start in (0,38,75,113,150):
                                    truth=y[s][start:]
                                    ref=np.full(len(truth),constant)
                                    summary[f'reference_start{start}'] = (
                                        f1_score(truth,ref,labels=[0,1,2],average='macro',zero_division=0)
                                        if cls else -np.mean((truth-ref)**2)**.5
                                    )
                                for key,pred in a.items():
                                    if key in ('epoch','truth','perclos'):continue
                                    k=int(key.rsplit('_',1)[1])
                                    origin=budget[k]['start']
                                    starts={origin,150} if k else {0,38,75,113,150}
                                    for start in starts:
                                        estimates=pred[start-origin:]
                                        truth=y[s][start:]
                                        value=(f1_score(truth,estimates.argmax(1),labels=[0,1,2],average='macro',zero_division=0)
                                               if cls else -np.mean((truth-estimates)**2)**.5)
                                        summary[f'{key}_start{start}']=value
                                a=summary
                            a['metadata']=np.array(json.dumps(meta))
                            tmp=path.with_suffix('.tmp')
                            with tmp.open('wb') as f:np.savez_compressed(f,**a)
                            tmp.replace(path)
                    if args.first:return
                print(view,family,task,flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--data',type=Path,default=Path('SEED-VIG'))
    ap.add_argument('--manifest',default='artifacts/seedvig_week1/data_and_folds.json')
    ap.add_argument('--out',type=Path,required=True);ap.add_argument('--shift',type=int,default=0)
    ap.add_argument('--shift-stop',type=int,help='Inclusive final replicate in the assigned range.')
    ap.add_argument('--first',action='store_true'); args=ap.parse_args()
    root = args.out
    stop = args.shift if args.shift_stop is None else args.shift_stop
    if not 0 <= args.shift <= stop:
        ap.error('Require 0 <= shift <= shift-stop')
    with threadpool_limits(1):
        for replicate in range(args.shift, stop+1):
            args.shift = replicate
            args.out = root/f'shift_{replicate:03d}' if replicate else root
            args.out.mkdir(parents=True,exist_ok=True)
            run(args)
            print(f'Completed shift={replicate}', flush=True)

