"""Score epoch prediction archives and test fixed-prediction temporal alignment."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np


def confusion(y, p):
    return np.bincount(y.astype(int)*3+p.astype(int), minlength=9).reshape(3, 3)


def score(y,p,cls):
    if not cls:return -float(np.mean((p-y)**2)**.5)
    cm=confusion(y, p)
    return float(np.mean(2*cm.diagonal()/np.maximum(1,cm.sum(0)+cm.sum(1))))


def diagnostics(y, pred, classification):
    if not classification:
        r = np.corrcoef(y, pred)[0, 1] if np.ptp(y) and np.ptp(pred) else None
        return dict(mae=float(np.abs(pred-y).mean()), pearson_r=r)
    cm = confusion(y, pred)
    support = cm.sum(1)
    present = support > 0
    recall = cm.diagonal()[present] / support[present]
    return dict(
        support=support.tolist(), confusion=cm.tolist(),
        prediction_proportion=(cm.sum(0)/len(y)).tolist(),
        balanced_accuracy=float(recall.mean()),
        class_recall=[float(cm[i,i]/n) if n else None for i,n in enumerate(support)],
        class_f1=[float(2*cm[i,i]/max(1, n+cm[:,i].sum())) for i,n in enumerate(support)],
    )


def qualified(y):
    return np.bincount(y.astype(int), minlength=3).max() <= .95*len(y)


def summarize(path,b):
    with np.load(path) as f:
        meta=json.loads(str(f['metadata']));cls=meta['task']!='regression'
        y=f['truth'];rows=[]
        draws=[]
        for key in f.files:
            if key in ('metadata','epoch','perclos','truth'):continue
            method,k=key.rsplit('_',1); k=int(k)
            budget=meta['budgets'][str(k)]
            p=f[key];p=p.argmax(1) if cls else p
            windows=[('full',0)] if k==0 else []
            windows.extend([('fixed',150),('immediate',budget['start'])])
            if k==0:windows.extend([(f'immediate{k0}',i) for k0,i in [(5,38),(10,75),(15,113),(20,150)]])
            for suffix,start in windows:
                yt=y[start:];pred=p[start-budget['start']:]
                if k:
                    source=f['source_0'][start:]
                    reference=source.argmax(1) if cls else source
                else:
                    constant=np.argmax(meta['source_prior']) if cls else meta['source_mean']
                    reference=np.full(len(yt),constant)
                observed=score(yt,pred,cls)
                gain=observed-score(yt,reference,cls)
                rng=np.random.default_rng([20261203,start,*meta['experiment'].encode('ascii')])
                offsets=rng.integers(75,len(yt)-75+1,b)
                unique,idx=np.unique(offsets,return_inverse=True)
                rotated=[np.roll(yt,int(s)) for s in unique]
                null=np.array([score(a,pred,cls) for a in rotated])[idx]
                reference_null=np.array([score(a,reference,cls) for a in rotated])[idx]
                draws.append(null-reference_null)
                rows.append(dict(experiment=meta['experiment'],family=meta['family'],task=meta['task'],
                    representation=meta.get('representation','raw'),model=meta['model'],seed=meta['seed'],
                    method=method,k=k,suffix=suffix,start=start,n=len(yt),score=observed,
                    gain=gain, qualified=(qualified(y) and qualified(yt)) if cls else True,
                    null_mean=float(null.mean()),alignment_tail=float((1+(null>=observed).sum())/(1+b)),
                    diagnostics=json.dumps(diagnostics(yt,pred,cls), allow_nan=False)))
    return rows, draws


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('folder',type=Path);ap.add_argument('--out',type=Path,required=True)
    args=ap.parse_args()
    files=sorted(args.folder.glob('*.npz'))
    if not files:ap.error('No epoch prediction archives')
    groups={}
    with args.out.open('w',newline='',encoding='utf-8') as f:
        writer=None
        for path in files:
            rows, draws=summarize(path,1000)
            if writer is None:
                writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader()
            writer.writerows(rows)
            for row, draw in zip(rows, draws):
                dimensions=('family','task','representation','model','seed','method','k','suffix')
                key=tuple(row[k] for k in dimensions)
                groups.setdefault(key,[]).append((row,draw))
    with args.out.with_name(args.out.stem+'_alignment.json').open('w',encoding='utf-8') as out:
        results=[]
        for key, values in groups.items():
            for group in ('all','qualified','near_degenerate'):
                retained=[(row,d) for row,d in values if group=='all' or row['qualified']==(group=='qualified')]
                if not retained:
                    continue
                observed=np.median([row['gain'] for row,_ in retained])
                reference=np.median([d for _,d in retained],axis=0)
                results.append(dict(zip(dimensions,key)) | dict(
                    coverage=group,n=len(retained),median_gain=float(observed),
                    null_quantiles=np.quantile(reference,[.025,.5,.975]).tolist(),
                    alignment_tail=float((1+(reference>=observed).sum())/(1+len(reference)))))
        json.dump(results,out,indent=2)

