"""Paired prediction alignment using all admissible circular shifts, sampled 1,000 times."""
from pathlib import Path
from collections import defaultdict
import zipfile,io,json
import numpy as np
import pandas as pd
from seedvig_offline import qualified,score

root=Path('artifacts/seedvig_full')
def shifted(y,p,cls):
    def corr(a,b):
        return np.fft.irfft(np.fft.rfft(b)*np.fft.rfft(a).conj(),n=len(a))
    if cls:
        out=np.zeros(len(y))
        for c in range(3):
            a,b=y==c,p==c
            out+=2*np.rint(corr(a,b))/max(1,a.sum()+b.sum())/3
        return out
    return -np.sqrt(np.maximum(0,(np.sum(y*y)+np.sum(p*p)-2*corr(y,p))/len(y)))
def run(paths,z=None):
    groups=defaultdict(dict)
    for file in paths:
        with np.load(io.BytesIO(z.read(file)) if z else file) as f:
            m=json.loads(str(f['metadata']));e=m['experiment'];fam=m['family'];task=m['task'];cls=task!='regression'
            y=f['truth'].astype(float); source=f['source_0'];source=source.argmax(1) if cls else source.astype(float)
            for key in set(f.files)-{'metadata','truth','epoch','perclos'}:
                method,ks=key.split('_');k=int(ks); start=m['budgets'][ks]['start']
                p=f[key];p=p.argmax(1) if cls else p.astype(float)
                for suffix,j in ([('full',0)] if not k else [('fixed',150),('immediate',start)]):
                    if cls and not all(qualified(a) for a in [y,y[start:],y[150:] if k else y]):continue
                    yt=y[j:];pr=p[j-start:];ref=source[j:] if k else np.full(len(yt),np.argmax(m['source_prior']) if cls else m['source_mean'])
                    shifts=np.random.default_rng([20261203,j,*e.encode('ascii')]).integers(75,len(yt)-75+1,1000)
                    scores=shifted(yt,pr,cls)-shifted(yt,ref,cls)
                    obs=score(yt,pr,cls)-score(yt,ref,cls)
                    np.testing.assert_allclose(scores[[0,75]],[obs,score(np.roll(yt,75),pr,cls)-score(np.roll(yt,75),ref,cls)],atol=1e-8)
                    group=(fam,task,m['model'],m.get('representation','raw'),method,k,suffix)
                    groups[group].setdefault(e,[]).append(np.r_[obs,scores[shifts]])
    out=[]
    for key,values in groups.items():
        units=defaultdict(list)
        for e,v in values.items():units[e.split('_')[0] if key[0]=='grouped' else e].append(np.mean(v,axis=0))
        obs,*null=np.median([np.mean(a,axis=0) for a in units.values()],axis=0)
        out.append(dict(zip(['family','task','model','view','method','k','suffix'],key),n=len(units),median=obs,tail=(1+(np.asarray(null)>=obs-1e-12).sum())/1001,null_q025=np.quantile(null,.025),null_q975=np.quantile(null,.975)))
    return out
rows=run(sorted((root/'cpu').glob('*.npz')))+run(sorted((root/'full_outputs').glob('*.npz')))
with zipfile.ZipFile('artifacts/seedvig_week1/seedvig_sensitivity_results.zip') as z:rows+=run(sorted(z.namelist()),z)
pd.DataFrame(rows).to_csv(root/'phase5/prediction_shift_1000.csv',index=False)
