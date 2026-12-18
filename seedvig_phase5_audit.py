"""SEED-VIG primary audit: one performance difference per held-out experiment."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from seedvig_offline import confusion,score,qualified
from seedvig_exact_stats import evaluate,interval,tails,holm

root=Path('artifacts/seedvig_full')
out=root/'phase5'
out.mkdir(exist_ok=True)
def save(df,name):
    df.to_csv(out/(name+'.csv'),index=False)

def hl(d):
    x=np.asarray(d);return np.median(((x[:,None]+x)/2)[np.triu_indices(len(x))])

absolute=[]; reg=[]; curves=[]; matrix=[]; calibration=[]
for path in sorted(list((root/'full_outputs').glob('*.npz'))+list((root/'cpu').glob('loeo_*_local_*.npz'))+list((root/'cpu').glob('loeo_*_moving_*.npz'))):
    with np.load(path) as f:
        m=json.loads(str(f['metadata'])); task=m['task']; model=m['model']; e=m['experiment']
        if task=='old':continue
        view=m.get('representation','raw')
        row=dict(model=model,experiment=e,view=view,seed=m['seed'])
        y=f['truth'].astype(float); p=f['source_0']
        if task=='regression':
            err=p-y; rmse=np.mean(err**2)**.5; base=np.mean((m['source_mean']-y)**2)**.5
            offset=err.mean()
            reg.append(dict(**row,rmse=rmse,base=base,gain=base-rmse,mae=np.abs(err).mean(),
                        r=np.corrcoef(y,p)[0,1] if np.ptp(p) and np.ptp(y) else np.nan,offset=offset,
                        bias_mse_fraction=offset**2/rmse**2,centered_rmse=err.std(),
                        centered_gain=y.std()-err.std(),below=(p<0).sum(),above=(p>1).sum(),total=len(p)))
            continue
        pred=p.argmax(1);s=np.argmax(m['source_prior']);t=np.bincount(y.astype(int)).argmax()
        model_score=score(y,pred,True); src=score(y,np.full(len(y),s),True); tgt=score(y,np.full(len(y),t),True)
        cm=confusion(y,pred);support=cm.sum(1);ba=(cm.diagonal()[support>0]/support[support>0]).mean()
        absolute.append(dict(**row,f1=model_score,src=src,tgt=tgt,src_gain=model_score-src,tgt_gain=model_score-tgt,ba=ba,mismatch=s!=t))
        for i,j in np.ndindex(3,3):matrix.append(dict(**row,truth=i,pred=j,count=cm[i,j]))
        if view=='moving':continue
        if view=='raw' and row['seed']==20261203:
            hp=m['selected']
            for v in hp['inner']:
                loss=np.array(v['validation_loss']);best=loss.argmin()+1
                curves.append(dict(**row,lr=v['lr'],selected=v['lr']==hp['lr'],valid='|'.join(v['validation']),epochs=len(loss),best=best,at_cap=len(loss)==20,minimum_at_cap=best==20,tail_pct=100*(loss[-3:].mean()/loss[-6:-3].mean()-1)))
        for key in f.files:
            if '_' not in key or key=='source_0':continue
            method,k=key.split('_'); k=int(k); start=m['budgets'][str(k)]['start']
            if not all(qualified(a) for a in [y,y[150:],y[start:]]):continue
            v=f[key].argmax(1)
            for suffix,j in [('fixed',150),('immediate',start)]:
                calibration.append(dict(**row,method=method,k=k,suffix=suffix,gain=score(y[j:],v[j-start:],True)-score(y[j:],pred[j:],True)))
a=pd.DataFrame(absolute);r=pd.DataFrame(reg);c=pd.DataFrame(curves)
save(a,'classification_scores');save(r,'regression_scores');save(c,'validation_curves')
save(pd.DataFrame(matrix).groupby(['model','view','seed','truth','pred'],as_index=False)['count'].sum(),'confusion_by_seed')
a=a.groupby(['model','view','experiment'],as_index=False).mean(numeric_only=True)
r=r.groupby(['model','view','experiment'],as_index=False).mean(numeric_only=True)
summ=[]
for (m,v),g in a.groupby(['model','view']):
    summ.append(dict(model=m,view=v,**g[['f1','src','tgt','ba']].median(),src_hl=hl(g.src_gain),target_hl=hl(g.tgt_gain),mismatch=g.mismatch.sum(),zero_source=(g.src==0).sum()))
save(pd.DataFrame(summ),'classification_summary')
regsum=[]
for (m,v),g in r.groupby(['model','view']):
    regsum.append(dict(model=m,view=v,**g[['rmse','base','gain','mae','r','offset','bias_mse_fraction','centered_gain']].median(),r_q1=g.r.quantile(.25),r_q3=g.r.quantile(.75),positive_r=(g.r>0).sum(),undefined_r=g.r.isna().sum(),positive_r_negative_gain=((g.r>0)&(g.gain<0)).sum(),below_pct=100*g.below.sum()/g.total.sum(),above_pct=100*g.above.sum()/g.total.sum(),gain_ci=interval(g.gain,.025),r_ci=interval(g.r.dropna(),.025)))
save(pd.DataFrame(regsum),'regression_summary')
pivot=a.pivot(index='experiment',columns=['model','view'],values='f1')
pairs=[]
for m in ['LR','balancedLR','histC']:
    for n,v in [('EEGNet','raw'),('ShallowConvNet','raw'),(m,'moving')]:
        d=pivot[m,'local']-pivot[n,v]
        pairs.append(dict(local=m,against=n,view=v,hl=hl(d),ci=interval(d,.025),p=tails(d,0)[0]))
pairs=pd.DataFrame(pairs)
for _,g in pairs.groupby('view'):pairs.loc[g.index,'holm']=holm(g.p)
save(pairs,'matched_models')
z=pd.DataFrame(calibration).groupby(['model','method','k','suffix','experiment'],as_index=False).gain.mean()
results=[]
for key,g in z.groupby(['model','method','k','suffix']):
    v=evaluate(g.gain.values)
    results.append(dict(zip(['model','method','k','suffix'],key),n=len(g),hl=v['hl'],lo95=v['ci95'][0],hi95=v['ci95'][1],lo90=v['ci90'][0],hi90=v['ci90'][1],p_sup=v['superiority_p'],p_eq=v['equivalence_p'],p_zero=tails(g.gain,0)[0],constant=v['degenerate']))
res=pd.DataFrame(results)
for k,b in res.groupby('k'):
    res.loc[b.index,'eq_suffix_holm']=holm(b.p_eq)
    res.loc[b.index,'zero_suffix_holm']=holm(b.p_zero)
    both=b.groupby(['model','method'])[['p_sup','p_eq']].max()
    both['sup_joint']=holm(both.p_sup);both['eq_joint']=holm(both.p_eq)
    for key,g in b.groupby(['model','method']):
        ix=g.index; sup,eq=both.loc[key,['sup_joint','eq_joint']]
        single=((res.loc[ix,'eq_suffix_holm']<.05)&~g.constant).any()
        eqpass=eq<.05 and not g.constant.any()
        status='Pass' if sup<.025 and g.lo95.min()>.02 else 'Not Met' if (g.hi95<=.02).any() or single or eqpass else 'Insufficient Evidence'
        res.loc[ix,['sup_joint','eq_joint','both_equivalent','status']]=[sup,eq,eqpass,status]
save(res,'calibration_by_suffix')
print(pd.DataFrame(summ).round(3).to_string(index=False)); print(pd.DataFrame(regsum).round(3).to_string(index=False))
print(c.groupby(['model','selected'])[['at_cap','minimum_at_cap']].agg(['sum','size']))
print(res[res.k.eq(10)&res.suffix.eq('fixed')][['model','method','sup_joint','eq_joint','status']].to_string(index=False))
