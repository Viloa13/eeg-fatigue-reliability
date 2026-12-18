"""Subject-level SADT audit. Run from repository root."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from seedvig_exact_stats import tails,evaluate,holm

import sys
n_cohort=int(sys.argv[1])
assert n_cohort in (61,54)
root=Path('artifacts/sadt/integrity')/str(n_cohort)
out=root/'audit'
out.mkdir(exist_ok=True)
coverage=pd.read_csv(root/'subjects.csv').set_index('unit')
qualified=set(coverage.index[~(coverage.fixed_causal_degenerate|coverage.immediate_causal_degenerate)])
assert len(qualified)==25
rows=[]
micro=[]
def metrics(y,p):
    c=np.bincount(y*3+p,minlength=9).reshape(3,3)
    n=c.sum(1)
    m=c.sum(0)
    d=c.diagonal()
    f=2*d/np.maximum(n+m,1)
    recall=d/np.where(n,n,np.nan)
    return f.mean(),np.nanmean(recall),c

for path in sorted((root/'sadt_outputs').glob('*.npz')):
    with np.load(path) as z:
        a={k:z[k] for k in z.files}
    h=json.loads(str(a['metadata']))
    s=h['subject']
    cls=h['task']=='classification'
    model=h['model']
    y=a['label'] if cls else np.log(a['rt'])
    valid=y>=0 if cls else np.isfinite(y)
    for part in h['inner']:
        assert s not in part['train']+part['valid'] and not set(part['train'])&set(part['valid'])
    for key in ('fixed','immediate'):
        assert sum(a[key]&valid)==coverage.loc[s,key+('_causal' if cls else '_rt')]
    for session,meta in h['sessions'].items():
        group=a['session']==session
        assert sum(group&valid&a['prefix'])==meta['n']
        for suffix in ['full','fixed','immediate']:
            mask=valid&group
            if suffix!='full':mask&=a[suffix]
            t=y[mask]
            base=a['source'][mask]
            for method in ['source','coral','adabn','head','prior']:
                if method not in a or (suffix=='full' and method!='source'):continue
                p=base if method=='source' else a[method][mask[a['immediate']]]
                row=dict(subject=s,session=session,task=h['task'],model=model,method=method,suffix=suffix,n=len(t),qualified=s in qualified,route=meta['route'] if method=='head' else method)
                if cls:
                    score,ba,c=metrics(t,p.argmax(1))
                    ref=metrics(t,np.full_like(t,np.argmax(h['source_prior'])))[0] if method=='source' else metrics(t,base.argmax(1))[0]
                    diagnostic=metrics(t,np.full_like(t,np.bincount(t).argmax()))[0]
                    row.update(score=score,ba=ba,reference=ref,gain=score-ref,diagnostic=diagnostic,diag_gain=score-diagnostic)
                    micro.append(dict(**row,**{f'c{i}{j}':c[i,j] for i,j in np.ndindex(3,3)}))
                else:
                    ref=h['source_mean'] if method=='source' else base
                    rmse=lambda x:np.sqrt(np.mean((t-x)**2))
                    r=np.corrcoef(t,p)[0,1] if np.std(t)>0 and np.ptp(p)>0 else np.nan
                    row.update(score=rmse(p),reference=rmse(ref),gain=rmse(ref)-rmse(p),mae=np.abs(t-p).mean(),r=r,offset=np.mean(p-t))
                rows.append(row)
df=pd.DataFrame(rows)
keys=['task','model','method','suffix']
u=df.groupby(keys+['subject','qualified'],as_index=False).mean(numeric_only=True)
assert u.groupby(keys).size().eq(len(coverage)).all()
def stats(d,cls):
    v=evaluate(d)
    z=dict(hl=v['hl'],lo95=v['ci95'][0],hi95=v['ci95'][1],p_zero=tails(d,0)[0],median_gain=v['median'])
    if cls:z.update(lo90=v['ci90'][0],hi90=v['ci90'][1],p_sup=v['superiority_p'],p_eq=v['equivalence_p'],constant=v['degenerate'])
    return z
res=[]
for k,g in u.groupby(keys):
    cls=k[0]=='classification'
    for view in (['qualified','all'] if cls else ['all']):
        b=g[g.qualified] if view=='qualified' else g
        for ref in (['source','diagnostic'] if cls and k[2]=='source' else ['source'] if k[2]=='source' else ['matched_K0']):
            diag=ref=='diagnostic'
            d=b.diag_gain if diag else b.gain
            res.append(dict(zip(keys,k),view=view,ref=ref,n=len(b),absolute=b.score.median(),baseline=(b.diagnostic if diag else b.reference).median(),ba=b.ba.median(),mae=b.mae.median() if not cls else None,r=b.r.median() if not cls else None,**stats(d,cls)))
a=pd.DataFrame(res)
a['layer']=np.where(a.method=='source',2,3)
for (task,view,ref,layer),g in a.groupby(['task','view','ref','layer']):
    cls=task=='classification'
    cols=['p_zero']+(['p_sup','p_eq'] if cls else [])
    for suffix,b in g.groupby('suffix'):
        for col in cols:a.loc[b.index,col+'_holm']=holm(b[col])
        if layer==2 and cls:
            a.loc[b.index,'status']=np.select([(a.loc[b.index,'p_sup_holm']<.025)&(b.lo95>.02),b.hi95<=.02],['Pass','Not Met'],'Insufficient Evidence')
    if layer==2:continue
    joint=g.groupby(['model','method'])[cols].max()
    for col in cols:joint[col]=holm(joint[col])
    for k,b in g.groupby(['model','method']):
        assert len(b)==2
        for col in cols:a.loc[b.index,col+'_joint']=joint.loc[k,col]
        if cls:
            eq=joint.loc[k,'p_eq']<.05 and not b.constant.any()
            passed=joint.loc[k,'p_sup']<.025 and b.lo95.min()>.02
            unmet=(b.hi95<=.02).any() or eq or ((a.loc[b.index,'p_eq_holm']<.05)&~b.constant).any()
            a.loc[b.index,'equivalent']=eq
            a.loc[b.index,'status']='Pass' if passed else 'Not Met' if unmet else 'Insufficient Evidence'
cm=pd.DataFrame(micro)
cm=cm[cm.qualified].groupby(keys)[[f'c{i}{j}' for i,j in np.ndindex(3,3)]].sum().reset_index()
for i in range(3):
    n=sum(cm[f'c{i}{j}'] for j in range(3))
    m=sum(cm[f'c{j}{i}'] for j in range(3))
    cm[f'support{i}']=n
    cm[f'recall{i}']=cm[f'c{i}{i}']/n
    cm[f'f1_{i}']=2*cm[f'c{i}{i}']/(n+m)
    cm[f'pred_share{i}']=m/cm[[f'c{x}{j}' for x,j in np.ndindex(3,3)]].sum(axis=1)
main=a[(a.view=='qualified')|(a.task=='logRT')]
tabs={'L2':main[main.suffix=='full'],'L3':main[main.layer==3],'all_tests':a,'confusion':cm,'subjects':u,'sessions':df}
with pd.ExcelWriter(out/'SADT.xlsx',engine='openpyxl') as w:
    for title,b in tabs.items():
        b=b.dropna(axis=1,how='all')
        b.to_csv(out/(title+'.csv'),index=False)
        b.to_excel(w,index=False,sheet_name=title)
        ws=w.sheets[title]
        ws.freeze_panes='C2'
        ws.auto_filter.ref=ws.dimensions
        for c in ws[1]:
            from openpyxl.styles import Font
            c.font=Font(color='FFFFFF',bold=True)
            from openpyxl.styles import PatternFill
            c.fill=PatternFill('solid',fgColor='174565')
            ws.column_dimensions[c.column_letter].width=max(15,len(c.value)+3,24 if c.value=='status' else 0)
print(tabs['L2'][['model','ref','absolute','baseline','ba','mae','r','hl','lo95','hi95','p_zero_holm','p_sup_holm']].round(5).to_string(index=False))
print(tabs['L3'][['task','model','method','suffix','hl','lo95','hi95','p_zero_joint','p_sup_joint','p_eq_joint','status']].round(5).to_string(index=False))
