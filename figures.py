"""Manuscript figures from public-cohort predictions and unit scores."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from seedvig_offline import score,qualified

out=Path('artifacts/revision_v2/figures')
out.mkdir(exist_ok=True,parents=True)
seed=Path('artifacts/seedvig_full/phase5')
sad=Path('artifacts/sadt/integrity/61/audit')
blue,teal,gold,ink='#285686','#008174','#bb521f','#142d43'
plt.rcParams.update({'font.size':10,'axes.titlesize':11,'font.family':'DejaVu Sans','text.color':ink,'axes.labelcolor':ink,'axes.edgecolor':'#a3afba','axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'axes.titleweight':'bold','xtick.color':ink,'ytick.color':ink})
rng=np.random.default_rng(234)
def export(fig,name):
    fig.tight_layout(pad=1.2,w_pad=2.0,h_pad=1.7)
    fig.savefig(out/(name+'.pdf'),bbox_inches='tight')
    fig.savefig(out/(name+'.png'),dpi=600,bbox_inches='tight')
    plt.close(fig)
def axis(ax,title,y):
    ax.set_title(title,loc='left',pad=12)
    ax.set_ylabel(y)
    ax.set_axisbelow(True);ax.grid(axis='y',color='#e2eaed',lw=.75)
def boxes(ax,vals,labels,colors):
    for i,(v,color) in enumerate(zip(vals,colors)):
        b=ax.boxplot(v,positions=[i],widths=.58,showfliers=False,patch_artist=True,
            boxprops=dict(facecolor=color+'19',edgecolor=color),medianprops=dict(color=ink,lw=1.7),
            whiskerprops=dict(color=color),capprops=dict(color=color))
        ax.scatter(i+rng.uniform(-.2,.2,len(v)),v,s=11,c=color,alpha=.67,linewidths=0,zorder=3)
    ax.set_xticks(range(len(labels)),labels)
    ax.set_xlim(-.55,len(vals)-.45)

fig,ax=plt.subplots(figsize=(10,4.6))
ax.set(xlim=(0,100),ylim=(0,55));ax.axis('off')
for i,(label,desc,color) in enumerate([('1   Label coverage','Report class support and entropy\nFlag majority share > 95%',blue),('2   Source transfer','Compare held-out scores with\nsource and diagnostic references',teal),('3   Prefix adaptation','Compare with the frozen model\non both matched suffixes',gold)]):
    x=i*34
    ax.add_patch(Rectangle((x,26),32,14,fc=color+'10',ec=color,lw=1))
    ax.text(x+1.3,36,label,color=color,weight='bold',fontsize=11)
    ax.text(x+1.3,31,desc,va='center',fontsize=9)
ax.text(0,51,'Offline audit of cross-unit EEG prediction',fontsize=15,weight='bold')
ax.text(0,45,'SEED-VIG   •   23 experiments, 8 s epochs                         SADT   •   26 subjects, 61 sessions, 3 s pre-event windows')
ax.text(0,21,'Ten-minute adaptation   /   matched fixed and immediate intervals',weight='bold',fontsize=11)
for i,(title,desc) in enumerate([('Pass','SEED-VIG    0 / 13\nSADT           0 / 9'),('Not Met','SEED-VIG    4 / 13\nSADT           1 / 9'),('Insufficient Evidence','SEED-VIG    9 / 13\nSADT           8 / 9')]):
    ax.text(1+34*i,15,title,weight='bold',color=[teal,gold,blue][i])
    ax.text(1+34*i,9,desc,va='center',fontsize=9.5)
ax.text(0,1,'Margin = +0.02 macro-F1. All classifiers cleared the full-session source margin. No ten-minute update established equivalence.',fontsize=9)
export(fig,'Graphical_Abstract')

fig,ax=plt.subplots(figsize=(10,4.2))
ax.set(xlim=(-10,37),ylim=(-1,10));ax.axis('off')
ax.text(-9.8,9.2,'SEED-VIG',weight='bold',color=blue,fontsize=12)
ax.text(0,9.2,'8 s EEG epochs   /   75 complete epochs in the prefix   /   PERCLOS')
ax.text(-9.8,8,'SADT',weight='bold',color=teal,fontsize=12)
ax.text(0,8,'EEG [−3, 0) s before deviation   /   prefix responses observed by 10 min')
for i,t in enumerate([0,10,20,35]):
    ax.text(t,6.6,['Start','10 min','20 min','End'][i],ha='center',weight='bold')
    ax.plot([t,t],[1.5,6.25],ls=':',color='#879ca6',zorder=0)
for y,label,parts in [(5,'Immediate',[(0,10,blue,'Prefix'),(10,35,teal,'Evaluate adapted and frozen models')]),(2.5,'Fixed',[(0,10,blue,'Prefix'),(10,20,'#586876','Frozen gap'),(20,35,teal,'Paired evaluation')])]:
    ax.text(-9.8,y,label,weight='bold',va='center')
    for l,r,c,t in parts:
        ax.add_patch(Rectangle((l,y-.7),r-l,1.4,fc=c,ec='white'))
        ax.text((l+r)/2,y,t,ha='center',va='center',color='white',fontsize=9)
ax.text(-9.8,.2,'K = 10 min. No updates after the prefix. EEG windows must start at or after the suffix boundary. Timeline is schematic.',fontsize=9)
export(fig,'Fig1')

a=pd.read_csv(seed/'classification_scores.csv').query("view!='moving'").groupby(['experiment','model']).mean(numeric_only=True).reset_index()
u=pd.read_csv(sad/'subjects.csv')
b=u.query("qualified and task=='classification' and suffix=='full'")
fig,axs=plt.subplots(1,2,figsize=(11,4),sharey=True)
for i,(d,ax) in enumerate(zip([a,b],axs)):
    lr=d[d.model=='LR']
    vals=[lr.src,lr.tgt] if not i else [lr.reference,lr.diagnostic]
    order=['LR','balancedLR','histC','EEGNet','ShallowConvNet'] if not i else ['LR','histC','EEGNet','ShallowConvNet']
    vals.extend(d[d.model==m]['score' if i else 'f1'] for m in order)
    axis(ax,['(a)  SEED-VIG (n = 23 experiments)','(b)  SADT (n = 25 qualified subjects)'][i],'Macro-F1' if not i else '')
    ax.axvline(1.5,ls='--',lw=.8,c='#a5b5bf');ax.axvline(len(vals)-2.5,ls='--',lw=.8,c='#a5b5bf')
    boxes(ax,vals,['Source\nmajority','Target\nmajority']+[{'balancedLR':'Weighted\nLR','histC':'HistGB','ShallowConvNet':'Shallow\nConvNet'}.get(m,m) for m in order],[gold,gold]+[blue]*(len(order)-2)+[teal,teal])
    ax.tick_params(axis='x',labelsize=8)
export(fig,'Fig3')

def entropy(y):
    p=np.bincount(y.astype(int),minlength=3)/len(y);p=p[p>0]
    return -p@np.log2(p)
units=[]
for path in sorted((seed.parent/'full_outputs').glob('loeo_primary_EEGNet_*.npz')):
    with np.load(path) as f:
        y=f['truth'];meta=json.loads(str(f['metadata']))
        for k in (0,5,10,15,20):
            n=meta['budgets'][str(k)]['n'];start=meta['budgets'][str(k)]['start']
            if not all(qualified(y[j:]) for j in (0,150,start)):continue
            q=f['source_0'][150:].argmax(1)
            p=f[f'adabn_{k}'][150-start:].argmax(1) if k else q
            units.append(dict(unit=meta['experiment'],k=k,entropy=entropy(y[:n]) if k else 0,score=score(y[150:],p,True),gain=score(y[150:],p,True)-score(y[150:],q,True)))
v=pd.DataFrame(units).groupby(['unit','k'],as_index=False).mean(numeric_only=True)
v=v[v.unit.isin(v.groupby('unit').size().loc[lambda x:x==5].index)]
v.to_csv(out.parent/'budget.csv',index=False)
fig,axs=plt.subplots(1,2,figsize=(10,4),sharey=True)
t=pd.read_csv(out.parent/'seed_joint.csv')
for ax,suf,ttl in zip(axs,['fixed','immediate'],['(a)  Fixed suffix','(b)  Immediate suffix']):
    axis(ax,ttl,'Paired change in macro-F1' if suf=='fixed' else '')
    ax.axhline(0,c=ink,lw=.75);ax.axhline(.02,c=gold,ls='--',lw=1)
    for j,(m,c) in enumerate(zip(['adabn','prior','head'],[teal,blue,gold])):
        d=t.query("model=='EEGNet' and method==@m and suffix==@suf").sort_values('k')
        assert len(d)==4
        ax.errorbar(d.k+(j-1)*.48,d.hl,yerr=[d.hl-d.lo95,d.hi95-d.hl],capsize=3,color=c,marker=['o','s','^'][j],ms=4,lw=1.2,label=['AdaBN','Prior','Head-FT'][j])
    ax.text(1.6,.027,'δ = +0.02',ha='left',va='bottom',zorder=9,fontsize=8,color=gold,bbox=dict(fc='white',ec='none',pad=1))
    ax.set_xticks([5,10,15,20]);ax.set_xlim(1.1,22);ax.set_xlabel('Prefix duration (min)')
axs[0].legend(fontsize=8,frameon=False,loc='lower left',ncol=3)
axs[0].set_ylim(t.query("model=='EEGNet'").lo95.min()-.05,t.query("model=='EEGNet'").hi95.max()+.01)
export(fig,'Fig4')
fig,axs=plt.subplots(1,2,figsize=(9,3.9))
for i,ax in enumerate(axs):
    x=[];y=[];flag=[]
    if i:
        z=v[v.k==10];x=z.entropy;y=z.gain;flag=[False]*len(z)
    else:
        for f in (seed.parent/'cpu').glob('loeo_primary_local_LR_*.npz'):
            with np.load(f) as d:
                t=d['truth'];x.append(entropy(t));flag.append(not qualified(t))
                m=np.full_like(t,np.bincount(t.astype(int)).argmax())
                y.append(score(t,d['source_0'].argmax(1),True)-score(t,m,True))
    axis(ax,['(a)  LR vs diagnostic majority (n = 23)','(b)  EEGNet–AdaBN vs frozen (n = 22)'][i],'Change in macro-F1')
    ax.scatter(x,y,c=teal if i else blue,s=30,alpha=.8,edgecolor='white',linewidth=.4)
    ax.axhline(0,color=ink,ls=':',lw=1)
    ax.set_xlabel(['Full-session label entropy (bits)','10 min prefix entropy (bits)'][i])
export(fig,'Fig2')

fig,axs=plt.subplots(1,3,figsize=(10,3.6))
cm=pd.read_csv(sad/'confusion.csv')
m=pd.read_csv(seed/'confusion_by_seed.csv').query("model=='EEGNet'").groupby(['truth','pred'])['count'].mean().values.reshape(3,3)
for i,ax in enumerate(axs):
    if i:
        method=['','source','adabn'][i]
        m=cm.query("model=='EEGNet' and suffix=='fixed' and method==@method")[[f'c{j}{k}' for j,k in np.ndindex(3,3)]].values.reshape(3,3)
    z=m/m.sum(1,keepdims=True)
    ax.imshow(z,cmap='Blues',vmin=0,vmax=1)
    for j,k in np.ndindex(3,3):ax.text(k,j,f'{z[j,k]:.1%}',color='white' if z[j,k]>.57 else ink,ha='center',va='center')
    labels=['Low','Mid','High'] if i==0 else ['Ordinary','Poor','Optimal']
    ax.set_xticks(range(3),labels);ax.set_yticks(range(3),labels)
    ax.set_title(['(a)  SEED-VIG · full','(b)  SADT · frozen','(c)  SADT · AdaBN'][i],pad=12)
    ax.set_xlabel('Predicted');ax.set_ylabel('Observed' if not i else '')
export(fig,'Fig5')
fig,axs=plt.subplots(3,2,figsize=(10,10))
w=pd.read_csv(seed/'regression_scores.csv').query("view!='moving'").groupby(['experiment','model'],as_index=False).mean(numeric_only=True)
for i,d in enumerate([w,u.query("task=='logRT' and suffix=='full'")]):
    for j,metric in enumerate(['rmse','r']):
        ax=axs[i,j]
        name=['SEED-VIG','SADT'][i]
        col='score' if i and not j else metric
        axis(ax,f"({chr(97+2*i+j)})  {name}",'Pearson r' if j else ['RMSE (PERCLOS)','RMSE (log seconds, log scale)'][i])
        if j:ax.axhline(0,ls='--',lw=1,c='#617486')
        if i and not j:
            ax.set_yscale('log')
            ax.set_yticks([.5,1,2,5,10],['0.5','1','2','5','10'])
            ax.set_ylim(.26,11)
        if not j:ax.axhline(d['reference' if i else 'base'].median(),color=gold,ls='--')
        boxes(ax,[d[d.model==model][col].dropna() for model in ['ridge','histR','EEGNet','ShallowConvNet']],['Ridge','HistGB','EEGNet','Shallow\nConvNet'],[blue,blue,teal,teal])
        if i and not j:
            points=sorted(ax.collections[0].get_offsets(),key=lambda p:-p[1])
            for n,(x,y) in enumerate(points[:2]):
                ax.annotate(f'{y:.2f}',(x,y),xytext=(.53,8.4 if n==0 else 4.7),arrowprops=dict(arrowstyle='-',lw=.65,color=blue),fontsize=8,color=blue,va='center')
sens=pd.read_csv(seed.parent/'sensitivity_summary.csv')
for ax,fam,ttl in zip(axs[2],['loeo','grouped'],['(e)  21 common experiments','(f)  19 common groups']):
    d=sens.query("family==@fam and task=='primary_minus_old' and method=='source' and start==0").set_index('model').loc[['LR','balancedLR','histC','EEGNet','ShallowConvNet']]
    axis(ax,ttl,'')
    ax.errorbar(d.hl,range(5),xerr=[d.hl-d.lower,d.upper-d.hl],fmt='o',color=teal,capsize=3)
    ax.axvline(0,ls=':',c=ink);ax.set_yticks(range(5),['LR','Weighted LR','HistGB','EEGNet','ShallowConvNet']);ax.invert_yaxis()
    ax.set_xlim(-.01,.26)
    ax.set_xlabel('Gain difference (primary minus alternative)')
export(fig,'Fig6')
print(v.groupby('k').size())
