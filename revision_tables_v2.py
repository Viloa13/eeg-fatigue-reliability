"""Joint and per-cohort revision tables."""
import numpy as np
import pandas as pd
from pathlib import Path
from openpyxl.styles import Font,PatternFill,Alignment
from openpyxl.utils import get_column_letter
from seedvig_exact_stats import evaluate,tails,holm
root=Path('artifacts/revision_v2')
seed=Path('artifacts/seedvig_full/phase5')
sad=Path('artifacts/sadt/integrity/61/audit')
def read(p,name):return pd.read_csv(p/(name+'.csv'))
def joint(d):
    b=d.groupby(['model','method'])[['p_zero','p_sup','p_eq']].max()
    for k in b:b[k]=holm(b[k])
    return b.add_suffix('_joint').reset_index()
def workbook(path,tabs):
    with pd.ExcelWriter(path,engine='openpyxl') as writer:
        for title,t in tabs.items():
            t=t.dropna(axis=1,how='all').replace({'balancedLR':'Weighted LR','histC':'HistGB','histR':'HistGB','ridge':'Ridge'})
            t.to_excel(writer,sheet_name=title,index=False)
            w=writer.sheets[title];w.freeze_panes='B2';w.auto_filter.ref=w.dimensions
            w.sheet_view.showGridLines=False
            w.sheet_properties.pageSetUpPr.fitToPage=True
            w.page_setup.orientation='landscape';w.page_setup.fitToWidth=1;w.page_setup.fitToHeight=0
            w.print_title_rows='1:1'
            for j,k in enumerate(t,1):
                width=min(80,max(14,len(k)+4,max(t[k].astype(str).str.len())+2 if t[k].dtype=='object' else 15))
                w.column_dimensions[get_column_letter(j)].width=width
            for i,row in enumerate(w,1):
                w.row_dimensions[i].height=34 if title in ['Guide','Path B','Three layers'] else 20
                for c in row:
                    color='174565' if i==1 else ('EDF5F7' if i%2==0 else 'FFFFFF')
                    if c.value in ('Pass','Not Met','Insufficient Evidence'):
                        color={'Pass':'CBEEE3','Not Met':'F9DACC','Insufficient Evidence':'FFEEC4'}[c.value]
                    c.fill=PatternFill('solid',fgColor=color)
                    c.font=Font(name='Calibri',size=11,bold=i==1,color='FFFFFF' if i==1 else '163544')
                    c.alignment=Alignment(vertical='center',wrap_text=True)
                    if isinstance(c.value,float):c.number_format='0.000E+00' if 0<abs(c.value)<1e-5 else '0.000000'
            w.row_dimensions[1].height=26
            w.sheet_properties.tabColor='08776A' if title.startswith('SADT') else '23557B'
d=read(seed,'calibration_by_suffix')
d=pd.concat([g.merge(joint(g),on=['model','method']) for _,g in d.groupby('k')])
np.testing.assert_allclose(d.sup_joint,d.p_sup_joint)
d=d.drop(columns=['sup_joint','eq_joint'])
d.to_csv(root/'seed_joint.csv',index=False)
a=read(seed,'classification_scores').query("view!='moving'").groupby(['model','experiment']).mean(numeric_only=True).reset_index()
rows=[]
for m,g in a.groupby('model'):
    v=evaluate(g.src_gain.values)
    rows.append(dict(model=m,n=len(g),f1=g.f1.median(),source=g.src.median(),diagnostic=g.tgt.median(),BA=g.ba.median(),hl=v['hl'],lo95=v['ci95'][0],hi95=v['ci95'][1],p_zero=tails(g.src_gain,0)[0],p_sup=v['superiority_p']))
f=pd.DataFrame(rows)
for k in ['p_zero','p_sup']:f[k+'_holm']=holm(f[k])
assert (f.p_sup_holm<.025).all() and (f.lo95>.02).all()
f['status']='Pass'
f.to_csv(root/'seed_main.csv',index=False)
t=read(sad,'all_tests')
l2=t.query("layer==2 and (view=='qualified' or task=='logRT')")
l3=read(sad,'L3')
g=d.query("k==10 and suffix=='fixed'")
b=l3.query("task=='classification' and suffix=='fixed'")
summary=[]
for name,x,count,unit in [('SEED-VIG',g,'23/23 full, 22/23 paired','experiment'),('SADT',b,'25/26 shared, 61 sessions retained for modeling','subject')]:
    summary.append([name,unit,'1  Coverage',count])
    if name=='SADT':
        for period in ['full','fixed','immediate']:
            v=l2.query("task=='classification' and ref=='source' and suffix==@period")
            summary.append([name,unit,'2  Classification, '+period,f"{sum(v.status=='Pass')}/{len(v)} Pass vs source majority"])
    else:summary.append([name,unit,'2  Classification, full','5/5 Pass vs source majority'])
    summary.append([name,unit,'2  Regression','HistGB only at adjusted one-sided 0.025' if name=='SADT' else 'HistGB adjusted p = 0.0427 against zero, above 0.025'])
    summary.append([name,unit,'3  Classification, K = 10',f"{sum(x.status=='Pass')} Pass, {sum(x.status=='Not Met')} Not Met, {sum(x.status=='Insufficient Evidence')} Insufficient Evidence, 0 equivalent"])
summary=pd.DataFrame(summary,columns=['Cohort','Unit','Layer','Result'])
guide=pd.DataFrame([
('SEED neural summaries','SEED main averages three seed scores within experiment. SEED sensitivity uses 20261203 only.'),
('Scope','Session scores are averaged equally within SADT subjects. SEED-VIG neural scores average three seeds per primary experiment.'),
('Endpoints','Classification uses three-class macro-F1. BA averages recall over supported classes. RMSE gain equals reference minus model.'),
('Evidence','HL denotes the paired pseudomedian. Signed-rank inversion intervals are unadjusted. Decisions use unrounded values.'),
('p_zero / p_sup','One-sided tests against 0 and +0.02. Joint tests take the larger suffix p before Holm across model–method pairs.'),
('p_eq','Two one-sided tests at ±0.02. Joint equivalence requires adjusted p < 0.05 and both 90% intervals inside the bounds.'),
('Classification','Pass requires lower 95% limits above 0.02 and adjusted p < 0.025. Not Met has an upper limit ≤0.02 on at least one suffix here.'),
('Regression','No F1 margin. Report one-sided Holm p against zero. SEED-VIG HistGB lies between 0.025 and 0.05.'),
('SADT trials','25,014 retained. 107 lacked a prior completed response in 90 s. Of 24,907 classified trials, 283 belong to s06.'),
('SADT reference','The session prefix sets the RT reference even for K=0 scoring. Full includes this period. Classification n=25, logRT n=26.'),
('SADT class codes','0 ordinary, 1 poor, 2 optimal. SEED-VIG classes follow increasing PERCLOS. Confusion totals pool trials.'),
('Mechanism and paired','Exploratory, nominal two-sided p. Pearson r measures linear association. MSE is decomposed within session before aggregation.'),
('Null alignment','1,000 within-session circular shifts with a common label rotation for each pair. Tails use the plus-one correction.'),
('Versions','local = epoch-local DE, moving = de_movingAve, raw = waveform. SEED start 75 is immediate and 150 is fixed at K=10.'),
('Ridge','Primary scores retain all trials. Nonflat analyses exclude constant channels at scoring only. Lambda 0.01 is primary.'),
],columns=['Item','Definition'])
s=read(sad,'sessions')
sensitivity=[]
for (method,period),v in s.query("model=='ridge'").groupby(['method','suffix']):
    for view,sub in [('retained',v),('omit two sessions',v[~v.session.isin(['s01_061102n','s05_061101n'])])]:
        q=sub.groupby('subject').mean(numeric_only=True)
        sensitivity.append(dict(method=method,suffix=period,view=view,n_sessions=len(sub),n_subjects=len(q),mean_subject_rmse=q.score.mean(),median_subject_rmse=q.score.median(),mean_session_rmse=sub.score.mean(),max_session_rmse=sub.score.max(),hl=evaluate(q.gain.values)['hl']))
extra={'SADT paired':read(sad,'paired'),'SADT mechanism':read(sad,'mechanism'),'SADT fallback':read(sad,'fallback'),'SADT trial audit':read(sad,'trial_audit'),'SADT shift':read(sad,'sadt_shift'),'SADT Ridge':pd.DataFrame(sensitivity),'SADT extreme sessions':s.query("model=='ridge' and session in ['s01_061102n','s05_061101n']")}
for key in ('ridge_replay','channels','bands','raw_check','flat_sessions','nonflat_tests','nonflat_sessions','ridge_lambda'):
    if (sad/(key+'.csv')).exists():extra[key]=read(sad,key)
sadt={'Guide':guide,'L2':read(sad,'L2'),'L3':l3,'all_tests':t,'confusion':read(sad,'confusion'),'subjects':read(sad,'subjects'),'sessions':s,**extra}
workbook(root/'SADT.xlsx',sadt)
tabs={'Guide':guide,'Three layers':summary,'SEED main':f,'SEED diagnostic':read(seed,'target_majority'),'SEED regression':read(seed,'regression_clipping'),'SEED correlations':read(seed,'regression_summary'),'SEED K10':d.query('k==10'),'SEED budgets':d,'SEED matched':read(seed,'adapted_vs_source'),'SEED moving':read(seed,'moving_calibration'),'SEED old':read(seed,'old_threshold'),'SEED grouped difference':read(seed,'paired_threshold'),'SEED sensitivity':read(seed.parent,'sensitivity_summary'),'SEED confusion':read(seed,'confusion_by_seed'),'SEED shift':read(seed,'prediction_shift_1000'),'SEED refit':read(seed,'refit_status'),'SADT main':l2,'SADT K10':l3,'SADT confusion':read(sad,'confusion'),**extra}
other=sad.parents[1]/'54'/'audit'
tabs['RT54 tests']=read(other,'all_tests')
tabs['RT54 robustness']=read(other,'nonflat_tests')
tabs['RT54 paired']=read(other,'paired')
tabs['RT54 shift']=read(other,'sadt_shift')
tabs['RT54 mechanism']=read(other,'mechanism')
tabs['Same 54 sessions']=read(root,'shared_sessions')
tabs['Cohorts']=read(sad.parents[1],'cohorts').query("rule!='omit_both'")
tabs['Guide']=pd.concat([guide,pd.DataFrame([['RT54','54-session sensitivity excluding seven low-reference sessions before training and evaluation.'],['Same 54 sessions','Same held-out sessions. Positive HL favors the 54-session fit. Holm spans all 54 contrasts.']],columns=guide.columns)])
workbook(root/'Tables.xlsx',tabs)
print(summary.to_string(index=False))
print(g.query("model=='EEGNet' and method=='adabn'")[['p_zero_joint','p_sup_joint']])
print(pd.DataFrame(sensitivity).query("suffix=='fixed'").to_string(index=False))
