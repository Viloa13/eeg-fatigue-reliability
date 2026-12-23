from pathlib import Path
import json, ast
from copy import copy
import pandas as pd
import numpy as np
import openpyxl as xl
from openpyxl.utils import get_column_letter
from sadt_coverage import classify

root=Path('artifacts/sadt')
v=root/'integrity'
s='s06_051119m'
rec=json.loads((root/'blind'/(s+'.json')).read_text())
ev=pd.DataFrame([r for r in rec['rows'] if 'rt' in r])
rt=ev.rt.to_numpy();on=ev.onset.to_numpy();resp=ev.response.to_numpy()
hist=[]
for t in on:
    values=rt[(on>=t-45000)&(on<t)&(resp<t)]
    hist.append(values.mean() if len(values) else np.nan)
hist=np.array(hist);pre=resp<=300000;ok=ev.reason.to_numpy()=='ok'
rows=[]
for label,sel in [('all_behavior',pre),('EEG_retained',pre&ok)]:
    ref=np.percentile(rt[sel],5)
    y=np.where(np.isfinite(hist),classify(rt,hist,ref),-1)[ok]
    if label=='all_behavior':
        orig=y
    c=np.bincount(y[ev.fixed.to_numpy()[ok].astype(bool)&(y>=0)],minlength=3)
    rows.append([label,ref*1000,int(sum(y!=orig)),int(sum(y>=0)),str(c.tolist()),float(max(c)/sum(c))])
path=Path('artifacts/revision_v2/Tables.xlsx')
wb=xl.load_workbook(path)
def block(sh,title,headers,rows):
 h=sh.max_row+3
 for i,row in enumerate([[title],headers]+rows):
  for j,value in enumerate(row,1):
   c=sh.cell(h+i,j,value);c._style=copy(sh.cell(1 if i<2 else 2+i%2,j)._style)
   c.number_format='0.000000' if type(value)==float else 'General'
   col=sh.column_dimensions[get_column_letter(j)];col.width=max(col.width,19)
  sh.row_dimensions[h+i].height=28
 sh.merge_cells(start_row=h,end_row=h,start_column=1,end_column=len(headers))
 sh.print_area=f'A1:{get_column_letter(sh.max_column)}{sh.max_row}'
m=pd.read_csv('artifacts/seedvig_full/phase5/matched_models.csv').query("view=='moving'")
block(wb['SEED moving'],'K = 0   /   Full-session paired macro-F1, epoch-local minus de_movingAve. Holm family of three above-zero tests.',['Model','K (min)','Experiments','HL','Lower 95%','Upper 95%','p_zero','p_zero_holm'],[[{'histC':'HistGB','balancedLR':'Weighted LR'}.get(x.local,x.local),0,23,x.hl,*ast.literal_eval(x.ci),x.p,x.holm] for x in m.itertuples()])
d=pd.read_csv(v/'prefix_rt.csv').query('unique_record')
sh=wb['SADT trial audit']
block(sh,'s06_051119m   /   Change only the behavioral reference. Class counts follow ordinary, poor, optimal.',['Reference','q (ms)','Changed','Classified','Fixed counts','Majority share'],rows)
block(sh,'All completed prefix responses before EEG exclusions. Groups use session q, not individual response duration.',['q group','Sessions','RT < 30 ms','Prefix RTs','Fraction'],[['q < 30 ms' if k else 'q >= 30 ms',len(g),int(g.under30ms.sum()),int(g.n.sum()),g.under30ms.sum()/g.n.sum()] for k,g in d.groupby('short')])
w=wb['RT54 robustness'];idx=next(row[0].row for row in w if [c.value for c in row[:4]]==['logRT','Ridge','source','full'])
print('Ridge',idx)
for c in w[idx]:c.fill=xl.styles.PatternFill('solid',fgColor='D6F1EB')
g=wb['Guide']
for lab,msg in [('RT54 Ridge',f'RT54 robustness, row {idx}. Full log RT, 25 subjects, 54 sessions, scoring excludes constant channels. See p_zero_holm.'),('SADT trial audit','Below session rows are the s06 reference sensitivity and all completed prefix responses grouped by q.'),('SEED moving','The first block is K = 10 versus frozen. The lower block is K = 0, epoch-local minus moving-average.'),('Neural seeds','SEED main and SEED budgets average three seeds within experiment. SEED sensitivity and Fig. 6(e,f) use only 20261203.')]:
 g.append([lab,msg])
 for c in g[g.max_row]:c._style=copy(g.cell(2,c.column)._style)
 g.row_dimensions[g.max_row].height=48
 if lab=='RT54 Ridge':g.cell(g.max_row,1).hyperlink=xl.worksheet.hyperlink.Hyperlink(ref=g.cell(g.max_row,1).coordinate,location=f"'RT54 robustness'!A{idx}")
wb['SEED budgets']['A1'].comment=xl.comments.Comment(msg,'Study authors')

wb.save(path)
