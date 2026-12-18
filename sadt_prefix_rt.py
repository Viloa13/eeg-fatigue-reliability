from pathlib import Path
import numpy as np,pandas as pd,json
from scipy.io import loadmat
import argparse
p=argparse.ArgumentParser()
p.add_argument('--raw',type=Path,default=Path('6427334'))
args=p.parse_args()
root=Path('artifacts/sadt')
out=root/'integrity'
rows=[];events=[]
for f in sorted((root/'blind').glob('*.json')):
    rec=json.loads(f.read_text())
    s=f.stem
    ev=[r for r in rec['rows'] if 'rt' in r and r['response']<=300000]
    x=np.array([r['response']-r['onset'] for r in ev])
    ref=np.percentile(x/500,5)
    if ref<.03:
        eeg=loadmat(args.raw/(s+'.set'),squeeze_me=True,struct_as_record=False,variable_names=['EEG'])['EEG']
        assert eeg.srate==500
        ts=[(int(float(e.type))%1000,float(e.latency)-1) for e in eeg.event]
        pairs={(int(t),int(u)):(a,b,u-t) for (a,t),(b,u) in zip(ts,ts[1:]) if a in (251,252) and b==253}
        for r in ev:
            a,b,delta=pairs[r['onset'],r['response']]
            assert abs(delta/500-r['rt'])<1e-10
            events.append(dict(session=s,onset=r['onset'],code=a,response_code=b,delta_samples=delta,rt_ms=delta*2,retained=r['reason']=='ok'))
        del eeg
    y=x*2
    kept=y[[r['reason']=='ok' for r in ev]]
    rows.append(dict(session=s,subject=rec['subject'],unique_record=s!='s04_051130m',n=len(x),min_ms=y.min(),q05_ms=ref*1000,q25_ms=np.percentile(y,25),median_ms=np.median(y),q75_ms=np.percentile(y,75),under30ms=sum(y<30),under100ms=sum(y<100),retained_n=len(kept),kept_q05=np.percentile(kept,5),short=ref<.03))
d=pd.DataFrame(rows)
d.to_csv(out/'prefix_rt.csv',index=False)
pd.DataFrame(events).to_csv(out/'raw_short_events.csv',index=False)
print(d[d.short].to_string(index=False))
print(d[~d.short].q05_ms.describe())
print(d.query('unique_record and short')[['n','under30ms','under100ms']].sum())
print(d.query('not short')[['n','under30ms','under100ms']].sum())
