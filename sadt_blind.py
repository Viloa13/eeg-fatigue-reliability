"""Blind SADT event audit. All coordinates below are zero-based sample indices."""
import json
from pathlib import Path
import numpy as np
from scipy.io import loadmat
from seedvig_raw_local_features import epoch_local_differential_entropy

root = Path('artifacts/sadt')

def trials(events, rate, length):
    result = []
    previous_offset = 0
    for i,(code,onset) in enumerate(events):
        if code not in (251,252):
            continue
        start = onset - 3*rate
        row = dict(onset=onset, start=start, direction=code)
        result.append(row)
        if i+2>=len(events) or events[i+1][0]!=253 or events[i+2][0] not in (254,255):
            row['reason']='incomplete'
            previous_offset=length
            continue
        response,offset=events[i+1][1],events[i+2][1]
        if not 0<=onset<response<=offset<length:
            row['reason']='timing'
            previous_offset=length
            continue
        row.update(response=response,offset=offset,rt=(response-onset)/rate)
        if start<previous_offset or (i and events[i-1][1]>=start and events[i-1][0] not in (254,255)):
            row['reason']='overlap'
        else:
            row.update(reason='ok',prefix=response<=600*rate,immediate=start>=600*rate,fixed=start>=1200*rate)
        previous_offset=offset
    return result

def inspect(path):
    eeg=loadmat(path,squeeze_me=True,struct_as_record=False,variable_names=['EEG'])['EEG']
    rate=int(eeg.srate)
    assert eeg.trials==1 and eeg.data.shape==(eeg.nbchan,eeg.pnts)
    codes=[]
    for event in np.atleast_1d(eeg.event):
        raw=str(event.type).strip()
        code=int(float(raw))%1000 if raw.replace('.','',1).isdigit() else -1
        codes.append((code,int(round(float(event.latency)))-1))
    assert all(a[1]<=b[1] for a,b in zip(codes,codes[1:]))
    rows=trials(codes,rate,int(eeg.pnts))
    usable=[r for r in rows if r['reason']=='ok']
    if not usable:
        raise ValueError(f'No complete trials: {path.name}, codes={set(c for c,_ in codes)}')
    channels=[str(ch.labels) for ch in np.atleast_1d(eeg.chanlocs)]
    return dict(session=path.stem,subject=path.stem.split('_')[0],rate=rate,
                minutes=float(eeg.pnts)/rate/60,nchan=int(eeg.nbchan),channels=channels,
                event_codes=sorted(set(c for c,_ in codes)),n=len(rows),usable=len(usable),
                counts={k:sum(r[k] for r in usable) for k in ['prefix','immediate','fixed']},
                history=str(getattr(eeg,'history','')),rows=rows)

def extract(data, rows, rate, eeg_indices):
    windows=np.stack([data[:,r['start']:r['onset']][eeg_indices] for r in rows if r['reason']=='ok'])
    assert windows.shape[2]==3*rate and np.isfinite(windows).all()
    samples=windows.transpose(0,2,1).reshape(-1,len(eeg_indices)).astype(np.float32)
    de=epoch_local_differential_entropy(samples,rate,epoch_seconds=3)
    return windows,de

if __name__=='__main__':
    folder=root/'blind'
    folder.mkdir(exist_ok=True)
    for path in sorted(root.glob('*.set')):
        result=inspect(path)
        (folder/(path.stem+'.json')).write_text(json.dumps(result,indent=2),encoding='utf8')
        print(path.name,result['counts'],flush=True)
