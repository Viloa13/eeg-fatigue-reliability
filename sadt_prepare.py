from pathlib import Path
import json, traceback
import numpy as np
from scipy.io import loadmat
from sadt_blind import trials,extract
import argparse
parser=argparse.ArgumentParser()
parser.add_argument('--data',type=Path,default=Path('6427334'))
parser.add_argument('--out',type=Path,default=Path('SADT_pilot'))
args=parser.parse_args()
args.out.mkdir(exist_ok=True)
audit=Path('artifacts/sadt/blind')
audit.mkdir(exist_ok=True)
manifest=json.loads(Path('artifacts/sadt/figshare_v5.json').read_text())
channels='FP1 FP2 F7 F3 FZ F4 F8 FT7 FC3 FCZ FC4 FT8 T3 C3 CZ C4 T4 TP7 CP3 CPZ CP4 TP8 T5 P3 PZ P4 T6 O1 OZ O2'.split()
for item in manifest['files']:
    path=args.data/item['name']
    if path.suffix!='.set':continue
    target=args.out/(path.stem+'.npz')
    meta=audit/(path.stem+'.json')
    if target.exists() and meta.exists():continue
    try:
        assert path.stat().st_size==item['size']
        eeg=loadmat(path,squeeze_me=True,struct_as_record=False,variable_names=['EEG'])['EEG']
        names=[str(c.labels).upper().strip() for c in eeg.chanlocs]
        assert eeg.srate==500 and eeg.trials==1 and eeg.data.shape==(eeg.nbchan,eeg.pnts)
        events=[(int(float(e.type))%1000,int(e.latency)-1) for e in eeg.event]
        assert all(a[1]<=b[1] for a,b in zip(events,events[1:]))
        rows=trials(events,500,int(eeg.pnts))
        keep=[r for r in rows if r['reason']=='ok']
        idx=[names.index(c) for c in channels]
        wave,de=extract(eeg.data,rows,500,idx)
        report=dict(session=path.stem,subject=path.stem.split('_')[0],minutes=eeg.pnts/30000,channels=names,
                    rate=500,history=str(eeg.history),ica_size=int(np.size(eeg.icaweights)),
                    event_codes=sorted(set(c for c,_ in events)),rows=rows)
        arrays={k:np.array([r[k] for r in keep]) for k in ['start','onset','response','offset','rt','prefix','fixed','immediate']}
        np.savez(target,wave=wave.astype('float32'),de=de.reshape(len(keep),-1),**arrays)
        meta.write_text(json.dumps(report),encoding='utf8')
        print(path.name,len(rows),len(keep),flush=True)
        del eeg,wave
    except Exception:
        print('FAILED',path.name,flush=True)
        raise
