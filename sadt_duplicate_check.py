import numpy as np,json, itertools
from pathlib import Path
from scipy.io import loadmat
from collections import defaultdict
from argparse import ArgumentParser
p=ArgumentParser()
p.add_argument('--raw',type=Path,default=Path('6427334'))
p.add_argument('--cache',type=Path,default=Path('SADT_pilot'))
args=p.parse_args()
out=Path('artifacts/sadt/integrity');out.mkdir(parents=True,exist_ok=True)
files=list(args.raw.glob('*.set'))
groups=defaultdict(list)
for f in files:groups[f.stat().st_size].append(f)
print(len(files),[[f.name for f in g] for g in groups.values() if len(g)>1],flush=True)
def load(f):
 return loadmat(f,squeeze_me=True,struct_as_record=False,variable_names=['EEG'])['EEG']
a,b=[args.raw/(s+'.set') for s in ('s04_051130m','s05_051120m')]
with a.open('rb') as x,b.open('rb') as y:
 identical=all(chunk==y.read(len(chunk)) for chunk in iter(lambda:x.read(2**20),b'')) and a.stat().st_size==b.stat().st_size
u,v=load(a),load(b)
def events(e):return [(str(t.type),float(t.latency)) for t in e.event]
def channels(e):return [str(c.labels) for c in e.chanlocs]
r=dict(bytes_equal=identical,shape=u.data.shape,rate=float(u.srate),events=len(u.event),event_times_and_codes_equal=events(u)==events(v),same_channel_order=channels(u)==channels(v),all_samples_equal=np.array_equal(u.data,v.data,equal_nan=True),different_values=int(np.count_nonzero(u.data!=v.data)),labels=channels(u),internal_names=[str(getattr(e,'setname','')) for e in (u,v)])
r['channel_differences']={k:int((x!=y).sum()) for k,x,y in zip(channels(u),u.data,v.data)}
for k in ('wave','de','onset','response','rt'):
 with np.load(args.cache/(a.stem+'.npz')) as x,np.load(args.cache/(b.stem+'.npz')) as y:
  r[k+'_equal']=np.array_equal(x[k],y[k])
print(r['channel_differences'],r['wave_equal'],r['de_equal'],flush=True)
del u,v
records=[json.loads(f.read_text(encoding='utf8')) for f in Path('artifacts/sadt/blind').glob('*.json')]
assert len(records)==len(files)==len(json.loads(Path("artifacts/sadt/figshare_v5.json").read_text())["files"])
pairs=list(itertools.combinations(records,2))
r['matching_event_sequences']=[[x['session'],y['session']] for x,y in pairs if x['rows']==y['rows']]
r['pairs']=len(pairs)
r['equal_duration_pairs']=[[x['session'],y['session']] for x,y in pairs if x['minutes']==y['minutes']]
print(r['matching_event_sequences'],len(r['equal_duration_pairs']))
(out/'duplicates.json').write_text(json.dumps(r,indent=2))

assert r['event_times_and_codes_equal'] and r['wave_equal'] and r['de_equal']
