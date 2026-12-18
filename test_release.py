from pathlib import Path
import numpy as np
import pandas as pd
from seedvig_exact_stats import evaluate,holm
from seedvig_raw_local_features import epoch_local_differential_entropy
from sadt_blind import trials
from seedvig_full_classical import covariance_root
from sadt_followup_core import shifted
from seedvig_offline import score
x=np.random.default_rng(4).normal(size=(3000,30)).astype('f')
z=epoch_local_differential_entropy(x,500,3)
assert z.shape==(2,30,5)
x[1500:]*=10
np.testing.assert_allclose(z[0],epoch_local_differential_entropy(x,500,3)[0])
w=trials([(251,299000),(253,300000),(254,300500),(252,602000),(253,603000),(255,604000)],500,610000)
assert w[0]['prefix'] and w[1]['fixed'] and w[1]['start']==600500
a=covariance_root(x[:20],-.5)
np.testing.assert_allclose(a@(np.cov(x[:20],rowvar=False)+.01*np.eye(30))@a,np.eye(30),atol=1e-9)
for d in [np.zeros(26),np.repeat(.02,26),np.linspace(-.1,.2,27)]:
    evaluate(d)
for cls in [False,True]:
    y=np.arange(23)%3;p=y[::-1]
    np.testing.assert_allclose(shifted(y,p,cls),[score(np.roll(y,k),p,cls) for k in range(len(y))],atol=1e-7)
for tag,n in [('seed',23),('sadt',25)]:
    data=pd.read_csv(Path(__file__).parent/(tag+'_effects.csv'))
    assert data.shape==(n,5 if tag=='seed' else 4)
    vals=[evaluate(data[c].values) for c in data]
    expected=[.130008,.145324,.192085,.202638,.1911] if tag=='seed' else [.062913,.069410,.109949,.115612]
    np.testing.assert_allclose([v['hl'] for v in vals],expected,atol=.00005)
    print(tag,'HL', [round(v['hl'],6) for v in vals],'Holm',holm([v['superiority_p'] for v in vals]))
    assert max(holm([v['superiority_p'] for v in vals]))<.025
print('Tests passed')
