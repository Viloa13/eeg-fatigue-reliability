"""Run beside SADT.xlsx and seed_pairs.csv. Requires numpy, pandas, scipy and openpyxl."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar, brentq
from scipy.special import ndtr
from scipy.stats import nct, t, chi2
from scipy.integrate import quad

def reml(groups):
    # Profile out the intercept and residual variance at variance ratio r.
    n=np.array(list(map(len,groups)))
    means=np.array(list(map(np.mean,groups)))
    within=sum(np.sum((x-x.mean())**2) for x in groups)
    df=n.sum()-1
    def fit(r):
        w=n/(1+r*n)
        mu=np.average(means,weights=w)
        v=(within+w@((means-mu)**2))/df
        return df*np.log(v)+np.log1p(r*n).sum()+np.log(w.sum()),mu,np.sqrt(v/w.sum())
    res=minimize_scalar(lambda u:fit(np.expm1(u))[0],bounds=(0,20),method='bounded')
    r=0 if fit(0)[0]<=res.fun else np.expm1(res.x)
    _,mu,se=fit(r)
    return mu,se,r/(1+r)

def bootstrap(groups):
    rng=np.random.default_rng(20261218)
    n=np.array(list(map(len,groups)))
    k=len(n)
    ix=rng.integers(k,size=(10000,k))
    one=np.array(list(map(np.mean,groups)))[ix].mean(axis=1)
    two=np.zeros_like(ix,dtype=float)
    for j,x in enumerate(groups):
        mask=ix==j
        two[mask]=rng.choice(x,(mask.sum(),len(x))).mean(axis=1)
    two=two.mean(axis=1)
    return *np.quantile(one,[.025,.975]),*np.quantile(two,[.025,.975]),two.std()/one.std()

def design(n,sd):
    # Single paired normal contrast. TOST at true difference zero.
    def power(k,d):
        return nct.sf(t.ppf(.975,k-1),k-1,d*np.sqrt(k)/sd)
    def equiv(k):
        a=.02*np.sqrt(k)/sd
        b=t.ppf(.95,k-1)
        return quad(lambda u:max(0,2*ndtr(a-b*np.sqrt(chi2.ppf(u,k-1)/(k-1)))-1),0,1,epsabs=1e-9)[0]
    mde=brentq(lambda d:power(n,d)-.80,0,1)
    def needed(fn):
        lo,hi=2,1000
        while hi-lo>1:
            mid=(hi+lo)//2
            if fn(mid)>=.8:hi=mid
            else:lo=mid
        assert fn(hi-1)<.8<=fn(hi)
        return hi
    return n,sd,mde,.02+mde,needed(lambda k:power(k,.02)),needed(equiv)

d=pd.read_excel('SADT.xlsx',sheet_name='sessions')
seed=pd.read_csv('seed_pairs.csv')
seed['delta']=seed.adapted-seed.frozen
plans=[]
for suffix,x in seed.groupby('suffix'):
    delta=x.groupby('experiment').delta.mean()
    plans.append(['SEED-VIG',suffix,*design(len(delta),delta.std())])
out=[]
def contrast(ref,model,suffix='full',method='source',col='gain'):
    reg=ref=='RMSE'
    x=d[(d.task==("logRT" if reg else "classification"))&(d.model==model)&(d.method==method)&(d.suffix==suffix)&(d.qualified|reg)]
    assert x.session.nunique()==len(x)==(61 if reg else 60)
    assert np.allclose(x[col],x.reference-x.score if reg else x.score-(x.diagnostic if col=='diag_gain' else x.reference))
    groups=[g.sort_values('session')[col].values for _,g in x.groupby('subject')]
    mu,se,icc=reml(groups)
    margin=0 if reg else .02
    means=np.array(list(map(np.mean,groups)))
    out.append([ref,model,suffix,len(groups),len(x),mu,mu-1.959964*se,mu+1.959964*se,icc,margin,ndtr((margin-mu)/se),means.mean(),*bootstrap(groups)])
    if method=='adabn':
        plans.append(['SADT',suffix,*design(len(groups),means.std(ddof=1))])
for ref in ['Source','Diagnostic']:
    for m in ['LR','HistGB','EEGNet','ShallowConvNet']:
        contrast(ref,m,col='gain' if ref=='Source' else 'diag_gain')
contrast('RMSE','HistGB')
for m,method in [('EEGNet','adabn'),('HistGB','coral')]:
    for s in ['fixed','immediate']:
        contrast(method,m,s,method)
for name,rows,cols in [('S5_hierarchy',out,'comparison model suffix subjects sessions REML low high ICC null p_raw mean one_low one_high two_low two_high SE_ratio'),('S5_design',plans,'dataset suffix n SD MDE true_gain N_sup N_equiv')]:
    table=pd.DataFrame(rows,columns=cols.split())
    table.to_csv(name+'.csv',index=False)
    print(table.to_string(index=False))


