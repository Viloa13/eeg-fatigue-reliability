"""Conditional signed-rank tails and test-inverted confidence sets on paired effects."""
import argparse
from functools import lru_cache
import numpy as np
from scipy.stats import rankdata, t

@lru_cache(maxsize=4096)
def distribution(ranks):
    ways=np.zeros(sum(ranks)+1,dtype=np.int64)
    ways[0]=1
    for rank in ranks:
        ways[rank:]+=ways[:-rank].copy()
    return ways


def tails(d,mu):
    # Fixed-point arithmetic gives identical ranks to decimal ties.
    vals=np.rint(np.asarray(d)*1e12).astype(np.int64)*4
    dif=vals-int(round(mu*4e12))
    dif=dif[np.abs(dif)>4]
    ranks=(2*rankdata(np.abs(dif))).astype(int)
    ways=distribution(tuple(sorted(ranks)))
    stat=ranks[dif>0].sum()
    return ways[stat:].sum()/ways.sum(),ways[:stat+1].sum()/ways.sum()


def interval(d,alpha):
    # Acceptance on the same quarter-tick grid used for evaluation at ties and zeros.
    d=np.asarray(d); low=int(np.floor(d.min()*4e12))-16; high=int(np.ceil(d.max()*4e12))+16
    def first(predicate):
        l,r=low,high
        while l<r:
            mid=(l+r)//2
            if predicate(mid/(4e12)):r=mid
            else:l=mid+1
        return l
    lower=-np.inf if tails(d,low/4e12)[0]>=alpha else first(lambda m:tails(d,m)[0]>=alpha)/4e12
    upper=np.inf if tails(d,high/4e12)[1]>=alpha else (first(lambda m:tails(d,m)[1]<alpha)-1)/4e12
    return lower,upper


def evaluate(d):
    d=np.asarray(d)
    lo,hi=interval(d,.025); el,eu=interval(d,.05)
    sup=tails(d,.02)[0];eq=max(tails(d,-.02)[0],tails(d,.02)[1])
    assert (lo>.02)==(sup<.025)
    assert (el>-.02 and eu<.02)==(eq<.05)
    walsh=(d[:,None]+d[None,:])/2
    return dict(hl=float(np.median(walsh[np.triu_indices(len(d))])),ci95=[lo,hi],ci90=[el,eu],
                superiority_p=sup,equivalence_p=eq,degenerate=bool(np.ptp(d)==0),
                **sensitivity(d))


def sensitivity(d):
    rng = np.random.default_rng(20261203)
    bootstrap = np.median(rng.choice(d, size=(10000, len(d))), axis=1)
    mean = float(d.mean())
    result = dict(median=float(np.median(d)), median_ci95=np.quantile(bootstrap, [.025,.975]).tolist(),
                  mean=mean, mean_ci95=None, mean_tost_p=None)
    if len(d) > 1 and np.ptp(d) > 0:
        se = float(d.std(ddof=1) / np.sqrt(len(d)))
        df = len(d)-1
        half = t.ppf(.975, df)*se
        result.update(mean_ci95=[mean-half,mean+half],
                      mean_tost_p=float(max(t.sf((mean+.02)/se,df),t.cdf((mean-.02)/se,df))))
    return result


def holm(p_values):
    p_values = np.asarray(p_values, dtype=float)
    order = np.argsort(p_values)
    adjusted = np.empty_like(p_values)
    adjusted[order] = np.minimum(1, np.maximum.accumulate(p_values[order] * np.arange(len(order),0,-1)))
    return adjusted


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('differences',type=float,nargs='+')
    print(evaluate(ap.parse_args().differences))

