"""Without replacement: a known-metadata hard cap with a second unbiased correction on rare overflow.
No model gradients are passed to hard_cap(). Only final-stage costs vary inside a stratum.
"""
import itertools, math
import numpy as np
from chain import UNIT
from quotas import risk,Planner
from utils import write_json
LAMBDA=np.geomspace(.05,16.,27)
EPS=1.e-6

def cmgf(v,m,lam=LAMBDA):
    # log MGF of a centered simple-random-sample sum, without replacement.
    n=len(v)
    if m==0 or m==n:return np.zeros_like(lam)
    x=v-np.mean(v)
    if m>n//2:x=-x;m=n-m
    # Elementary symmetric polynomial in log space. The complement identity
    # avoids the much larger recurrence when the sample is close to a census.
    a=np.full((m+1,len(lam)),-np.inf)
    a[0]=0
    for j,y in enumerate(x):
        s=min(j+1,m)
        a[1:s+1]=np.logaddexp(a[1:s+1],a[:s]+y*lam)
    return a[m]-math.log(math.comb(n,m))

def hard_cap(k,n,prices,last,eps=EPS):
    # k_j is the number of active stages of each stratum. n contains the integer quotas.
    # prices are stratum mean stage costs. last contains each unit's final incremental cost.
    active=(np.arange(prices.shape[1])[None,:]<(k-1)[:,None])
    fixed=int(round((prices*n*active).sum()*UNIT))
    m=n[:,-1]
    v=[np.rint(a*UNIT).astype('i8') for a in last]
    mean=fixed+sum(a.mean()*j for a,j in zip(v,m))
    top=fixed+sum(int(np.sort(a)[-j:].sum()) for a,j in zip(v,m))
    assert abs(mean-UNIT*(prices*n).sum())<.1
    low=np.array([a.min() for a in v])
    logmgf=sum(cmgf(a/UNIT,int(j)) for a,j in zip(v,m))
    # Pick the Chernoff parameter solely by cost metadata. Small conservative numerical padding.
    margins=(logmgf-np.log(eps)+1.e-7)/LAMBDA
    b=margins.argmin()
    cap=min(top,math.ceil(mean+margins[b]*UNIT+1))
    d=np.zeros(len(k),int)
    need=top-cap
    if need>0:
        possible=low@(m-1)
        if possible>=need:
            # Thin gently across strata, retaining at least one full observation in each.
            d=np.floor((m-1)*(need/possible)).astype(int)
            left=need-low@d
            while left>0:
                i=int(np.argmax(np.where(d<m-1,low*(m-d)/(1.+d),-1.)))
                d[i]+=1
                left-=low[i]
        else:cap=top
    assert np.all(m>d) and top-low@d<=cap
    price=cap/UNIT
    if cap>=top:tail=0.
    else:tail=math.exp(logmgf[b]-LAMBDA[b]*(cap-mean)/UNIT+1.e-7)
    assert tail<=eps+1.e-13
    # A bound on the added variance relative to the final-level centered population scatter.
    N=np.array(list(map(len,v)))
    lam=d*(N-1.)/(m*(m-d)*np.maximum(m-1,1))
    return dict(fixed=fixed/UNIT,expected=mean/UNIT,top=top/UNIT,cap=price,
                slope=LAMBDA[b],p_overflow=tail,quantity_dropped=int(d.sum()),
                lower_expected=(mean-tail*sum(int(np.sort(a)[-j:].sum()) for a,j in zip(v,d) if j))/UNIT,
                d=d,penalty=tail*lam)

def test():
    rng=np.random.default_rng(783545)
    err=0.;err2=0.;cases=0;overflows=0
    for n in range(3,10):
        x=np.rint(rng.uniform(.1,1.9,n)*UNIT)/UNIT
        F=rng.normal(size=(n,4))
        R=rng.normal(size=(n,4))
        Y=F+R
        for m in range(2,n):
            S=np.array(list(itertools.combinations(range(n),m)))
            y=x[S].sum(1)
            val=cmgf(x,m)
            true=np.log(np.mean(np.exp(LAMBDA*(y-y.mean())[:,None]),0))
            err=max(err,np.max(abs(val-true)))
            # Artificially force rescues for a substantial fraction, so the variance
            # bound, unbiasedness and accounting are genuinely exercised.
            for kept in [1,m-1]:
                cap=y.max()-(m-kept)*min(x)
                over=y>cap+1.e-12
                pred=[];mse=[]
                for j,a in enumerate(S):
                    s=kept if over[j] else m
                    subsets=np.array(list(itertools.combinations(a,s)))
                    assert x[subsets].sum(1).max()<=cap+1.e-10
                    obs=F.mean(0)+R[subsets].mean(1)
                    pred.append(obs.mean(0))
                    mse.append(np.mean(np.sum((obs-Y.mean(0))**2,axis=1)))
                assert np.max(abs(np.mean(pred,0)-Y.mean(0)))<1.e-10
                sigma=np.var(R,axis=0,ddof=1).sum()
                base=(1/m-1/n)*sigma
                delta=over.mean()*(1/kept-1/m)*(n-1)/(m-1)*sigma
                assert base<=np.mean(mse)+1.e-9 and np.mean(mse)<=base+delta+1.e-9
                exact=(1/kept-1/m)*np.mean(over*np.var(R[S],axis=1,ddof=1).sum(1))
                err2=max(err2,abs(base+exact-np.mean(mse)))
                cases+=len(over);overflows+=int(over.sum())
    assert err<1.e-10 and err2<1.e-10
    return dict(seed=783545,subsets=cases,rescues=overflows,mse_error=err2,log_mgf_error=err)
if __name__=='__main__':
    info=test()
    print(info)
    write_json('causal/catalog/overflow_test.json',info)
