"""Supplement to the locked causal protocol. Ex ante nested random-effects allocation.
All token weights are computed from true segment length before seeing any labels.
"""
import math
import numpy as np
from chain import flops, UNIT, COSTS
from causal_data import SEQ, M, W
import causal_policy as P
from online import coefficients

OUT=SEQ/'effects'
ARMS=('effects','effects_full')
LAM=(512,1024)
def config(fam,c):
    assert fam in ARMS
    return (*P.config('length',c)[:3],LAM[c%2])
def law(L,lam,full=False):
    L=np.asarray(L)
    a=np.arange(M+1)*W
    t=np.minimum(L[:,None],a[None,:])
    C=np.diff(flops(t),axis=1)/UNIT
    S=1.+lam/L
    beta=(lam+L[:,None])/(lam+t[:,1:])
    R=S[:,None]*(lam/(lam+t))*(1.-t/L[:,None])
    D=-np.diff(R,axis=1)
    live=C>0
    raw=np.sqrt(D/np.where(live,C,1.))
    if full:
        prop=np.sqrt(S/C.sum(1))
        q=np.ones_like(beta)
        beta[:]=1.
    else:
        prop=raw[:,0]
        q=raw/prop[:,None]
        # Extend the final survival probability; the realized length is censored at K.
        q=np.where(live,q,q[np.arange(len(q)),live.sum(1)-1,None])
        assert np.min(q)>=.25 and np.max(np.diff(q,axis=1))<1.e-10
    return prop,q,beta,S,D,C,R
class Plan:
    def __init__(self,d,f,c,seed):
        self.d=d
        self.batch,self.lr,self.schedule,self.lam=config(f,c)
        self.name=f
        self.adaptive=False
        self.rng=np.random.default_rng(seed)
        self.used=self.steps=0
        self.hist=[]
        L=np.arange(1,1+W*M)
        K=(L+W-1)//W
        v,self.q,b,S,D,C,R=law(L,self.lam,full=f=='effects_full')
        w=v[d.L-1]
        self.pr=w/(d.targ@w)
        self.cdf=P.cdf(d,self.pr)
        self.maxcost=int(COSTS[-1])
        # coefficients takes row selectors starting at 1, here indexed by actual length.
        self.gamma=np.stack([coefficients(b,self.q,L,np.minimum(K,h))/L[:,None]
                            for h in range(1,M+1)],axis=1)
        self.mass0=self.correction=self.adjust_sec=0.
    def sample(self,remain):
        d=self.d
        r=self.rng.random((self.batch,2))
        i=np.searchsorted(self.cdf,r[:,0],side='right')
        k=d.K[i]
        L=d.L[i]
        h=np.minimum(k,(r[:,1,None]<self.q[L-1]).sum(1))
        t=np.minimum(L,h*W)
        bill=flops(t)
        n=np.searchsorted(np.cumsum(bill),remain,side='right')
        assert n>0 and remain>=self.maxcost
        i,k,L,h,t,bill=i[:n],k[:n],L[:n],h[:n],t[:n],bill[:n]
        b=self.gamma[L-1,h-1]/self.pr[i,None]/n
        self.mass0=float((b*d.valid[i]).sum())
        self.correction=(1.-self.mass0)/(1.-.9**self.steps) if self.steps else 0.
        self.used+=int(n)
        self.steps+=1
        return i,k,h,t,bill,self.pr[i],self.q[L-1,k-1],b
def verify():
    from causal_data import Segments
    d=Segments('train')
    L=np.arange(1,1+W*M)
    K=(L+W-1)//W
    live=(np.arange(M)<K[:,None])
    V=(L[:,None]-np.arange(M)*W).clip(0,W)
    n=0
    for f in ARMS:
        for c in (0,1):
            a=Plan(d,f,c,1)
            g,q,b,S,D,C,R=law(L,a.lam,f=='effects_full')
            stops=-np.diff(np.pad(q*live,((0,0),(0,1))),axis=1)
            np.testing.assert_allclose(stops.sum(1),1.)
            assert np.min(stops)>-1.e-10
            assert np.max(np.abs((a.gamma*stops[:,:,None]).sum(1)*L[:,None]-live))<1.e-12
            masses=(a.gamma*V[:,None,:]).sum(2)
            np.testing.assert_allclose((stops*masses).sum(1),1.)
            # A rank-one random effect plus independent innovations. Includes all incomplete end blocks.
            direct=(stops*(masses**2+a.lam*(a.gamma**2*V[:,None,:]).sum(2))).sum(1)
            assert np.max(abs((D/q).sum(1)/direct-1.))<1.e-11
            assert np.max(abs((D/q).sum(1)-S-(np.diff(1/q,axis=1)*R[:,1:-1]).sum(1)))<1.e-10
            if f=='effects':
                assert np.max(abs(D-C*(g[:,None]*q)**2))<1.e-10
            d0=d.L-1
            cost=d.targ@(a.pr*(C[d0]*q[d0]).sum(1))
            second=d.targ@(direct[d0]/a.pr)
            penalty=d.targ@((masses[d0]**2*stops[d0]).sum(1)/a.pr)-1
            print(f,a.lam,'mass',d.targ@a.pr,'product',second*cost,'slope',penalty*cost,
                'expected bill',cost,'minimum q',q.min(),'minimum w',a.pr.min(),'max w',a.pr.max())
            n+=len(L)
    print(n,'exact finite-length tests')
if __name__=='__main__':verify()
