"""Joint root/stop design and token-calibrated complete comparator. No current gradients used."""
import numpy as np,math
from token_bounds import Problem
from token_calibration import Law,laplace
from chain import flops,UNIT,COSTS
from causal_data import SEQ,Segments,W,M
import causal_policy as P
OUT=SEQ/'marginal'
ARMS=('marginal','marginal_full')
LAM=(512,1024)
def config(f,c):
    assert f in ARMS and 0<=c<P.CELLS
    return ((2,3,4,8)[(c//2)%4],*P.config('length',c)[1:3],LAM[c%2])
def multiplier(f,n,lam):
    # From a cost-only proxy analysis on training lengths. No observations of training progress.
    return (1.25 if lam==512 else 1.40) if f=='marginal_full' else (1.55 if n<8 else 1.75)
class Calibrated:
    def __init__(self,d,f,n,lam,L,p,check=False):
        self.n=n
        self.lam=lam
        full=f=='marginal_full'
        prob=Problem(L,p,lam,'full' if full else 'stop')
        self.rho=rho=multiplier(f,n,lam)*(1+lam/512)/(n-1)
        z=prob.optimal_relaxation(rho)[0]
        raw=z-np.c_[z[:,1:],np.zeros(len(z))]
        assert np.min(raw)>-1.e-14
        keep=raw>1.e-16
        G,H=np.where(keep)
        mass=raw[keep];mass/=mass.sum()
        T=prob.t[keep]
        law=Law(mass,T,prob.last[keep],p,lam)
        v,val,*_=law.solve(n,np.inf)
        # Map the law to actual retained 64-token block indices. A repeated survival probability
        # yields no outcome at that endpoint. Full support at the terminal endpoint is mandatory.
        root=np.bincount(G,mass,minlength=len(L))
        mapping=np.zeros(W*M+1)
        mapping[L]=root/p
        self.pr=mapping[d.L]
        self.cdf=P.cdf(d,self.pr)
        cut=(T-1)//W
        a=np.zeros((W*M+1,M))
        a[L[G],cut]=mass/root[G]
        self.surv=np.flip(np.cumsum(np.flip(a,1),axis=1),axis=1)
        self.surv[L,0]=1.
        self.keys=np.full(a.shape,-1,int)
        self.keys[L[G],cut]=np.arange(len(G))
        j=(L-1)//W
        end=self.surv[L,j]
        assert end.min()>0. and np.max(end)<1.+1.e-12
        self.v=v
        self.r=law.r
        self.cost=mass@prob.F[keep]
        self.expected_risk=val
        self.minimum=end.min()
        fields=law.fields(v)
        # Endpoint coefficients are constant inside intervals of indistinguishable positions.
        tag=np.zeros((len(L),M))
        for jj in range(M):
            rows=cut>=jj
            first,ix=np.unique(G[rows],return_index=True)
            tag[first,jj]=fields[rows][ix]
        j=np.arange(M)
        live=j<=cut[:,None]
        self.base=live*((tag[G]-v[:,None])/lam+v[:,None]/(lam+T[:,None]))/n
        self.scale=live/(lam+T[:,None])/n
        if check:
            # Integrate the shift conditional on each endpoint with a finer quadrature.
            r=law.r
            nodes,w=laplace(n,r,k=36)
            Y=np.exp(-r[:,None]*nodes)
            b=mass@Y
            J=Y@(w*b**(n-1))
            Q=Y@(w*b**(n-2)*((mass*r*v)@Y))
            shift=(n-r*v)*J-(n-1)*Q
            integrated=n*(self.base+shift[:,None]*self.scale)
            goal=p[:,None]/L[:,None]*(j*W<L[:,None])
            amounts=np.zeros_like(goal)
            np.add.at(amounts,G,mass[:,None]*integrated)
            self.error=float(np.max(abs(amounts-goal)/np.maximum(goal,1.e-10)))
            assert self.error<1.e-7,(f,n,lam,self.error)
            assert np.max(abs(mass@np.ones(len(mass))-1))<1.e-12
    def draw(self,d,u):
        ids=np.searchsorted(self.cdf,u[:,0],side='right')
        k=d.K[ids];L=d.L[ids]
        h=(u[:,1,None]<self.surv[L]).sum(1)
        x=self.keys[L,h-1]
        assert np.min(x)>=0 and np.min(h)>0
        r=self.r[x]
        z=(self.n-r@self.v[x])/r.sum()
        b=self.base[x]+z*self.scale[x]
        t=np.minimum(h*W,L)
        return ids,k,h,t,flops(t),self.pr[ids],self.surv[L,k-1],b

class Plan:
    def __init__(self,d,f,c,seed,prechecked=None):
        self.d=d
        self.name=f
        self.batch,self.lr,self.schedule,self.lam=config(f,c)
        self.adaptive=False
        self.maxcost=int(COSTS[-1])
        self.rng=np.random.default_rng(seed)
        self.used=self.steps=0
        self.cdf=P.cdf(d,np.ones(len(d.L)))
        z=np.bincount(d.L,d.targ)
        L=np.flatnonzero(z)
        p=z[L]/z.sum()
        # Guard the worst price before drawing any part of an update.
        # Reuse only the plans computed inside this run's timed setup, except external audit.
        self.books={}
        for n in range(2,self.batch+1):
            key=(f,n,self.lam)
            if prechecked is not None and key in prechecked:self.books[n]=prechecked[key]
            else:
                self.books[n]=Calibrated(d,f,n,self.lam,L,p,check=prechecked is not None)
                if prechecked is not None:prechecked[key]=self.books[n]
    def sample(self,remain):
        n=min(self.batch,remain//self.maxcost)
        assert n>0
        u=self.rng.random((self.batch,2))[:n]
        if n==1:
            idx=np.searchsorted(self.cdf,u[:,0],side='right')
            k=self.d.K[idx]
            t=self.d.L[idx]
            info=(idx,k,k,t,flops(t),np.ones(1),np.ones(1),(np.arange(M)<k[:,None])/t[:,None])
        else:info=self.books[n].draw(self.d,u)
        self.used+=int(n);self.steps+=1
        return info
def test():
    res=[]
    rng=np.random.default_rng(741077)
    for split in ('train','test'):
        d=Segments(split)
        books={}
        for f in ARMS:
            for c in (6,7):
                policy=Plan(d,f,c,4646,books)
                for n in range(1,9):
                    a=policy.books.get(n)
                    err=0.
                    for j in range(320):
                        rest=int(n*policy.maxcost+rng.integers(0,policy.maxcost))
                        idx,k,h,t,b,w,q,co=policy.sample(rest)
                        assert 0<sum(b)<=rest and np.all(t<=d.L[idx]) and len(t)==n
                        assert np.all(w>0.) and np.all(q>0.) and np.max(q)<1.+1.e-12
                        err=max(err,abs((co*d.valid[idx]).sum()-1.))
                        if f=='marginal_full':assert np.array_equal(k,h)
                    assert err<1.e-10
                    res.append(dict(split=split,arm=f,n=n,lam=policy.lam,draws=320,max_error=err,
                        integrated=a.error if a else 0.,min_q=a.minimum if a else 1.,
                        work=a.cost if a else None,product=a.cost*a.expected_risk if a else None))
        print(split,len(res),max(v['max_error'] for v in res),max(v['integrated'] for v in res),flush=True)
    from utils import write_table
    write_table(OUT/'algebra.csv',res)
if __name__=='__main__':test()
