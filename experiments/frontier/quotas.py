"""Finite population, fixed nested samples. Continuous lower bounds and feasible integer designs."""
import numpy as np, itertools, math
from utils import pava,write_json

def scatter_cov(y,b):
    """Centered residual scatter / (N-1). Stage 0 is the null estimate."""
    n=len(y)
    z=y[:,None,:]-b
    z=z-z.mean(0)
    return np.sum(z*z,axis=(0,2))/max(1,n-1)

def risk(V,n,N):
    """n is [group,stage], inactive stages repeat the last count, V ends in 0 and is padded."""
    t=np.concatenate([1/np.asarray(N,float)[:,None],1/np.asarray(n,float)],1)
    return float(np.sum(np.diff(t,axis=1)*V[:,:-1]))

class Planner:
    def __init__(self,counts,c,V,full=False):
        self.c=np.asarray(c,float)
        self.N=np.asarray(counts,int)
        self.V=np.asarray(V,float)
        g,m=c.shape
        assert g==len(counts) and V.shape==(g,m+1) and V.min()>=-1.e-10 and np.max(abs(V[:,-1]))<1.e-11
        self.D=V[:,:-1]-V[:,1:]
        self.k=(c>0).sum(1)
        assert np.array_equal(c>0,np.arange(m)<self.k[:,None])
        assert np.max(abs(self.D[c==0]),initial=0.)<1.e-10
        self.full=full
        r=np.zeros_like(c,float)
        self.units=[]
        for j,t in enumerate(self.k):
            blocks=[(0,t,V[j,0],c[j].sum())] if full else pava(self.D[j,:t],c[j,:t])
            for a,b,s,u in blocks:
                assert s>=-1.e-9
                r[j,a:b]=np.sqrt(max(0.,s/u))
            for a in range(t):
                if full and a:continue
                for b in ([t] if full else range(a+1,t+1)):
                    self.units.append((j,a,b,V[j,a]-V[j,b],c[j,a:b].sum()))
        self.steps=r
        self.minbill=float(c.sum())
        self.maxbill=float(self.N@c.sum(1))
        self.upper=self.N[:,None]
        self.end=np.minimum(np.arange(m),self.k[:,None]-1)
        self.ids=np.arange(g)[:,None]
        self.tuple=tuple(np.array(x) for x in zip(*self.units))
    def price(self,n):
        return float(np.sum(self.c*n))
    def continuous(self,budget):
        assert budget>=self.minbill-1.e-8
        x=self.steps
        if budget>=self.maxbill-1.e-10:
            return np.broadcast_to(self.upper,x.shape).astype(float),0.
        pos=x[x>0]
        if not len(pos):return np.ones_like(x),0.
        lo,hi=0.,self.N.max()/pos.min()+1.
        if self.price(np.clip(x*hi,1.,self.upper))<=budget:
            return np.clip(x*hi,1.,self.upper)[self.ids,self.end],0.
        for _ in range(64):
            v=.5*(lo+hi)
            if self.price(np.minimum(np.maximum(1.,x*v),self.upper))<=budget:lo=v
            else:hi=v
        n=np.maximum(1.,np.minimum(lo*x,self.upper))[self.ids,self.end]
        assert self.price(n)<=budget+1.e-7
        return n,1./lo**2 if lo else float('inf')
    def integer(self,budget,continuous=None):
        # Start with a feasible floor. A whole prefix of each plateau may need to
        # be incremented in one go. Feasible heuristic, not asserted integer optimal.
        if continuous is None:continuous=self.continuous(budget)[0]
        n=np.floor(continuous+1.e-11).astype(np.int64)
        money=budget-self.price(n)
        i,a,b,s,c=self.tuple
        while money>=self.c[self.c>0].min()-1.e-9:
            u=n[i,a]
            ok=(c<=money+1.e-9)&(u<self.N[i])&(n[i,b-1]==u)&((a==0)|(u<n[i,a-1]))&(s>0)
            if not ok.any():break
            score=np.where(ok,s/(u*(u+1.)*c),-1.)
            z=int(np.argmax(score))
            n[i[z],a[z]:b[z]]+=1
            money-=c[z]
        n=n[self.ids,self.end]
        assert np.min(n)>=1 and np.max(n-self.upper)<=0 and np.max(np.diff(n,axis=1),initial=0)<=0
        assert self.price(n)<=budget+1.e-7
        if self.full:assert np.all(n==n[:,:1])
        return n

def certificate(V,c,N,budget):
    """Full-only continuous optimum vs nested tangent test at its shadow price."""
    a=Planner(N,c,V,True)
    b=Planner(N,c,V,False)
    x,lam=a.continuous(budget)
    y,lam2=b.continuous(budget)
    # Positive gap in a tangent direction. Away from nonunique shadow prices
    # the iff statement tests the full optimum against all nested allocations.
    C=c.cumsum(1)
    B=C[:,-1:]
    u=x[:,0]
    pre=(V[:,0:1]-V[:,1:])/x**2-lam*C
    tail=lam*(B-C)-V[:,1:]/x**2
    xp=np.where((x<N[:,None]-1.e-7)&(C>0),pre,0.)
    xm=np.where((x>1.+1.e-7)&(B>C+1.e-8),tail,0.)
    interior=np.any((u>1.+1.e-7)&(u<N-1.e-7))
    gap=max(0.,xp.max(),xm.max())
    ref=risk(V,x,N)
    trial=risk(V,y,N)
    return ref,trial,gap,bool(interior),x,y,lam

def validate():
    rng=np.random.default_rng(45861)
    exact=0;lower=0;certs=0;positive=0
    dmax=0.
    for rep in range(100):
        n=int(rng.integers(2,7))
        g=rng.normal(size=(n,5))
        b=rng.normal(size=(n,4,5))
        b[:,0]=0
        b[:,-1]=g
        v=scatter_cov(g,b)
        samples=np.sort(rng.integers(1,n+1,3))[::-1]
        perm=np.array(list(itertools.permutations(range(n))))
        obs=sum((b[:,i+1]-b[:,i])[perm[:,:h]].mean(1) for i,h in enumerate(samples))
        assert np.max(abs(obs.mean(0)-g.mean(0)))<1.e-12
        mse=np.mean(np.sum((obs-g.mean(0))**2,1))
        val=risk(v[None,:],samples[None,:],np.array([n]))
        dmax=max(dmax,abs(mse-val))
        assert abs(mse-val)<1.e-10
        exact+=len(obs)
    for r in range(900):
        g=2 if r<200 else 5
        k=3 if r<200 else 7
        N=rng.integers(2,6,g)
        V=np.c_[np.exp(rng.normal(size=(g,k))),np.zeros(g)]
        c=rng.uniform(.4,2.,size=(g,k))
        if r%3==0:V[:,1:k]=V[:,:1]*rng.uniform(1.5,2.5,size=(g,k-1))
        B=rng.uniform(c.sum()+1.e-6,N@c.sum(1)-1.e-6)
        ref,val,gap,free,x,y,lam=certificate(V,c,N,B)
        a=Planner(N,c,V)
        feasible=a.integer(B,y)
        assert val<=(1.e-9+min(ref,risk(V,feasible,N)))
        if free and abs(val-ref)>1.e-12:
            assert gap>1.e-12
        if free and gap>1.e-6:assert val<ref-1.e-12
        if free:certs+=1;positive+=int(gap>1.e-6)
        if r<200:
            orders=[list(itertools.combinations_with_replacement(range(1,n+1),3)) for n in N]
            rows=np.array(list(itertools.product(*orders)))[:,:,::-1]
            rows=rows[np.sum(rows*c,(1,2))<=B]
            bound=((V[:,:-1]-V[:,1:])/rows).sum((1,2))-(V[:,0]/N).sum()
            assert bound.min()>=val-1.e-8 and bound.min()<=risk(V,feasible,N)+1.e-8
            lower+=len(rows)
    return dict(seed=45861,permutations=exact,scatter_error=dmax,systems=900,integer_feasible_checked=lower,
              unique_price_cases=certs,strict_reversals=positive)
if __name__=='__main__':
    info=validate()
    print(info)
    write_json('causal/catalog/checks.json',info)
