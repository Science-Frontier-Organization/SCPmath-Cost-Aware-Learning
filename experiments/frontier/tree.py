"""Cost x variance on a forest of observable histories with monotone continuation.

r[v] = unconditional target mass of v times E[||G-B||^2 | v] (B=0 at a root).
c[v] = same mass times one MORE stage's expected cost. Positive in this implementation.
Arrays follow topological order. Each leaf decision still has a final stage to pay.
This is an oracle solver for known moments, not a claim of access to hidden outcomes.
"""
from math import sqrt
import numpy as np
from allocation import full,joint
from utils import write_json,write_table,OUT

class Forest:
    def __init__(self,parent,rootmass,r,c,mean2,floor):
        self.par=np.array(parent,int)
        self.root=np.where(self.par<0)[0]
        self.nonroot=np.where(self.par>=0)[0]
        n=len(parent)
        assert np.all(self.par<np.arange(n))
        self.kids=[[] for i in parent]
        self.owner=np.arange(n)
        self.p=np.zeros(n)
        self.p[self.root]=rootmass
        self.m=float(mean2)
        self.c=np.array(c,float)
        self.R=np.array(r,float)
        self.D=self.R.copy()
        self.K=np.broadcast_to(1./np.asarray(floor,float),(n,)).copy()
        assert self.m>=0 and (self.c>0).all() and np.all(self.R>=0)
        assert np.all(self.K>1) and np.all(np.isfinite(self.K))
        assert np.isclose(self.p.sum(),1) and min(rootmass)>0
        assert (np.sqrt(self.R*self.p).sum())**2 > self.m
        for v in self.nonroot:
            u=self.par[v]
            self.kids[u].append(v)
            self.owner[v]=self.owner[u]
            self.D[u]-=self.R[v]
        self.L=self.c.copy()
        for v in self.nonroot[::-1]:self.L[self.par[v]]+=self.L[v]
    def price(self,t):
        cost=self.c@t
        variance=self.D@(1./t)-self.m
        return cost,variance,cost*variance
    def root_only(self):
        j=self.root
        p=self.p[j]
        w,_,lam,F=full(p,self.m,self.R[j]/p,self.L[j]/p,np.zeros(len(j)))
        t=np.zeros(len(self.par))
        t[j]=w
        t=t[self.owner]
        margin=lam*self.L*t*t-self.R
        return t,lam,F,margin[self.nonroot]
    def inverse(self,lam,all_nodes=False):
        # Minimize sum D*x + b/x over x_parent <= x_child <= K*x_parent, x=1/t.
        # A subtree's derivative is its own plus derivatives of children clamped
        # at lower or upper walls. f'_u(y) may have no zero on (0,infinity).
        b=(lam*self.c+self.m*self.p).tolist()
        D=self.D.tolist()
        K=self.K.tolist()
        kids=self.kids
        def slope(v,x):
            y=D[v]-b[v]/(x*x)
            for u in kids[v]:
                h=slope(u,x)
                if h>0:
                    y+=h
                else:
                    g=slope(u,x*K[u])
                    if g<0:y+=K[u]*g
            return y
        x=np.zeros(len(D))
        seq=range(len(D)) if all_nodes else self.root
        for v in seq:
            if self.par[v]<0:
                lo=0.
                hi=1.
                while slope(v,hi)<0:hi*=2
            else:
                lo=float(x[self.par[v]])
                hi=lo*K[v]
                if slope(v,lo)>=0:x[v]=lo;continue
                if slope(v,hi)<=0:x[v]=hi;continue
            for _ in range(52):
                mid=(lo+hi)*.5
                if slope(v,mid)<0:lo=mid
                else:hi=mid
            x[v]=(lo+hi)*.5
        return x if all_nodes else x[self.root]
    def solve(self):
        lo=0.
        hi=1.
        def mass(lam):return self.p[self.root]@(1/self.inverse(lam))
        while mass(hi)>1:hi*=2
        for _ in range(56):
            mid=(lo+hi)/2
            if mass(mid)>1:lo=mid
            else:hi=mid
        lam=(lo+hi)/2
        t=1/self.inverse(lam,True)
        assert abs(self.p@t-1)<1.e-8
        c,v,f=self.price(t)
        assert abs(v-lam*c)<1e-8*max(v,1)
        return t,lam,f
    def audit(self,t,lam,Y):
        # Columns of Y are admissible alternative flows. Nonnegative regret terms.
        c0,v0,r0=self.price(t)
        cost,var,reg=self.price(Y)
        slack=cost*((self.D-(lam*self.c+self.m*self.p)*t*t)@(1/Y))
        root=cost*self.m*(self.p@((t[:,None]-Y)**2/Y))
        shape=cost*lam*(self.c@((t[:,None]-Y*(c0/cost))**2/Y))
        scale=np.maximum(reg,1.)
        assert np.min((reg-r0)/scale)>-2.e-9
        assert np.min(slack/scale)>-2.e-9
        return np.max(abs(reg-r0-slack-root-shape)/scale)

def links(parent,prob):
    pr=np.array(prob).copy()
    for v in range(len(parent)-1,-1,-1):
        if parent[v]>=0:pr[parent[v]]+=pr[v]
    return pr

def simulate(rng,i):
    # Two roots, then successive binary observations with three paid stages.
    par=np.array([-1,-1,0,0,1,1,2,2,3,3,4,4,5,5])
    leaves=np.repeat(np.arange(6,14),2)
    history=np.stack([par[par[leaves]],par[leaves],leaves],1)
    p=rng.dirichlet(np.ones(16)*2)
    final=rng.normal(size=(16,4))
    T=np.exp(rng.normal(size=(16,3)))
    A=rng.normal(size=(4,4))
    Q=A.T@A
    def norm(x):return np.sum((x@Q)*x,axis=-1)
    mass=np.bincount(history.ravel(),np.repeat(p,3),minlength=14)
    # Mix optimal, poor and ordinary predictors. Some histories have negative D.
    B=np.zeros((14,4))
    if i%5:
        for v in range(2,14):
            ids=(history==v).any(1)
            B[v]=p[ids]@final[ids]/mass[v]+rng.normal(size=4)*rng.uniform(0,.2 if i%3 else 1.8)
    if i%5==0:
        final=np.tile(np.array([[.7,0.,1.2,.4],[-.7,0.,-1.2,-.4]]),(8,1))
        T[:]=[10,1,1]
    if i%5==1:
        T[:,2]*=12
    d=norm(final[:,None,:]-B[history])
    r=np.bincount(history.ravel(),(d*p[:,None]).ravel(),minlength=14)
    c=np.bincount(history.ravel(),(T*p[:,None]).ravel(),minlength=14)
    floor=rng.uniform(.08,.52,14)
    forest=Forest(par,mass[:2],r,c,norm(p@final),floor)
    t0,lam0,w0,margin=forest.root_only()
    t,lam,f=forest.solve()
    assert (max(margin)>1.e-8)==(w0-f>1.e-10) or abs(f-w0)<1.e-9
    if max(margin)<0:assert np.allclose(t0,t)
    def exact(tt):
        # Enumerate all possible times of stopping along every potential path.
        a=tt[history]
        q=a/a[:,:1]
        stop=q-np.column_stack([q[:,1:],np.zeros(len(q))])
        increments=np.diff(np.concatenate([B[history],final[:,None,:]],axis=1),axis=1)
        Z=np.cumsum(increments/a[:,:,None],axis=1)
        post=p[:,None]*a[:,:1]*stop
        assert abs(post.sum()-1)<1.e-9
        assert np.allclose((stop[:,:,None]*Z).sum(1)*a[:,:1],final)
        est=np.sum(post[:,:,None]*Z,axis=(0,1))
        assert np.linalg.norm(est-p@final)<1.e-9
        direct=np.sum(post*norm(Z-est))
        paid=np.sum(post*np.cumsum(T,axis=1))
        cost,var,k=forest.price(tt)
        return max(abs(cost-paid)/paid,abs(direct-var)/var)
    Y=np.exp(rng.normal(size=(14,512)))
    Y[:2]/=mass[:2]@Y[:2]
    for v in range(2,14):Y[v]=Y[par[v]]*rng.uniform(floor[v],1,Y.shape[1])
    Y[:,0]=t0
    Y[:,1]=t
    regret=forest.audit(t,lam,Y)
    err=max(exact(Y[:,j]) for j in range(6))
    assert err<1.e-9 and regret<1.e-9
    # Check uniform-baseline witness or impossibility independently.
    u=np.ones(14)
    cost,var,base=forest.price(u)
    margin0=(var/cost)*forest.L[2:]-r[2:]
    Y[:2]=1
    for v in range(2,14):Y[v]=Y[par[v]]*rng.uniform(floor[v],1,Y.shape[1])
    if max(margin0)>1.e-9:
        v=np.argmax(margin0)+2
        s=forest.L[v]/cost
        R=forest.R[v]/var
        q=(1+max(floor[v],R*(1-s)/(s*(1-R))))/2
        u[v]=q
        for j in range(v+1,len(u)):u[j]=u[par[j]]
        assert forest.price(u)[2]<base
        assert exact(u)<1.e-9
    else:assert forest.price(Y)[2].min()>=base-1.e-8
    return dict(case=i,negative_coeff=int(np.sum(forest.D<0)),moment_error=err,regret_check=regret,
            uniform_margin=max(margin0),proposal_margin=max(margin),uniform=base,full=w0,
            joint=f,save_additional=1-f/w0,root_flows='|'.join(map(str,t[:2])),
            conditional_q='|'.join(map(str,t[2:]/t[par[2:]])))

def pairs(rng):
    n=5
    p=rng.dirichlet(np.ones(n))
    s=np.exp(rng.normal(size=n))
    c=np.exp(rng.normal(size=n))
    a=np.exp(rng.normal(size=n))
    d=s*rng.uniform(.0,1.25,n)
    m=(p@np.sqrt(s))**2*rng.uniform(0,.98)
    floor=rng.uniform(.1,.6)
    tree=Forest([-1]*n+list(range(n)),p,np.r_[p*s,p*d],np.r_[p*a,p*c],m,floor)
    t,lam,f=tree.solve()
    w,q,L,F=joint(p,m,s,a,c,d,floor)
    return max(abs(lam/L-1),abs(f/F-1),np.max(abs(t/np.r_[w,w*q]-1)))

def main():
    seed=153379
    rng=np.random.default_rng(seed)
    out=[simulate(rng,i) for i in range(240)]
    error=max(pairs(rng) for _ in range(72))
    assert error<1e-8
    sm=dict(seed=seed,cases=len(out),direct_checks=6*len(out),
        direct_error=max(r['moment_error'] for r in out),regret_error=max(r['regret_check'] for r in out),
        total_perturbations=512*len(out),negative_D=sum(r['negative_coeff']>0 for r in out),
        uniform_win=sum(r['uniform_margin']>1.e-8 for r in out),extra_win=sum(r['proposal_margin']>1.e-8 for r in out),
        two_stage=72,solver_disagreement=error)
    print(sm)
    write_table('tree_cases.csv',out)
    write_json('tree_checks.json',sm)
if __name__=='__main__':main()
