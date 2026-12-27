"""Exact minimum quadratic risk at fixed sampling law, with only target-position constraints.
Controls are chosen before outcomes. Simulated random-effects assumptions enter risk only.
"""
import numpy as np, math, argparse
from itertools import product
from balance_opt import laplace,ROOT as PRIOR
from balance_flow import DEST
from effects_measure import laws,W,Segments,flops,UNIT,M
from utils import write_json,read_json,write_table,table,hash_of
ROOT=DEST/'relaxed'
class Law:
    def __init__(self,p,t,last,mu,lam):
        # Consecutive states of a root ordered by increasing retained length.
        # last flags a full observation. mu is the target probability on each root.
        self.p,self.t,self.last=p,t,last
        self.mu=mu
        self.lam=lam
        assert min(p)>0 and abs(p.sum()-1)<1.e-11
        assert min(mu)>0 and abs(mu.sum()-1.)<1.e-11
        assert sum(last)==len(mu) and last[-1]
        self.first=np.r_[True,last[:-1]]
        self.start=np.flatnonzero(self.first)
        self.ends=np.flatnonzero(last)
        self.group=np.cumsum(self.first)-1
        self.prev=u=np.where(self.first,0,np.roll(t,1))
        self.width=t-u
        assert self.width.min()>0
        self.k=np.arange(len(p))-self.start[self.group]
        self.maxstep=self.k.max()
        self.rows=[np.flatnonzero(self.k==v) for v in range(self.maxstep+1)]
        self.r=t/(t+lam)
        v=p.copy()
        for ix in self.rows[1:][::-1]:v[ix-1]+=v[ix]
        self.prob_ge=v
        self.edge=v*u*t/((t-u)*lam)
        self.target=np.zeros_like(p)
        self.target[last]=mu
    def chain(self,v):
        h=self.edge*(v-np.roll(v,1))
        return h-np.roll(h,-1)
    def factor(self,diag):
        # Simultaneous Thomas elimination in all prefix chains.
        e=self.edge
        b=diag+e+np.roll(e,-1)
        for ix in self.rows[1:]:b[ix]-=e[ix]**2/b[ix-1]
        assert b.min()>0.
        def solve(rhs):
            z=rhs.copy()
            for ix in self.rows[1:]:z[ix]+=z[ix-1]*e[ix]/b[ix-1]
            x=z/b
            for ix in self.rows[1:][::-1]:x[ix-1]+=x[ix]*e[ix]/b[ix-1]
            return x
        return solve
    def solve(self,n,d,k=20):
        """d is the squared error radius of the historical center. inf enforces sum(w)=1."""
        p,r=self.p,self.r
        raw=p*r
        if d==0:
            sol=self.factor(raw)
            v=sol(self.target)
            err=np.max(abs(raw*v+self.chain(v)-self.target))
            assert err<1.e-9
            return v,self.target@v,err,0
        assert n>=1 and d>0. and not (n==1 and math.isinf(d))
        a=1./d
        t,h=laplace(n,r+a/n,k)
        X=np.exp(-(r[:,None]+a/n)*t)
        B=p@X
        J=X@(h*B**(n-1))
        base=h@B**n
        assert abs(1-n*(raw@J)-a*base)<1.e-10
        G=n*raw*J
        rhs=self.target-G
        # The diagonal ridge is a p_i r_i J_i. K below includes the masses.
        if n==1:
            def K(v):return np.zeros_like(p)
        else:
            w=h*B**(n-2)
            def K(v):return (n-1)*raw*(X@(w*((v*raw)@X)))
        ridge=a*raw*J
        diag=K(np.ones_like(p))+ridge
        assert np.max(abs(diag-raw*(1.-r*J)))<1.e-12
        sol=self.factor(diag)
        v=sol(rhs)
        # Determine the constant by summing the equations, avoiding slow iterations near d=inf.
        center=raw*J
        goal=base if a else 0.
        for j in range(200):
            v+=(goal-center@v)/center.sum()
            res=rhs-diag*v+K(v)-self.chain(v)
            err=np.max(abs(res))
            if err<4.e-13:break
            v+=sol(res)
        if err>1.e-10:raise ArithmeticError((n,d,k,err))
        ans=n*base+v@rhs
        if a:assert abs(self.target@v-ans)<1.e-8
        return v,ans,err,j+1
    def fields(self,v):
        return (self.t*v-self.prev*np.roll(v,1))/self.width
    def weights(self,v,ix,n,d):
        # Cumulative means v are indexed by endpoint. Output n-scaled coefficients by position.
        r=self.r[ix]
        z=(n-np.sum(r*v[ix],axis=1))/(1./d+r.sum(1)) if d>0 else np.zeros(len(ix))
        mass=r*(v[ix]+z[:,None])
        fields=self.fields(v)
        slopes=np.zeros((len(ix),n,self.maxstep+1))
        for j in range(self.maxstep+1):
            pos=self.start[self.group[ix]]+j
            live=pos<=ix
            slopes[:,:,j][live]=(fields[pos[live]]-v[ix][live])/self.lam+(mass/self.t[ix])[live]
        return slopes,mass,z

def population(d):
    for tag,w,pi,c in laws(d):
        # Collapse only identical lengths and endpoints before constructing the graph.
        a=np.zeros((W*M+1,M));np.add.at(a,d.L,(d.targ*w)[:,None]*pi)
        bins=np.bincount(d.L,d.targ,minlength=W*M+1)
        l,j=np.where(a>0.)
        t=np.minimum(l,(j+1)*W)
        p=a[l,j];p/=p.sum()
        mu=bins[bins>0];mu/=mu.sum()
        assert np.array_equal(l[t==l],np.flatnonzero(bins))
        yield tag,p,t,t==l,mu,p@(flops(t)/UNIT)

def independent(rng,law,n,d):
    # Enumerate all endpoints of all batches. Solve a separate primal least-squares problem.
    ix=np.array(list(product(range(len(law.p)),repeat=n)))
    npairs=len(ix)
    P=np.prod(law.p[ix],axis=1)
    v,opt,err,it=law.solve(n,d)
    w,mass,shift=law.weights(v,ix,n,d)
    t=law.t[ix];u=law.t[law.last]
    # Aggregate each observed interval at every position sharing its coefficients.
    ac=np.zeros_like(law.p)
    prob=np.zeros_like(mass)
    s=np.zeros_like(mass)
    for j in range(law.maxstep+1):
        pos=law.start[law.group[ix]]+j
        live=pos<=ix
        c=w[:,:,j]
        assert np.all(c[~live]==0.)
        loc=pos[live]
        area=law.width[loc]
        np.add.at(ac,loc,(P[:,None]*c/n)[live])
        prob[live]+=area*c[live]
        s[live]+=area*c[live]**2
    assert np.max(abs(prob-mass))<1.e-10
    target=law.mu[law.group]/u[law.group]
    residual=np.max(abs(ac-target))
    assert residual<1.e-10
    risk=P@((mass**2+law.lam*s).sum(1))/n
    offset=(mass.sum(1)-n)
    if np.isfinite(d):risk+=d/n*(P@offset**2)
    else:assert np.max(abs(offset))<1.e-10
    # Explicit primal blocks, arbitrary feasible perturbations after symmetrization not required.
    # For every ordered batch, a different coefficient is allowed for every sampled position.
    starts=np.r_[0,u.cumsum()[:-1]]
    constraints=int(u.sum())+(npairs if np.isinf(d) else 0)
    q=np.zeros((constraints,constraints));target=np.r_[np.repeat(law.mu/u,u),np.ones(constraints-int(u.sum()))]
    for j,ids in enumerate(ix):
        dim=law.t[ids].sum()
        L=np.zeros((constraints,dim))
        A=np.eye(dim)*law.lam
        top=0
        for i in ids:
            h=law.t[i]
            A[top:top+h,top:top+h]+=1.
            o=starts[law.group[i]]
            L[o+np.arange(h),top+np.arange(h)]=P[j]/n
            top+=h
        if np.isinf(d):L[len(target)-npairs+j]=1./n
        else:A+=d
        q+=n/P[j]*L@np.linalg.solve(A,L.T)
    alt=target@np.linalg.lstsq(q,target,rcond=1.e-12)[0]
    # With finite d the linear term integrates to a constant, since E[sum W]=n.
    if np.isfinite(d):alt-=d*n
    miss=max(abs(risk-opt),abs(alt-opt),err,residual)
    assert miss<2.e-7,(d,n,opt,risk,alt,miss)
    return dict(n=n,d=str(d),tuples=len(ix),columns=constraints,steps=it,dual=opt,primal=risk,direct=alt,maxerr=miss)
def test():
    rng=np.random.default_rng(893641)
    rows=[]
    for trial in range(5):
        p=rng.uniform(.3,1.,4);p/=p.sum()
        t=np.array([1,3,2,5])
        mu=rng.uniform(.2,1.,2);mu/=mu.sum()
        L=Law(p,t,np.array([False,True,False,True]),mu,float(rng.uniform(.6,6.)))
        for n in (1,2,3,4):
            last=0.
            for d in (0.,.04,.6,2.,10.,np.inf):
                if n==1 and np.isinf(d):continue
                r=independent(rng,L,n,d)
                assert r['dual']>=last-1.e-10
                last=r['dual']
                rows.append(dict(trial=trial,**r))
    print(len(rows),max(r['maxerr'] for r in rows),sum(r['tuples'] for r in rows))
    write_table(ROOT/'tiny.csv',rows)
def run():
    tr=Segments('train')
    rows=[];back={}
    priors=table(PRIOR/'results.csv')
    stored={(v['policy'],int(v['lam']),int(v['n'])):float(v['token']) for v in priors}
    difference=0.
    for tag,p,t,last,mu,c in population(tr):
        for lam in (512,1024):
            L=Law(p,t,last,mu,lam)
            for n in (1,2,3,4,5,6,7,8,12,16,32):
                limit=np.inf
                initial=None
                if n>1:limit=stored[tag,lam,n]
                previous=0.
                for d in (0.,.01,.1,.3,1.,3.,10.,100.,np.inf):
                    if n==1 and np.isinf(d):continue
                    v,R,err,it=L.solve(n,d)
                    if d==0:initial=R*c
                    extra=0.
                    if n in (2,4,8) and d in (0.,.1,1.,np.inf):
                        v1,R1,*_=L.solve(n,d,k=32)
                        extra=abs(R-R1)*c
                        difference=max(difference,extra)
                    assert previous<=R+1.e-8
                    assert c*R<=limit+1.e-7,(tag,n,d,R*c,limit)
                    previous=R
                    if n in (1,2,4,8,16) and lam==512 and d in (0.,.1,1.,np.inf):
                        back[f'{tag}_{n}_{d}']=v
                    rows.append(dict(arm=tag,lam=lam,n=n,d=str(d),price=c,states=len(p),product=c*R,
                        min_product=initial,fixed_conditional=limit if np.isfinite(limit) else None,
                        gap=1-c*R/limit if np.isfinite(limit) else None,err=err,quad=extra,iterations=it))
            print(tag,lam,len(p),len(rows),difference,flush=True)
    assert difference<1.e-8
    candidates=[]
    for v in rows:
        if v['arm']!='effects_'+str(v['lam']):continue
        union=[z for z in rows if z['arm'] not in ('effects_512','effects_1024') and all(z[k]==v[k] for k in ('lam','n','d'))]
        a=min(union,key=lambda z:z['product'])
        known=next(z['min_product'] for z in union if z['arm']=='effects_full_'+str(v['lam']))
        candidates.append(dict(**v,best=a['arm'],value=a['product'],improvement=1.-v['product']/a['product'],
                            full_oracle=known,vs_known=1.-v['product']/known))
    write_table(ROOT/'all.csv',rows)
    write_table(ROOT/'front.csv',candidates)
    with (ROOT/'potentials.npz').open('xb') as f:np.savez_compressed(f,**back)
    check=table(ROOT/'tiny.csv')
    write_json(ROOT/'summary.json',dict(checks=len(check),seed=893641,tuples=sum(int(z['tuples']) for z in check),
               max_tiny=max(float(z['maxerr']) for z in check),n=len(rows),maxerr=max(z['err'] for z in rows),
               max_quad=difference,source=hash_of(__file__)))
if __name__=='__main__':
    ROOT.mkdir(exist_ok=True,parents=True)
    p=argparse.ArgumentParser()
    p.add_argument('stage',choices=('test','run'))
    globals()[p.parse_args().stage]()
