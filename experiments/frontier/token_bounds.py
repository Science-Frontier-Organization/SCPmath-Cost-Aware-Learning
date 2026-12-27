"""Global lower bounds and feasible plans over all IID root proposals and endpoint lotteries.
The weights are arbitrary functions of the whole batch of ex ante observation plans.
"""
import numpy as np,math
from token_calibration import Law,Segments,ROOT as BASE,W,flops,UNIT
from utils import write_table,write_json,read_json,hash_of,table
DEST=BASE/'global'

class Problem:
    def __init__(self,L,p,lam,kind):
        self.L=L;self.p=p
        self.kind=kind;self.lam=lam
        t=np.minimum(L[:,None],np.arange(1,int(np.ceil(max(L)/W))+1)*W)
        if kind=='full':t=L[:,None]
        prev=np.zeros_like(t);prev[:,1:]=t[:,:-1]
        self.t=t;self.prev=prev;self.live=t>prev
        self.last=self.live&(t==L[:,None])
        self.c=(flops(t)-flops(prev))/UNIT
        self.F=flops(t)/UNIT
        self.r=t/(t+lam)
        self.max_r=self.r.max()
        self.k=1+np.arange(t.shape[1])
        self.c1=self.c[:,0]
        assert abs(p.sum()-1.)<1.e-10 and min(p)>0. and self.c1.min()>0.
    def D(self,rho):
        lam,L=self.lam,self.L
        b=1.+rho
        S=b+lam/L
        den=lam+b*self.t
        v=(lam*S[:,None]**2)*(self.t-self.prev)/(den*(lam+b*self.prev))
        assert np.max(abs(v.sum(1)-S))<1.e-9
        return v
    def optimal_relaxation(self,rho):
        # The first root carries an extra shadow charge rho. Pool its nonmonotone successors.
        d=self.D(rho)
        s=np.cumsum(d,axis=1)
        def root(gamma):return np.sqrt(np.max(s/(rho+gamma*self.F),1))
        lo=0.;hi=1.
        while self.p@root(hi)>1:hi*=2
        for _ in range(60):
            g=(lo+hi)/2
            if self.p@root(g)>1:lo=g
            else:hi=g
        ga=hi
        u=root(ga)
        w=np.minimum(u[:,None],np.sqrt(d/(ga*np.where(self.live,self.c,1.))))
        w[:,0]=u
        z=self.p[:,None]*w
        cost=np.sum(self.c*z)
        var=np.sum(self.p[:,None]*d/np.where(self.live,w,1.))-rho
        assert np.all(w[:,1:]<=w[:,:-1]+1.e-10)
        assert abs(z[:,0].sum()-1.)<1.e-8 and abs(var-ga*cost)<1.e-7
        # Dual certificate against all root masses and ex ante endpoint probabilities.
        alt=ga*self.c*w*w
        alt[:,0]+=rho*u*u
        h=np.cumsum(d-alt,axis=1)
        assert np.max(abs(h[:,-1]))<1.e-8 and h.max()<1.e-8
        return z,ga,cost,var*cost
    def rule(self,z):
        q=z-np.c_[z[:,1:],np.zeros(len(z))]
        assert q.min()>-1.e-10 and np.all(q[self.last]>0.)
        # Discard zero-probability endpoints only; a record can always finish.
        live=q>1.e-16
        p=q[live];p=p/p.sum()
        law=Law(p,self.t[live],self.last[live],self.p,self.lam)
        return law,p@self.F[live]
    def upper(self,n,d,rho):
        z,g,c,lb=self.optimal_relaxation(rho)
        law,fee=self.rule(z)
        _,value,error,it=law.solve(n,d)
        assert abs(fee-c)<1.e-9
        bar=law.r@law.p
        if d!=0.:
            sharp=1./(1./d+(n-1)*bar)
            assert value*c>=self.optimal_relaxation(sharp)[3]-1.e-7
        return dict(rho=rho,work=fee,upper=value*fee,bar_r=bar,solve_error=error,iterations=it,
                states=len(law.p))
    def certify(self,n,d,up):
        # Iterate the root-distance certificate, rounding lower values down a small margin.
        if d==0:return [(0.,self.optimal_relaxation(0.)[3],self.max_r)]
        rmax=self.max_r
        log=[]
        for _ in range(32):
            rho=1./(1./d+(n-1)*rmax)
            z,g,C,H=self.optimal_relaxation(rho)
            log.append((rho,H,rmax))
            assert up+1.e-7>=H
            if n==1:break
            gap=max(up-H,0.)+1.e-9
            # J(P)-H >= rho*C(P)*chi^2(z0 || P_root).
            # E_root c1 <= C(P). C(P) >= E_{z0} c1 - sqrt(gap*max(c1)/rho).
            cmin=max(self.c1.min(),z[:,0]@self.c1-np.sqrt(gap*self.c1.max()/rho))
            radius=np.sqrt(gap/(rho*cmin))
            r=self.r[:,-1]
            top=z[:,0]@r+.5*np.ptp(r)*radius
            new=min(rmax,top+1.e-10)
            if rmax-new<1.e-10:break
            rmax=new
        return log
    def bounds(self,n,d,tight=True):
        rho=0. if d==0. else 1./(1./d+(n-1)*self.max_r)
        multipliers=[1.] if rho==0 or n==1 else ([0.,.6,1.,1.15,1.25,1.4,1.55,1.75,2.,2.5] if tight else [1.,1.4,2.])
        trials=[self.upper(n,d,rho*f) for f in multipliers]
        best=min(trials,key=lambda r:r['upper'])
        levels=self.certify(n,d,best['upper'])
        lower=levels[-1][1]
        return dict(**best,lb0=levels[0][1],lower=lower,
                opt_gap=1.-lower/best['upper'],rho_bound=levels[-1][0],
                r_bound=levels[-1][2],cycles=len(levels)),trials

def test():
    rng=np.random.default_rng(6945001)
    worst=0.;viol=0.;total=0;applied=0
    for _ in range(35):
        L=np.sort(rng.choice(np.arange(12,399),size=4,replace=False))
        p=rng.dirichlet(np.full(4,2.))
        lam=rng.uniform(6,987)
        d=rng.choice([0.,.04,4.,np.inf])
        n=int(rng.integers(2,9))
        for kind in ['full','stop']:
            problem=Problem(L,p,lam,kind)
            b,_=problem.bounds(n,d,tight=False)
            # Check arbitrary rival laws, including perturbations around the best examined solution.
            a=problem.optimal_relaxation(b['rho'])[0]
            for j in range(12):
                u=rng.dirichlet(np.ones(4))
                w=u[:,None]*np.cumprod(np.c_[np.ones(4),rng.random((4,problem.t.shape[1]-1))],axis=1)
                z=w*problem.live
                if j%2==0:z=a+.07*(z-a)
                rule,c=problem.rule(z)
                _,val,*_=rule.solve(n,d)
                if val*c<b['upper']:applied+=1
                worst=max(worst,b['lower']-val*c)
                actual=0. if d==0 else 1./(1./d+(n-1)*rule.p@rule.r)
                # Verify the moment relaxation without assuming an optimal proposal.
                diff=problem.D(actual)
                var=np.sum(diff*problem.p[:,None]**2/np.where(problem.live,z,1.))-actual
                viol=max(viol,var-val)
                total+=1
    print(total,applied,worst,viol)
    assert max(worst,viol)<1.e-8
    write_json(DEST/'tests.json',dict(seed=6945001,cases=total,improved_examples=applied,
                                     max_global_violation=worst,max_moment_violation=viol))
def run():
    d=Segments('train')
    p=np.bincount(d.L,d.targ)
    L=np.flatnonzero(p);p=p[L];p/=p.sum()
    rows=[];front=[];alltry=[]
    for lam in [512,1024]:
        variants=[Problem(L,p,lam,f) for f in ('full','stop')]
        for D in (np.inf,1.,.1,0.):
            for n in [1,2,3,4,5,6,7,8,12,16,32]:
                if n==1 and not np.isfinite(D):continue
                meta=dict(lam=lam,n=n,d=str(D))
                x=[]
                for problem in variants:
                    b,t=problem.bounds(n,D)
                    rows.append(dict(**meta,kind=problem.kind,**b))
                    alltry.extend(dict(**meta,kind=problem.kind,**a) for a in t)
                    x.append(b)
                first,second=x
                # This class permits no stopping as a special case.
                lower=1.-min(first['upper'],second['upper'])/first['lower']
                upper=1.-second['lower']/first['upper']
                gain=1.-second['upper']/first['upper']
                assert upper>-1.e-7 and upper>=lower-1.e-7
                ref=variants[0].optimal_relaxation(0.)[-1]
                front.append(dict(**meta,lb_full=first['lower'],ub_full=first['upper'],
                    lb_stop=second['lower'],ub_stop=second['upper'],
                    guarantee=lower,possible=upper,constructive=gain,vs_free_center=1-second['upper']/ref,
                    full_known=ref))
                print(lam,str(D),n,np.round([first['lower'],first['upper'],second['lower'],second['upper'],
                       100*lower,100*upper,100*gain],5),flush=True)
    write_table(DEST/'bounds.csv',rows)
    write_table(DEST/'front.csv',front)
    write_table(DEST/'trial_laws.csv',alltry)
    write_json(DEST/'run.json',dict(cases=len(front),candidates=len(alltry),source=hash_of(__file__),
                                   solve=hash_of('token_calibration.py'),test=hash_of(DEST/'tests.json')))
if __name__=='__main__':
    DEST.mkdir(exist_ok=True,parents=True)
    import argparse
    a=argparse.ArgumentParser();a.add_argument('task',choices=['test','run'])
    globals()[a.parse_args().task]()
