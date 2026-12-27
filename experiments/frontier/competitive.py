"""Distributionally robust relative cost vs the variance-informed complete oracle.
The adversary may choose heteroscedasticity in a box and the worst residual fraction.
No model fitting and no probabilistic confidence interpretation for the box.
"""
import itertools,math
import numpy as np
from synthetic import P,A,params,DELTA,BUDGET,PROFILES,normed
from utils import write_table,write_json

def internal(a,c,d):
    d=np.broadcast_to(np.asarray(d,float),np.shape(a))
    assert np.all(d>=0)
    L=a+c
    eligible=d<c/L
    q=np.ones(len(d))
    q[eligible]=np.sqrt((a*d)[eligible]/(c*(1-d))[eligible])
    b=np.ones(len(d))
    i=eligible
    b[i]=(np.sqrt(a[i]*(1-d[i]))+np.sqrt(c[i]*d[i]))**2/L[i]
    assert (b>0).all() and b.max()<=1+1.e-12
    return b,q
def design(A,max_iter=18000,tol=2.e-9):
    # A[s,i]>=0 is b_i z_{s,i}^2. Dual concave maximization by active mass exchange.
    assert np.all(A>=0.) and np.all(np.sum(A,axis=0)>0.)
    lam=np.ones(len(A))/len(A)
    for it in range(max_iter):
        v=lam@A
        r=np.sqrt(v)
        y=r/r.sum()
        loss=A@(1/y)
        t=int(np.argmax(loss))
        dv=float(r.sum()**2)
        ub=float(loss[t])
        if ub-dv<=tol:break
        u=int(np.argmin(np.where(lam>0,loss,np.inf)))
        assert t!=u
        a=lam[u]
        der=A[t]-A[u]
        # Transfer mass from the lowest active derivative to the worst scenario.
        bar=v+a*der
        if np.min(bar)>0. and der@(1/np.sqrt(bar))>=0:
            step=a
        else:
            lo,hi=0.,a
            for _ in range(46):
                mid=.5*(lo+hi)
                if der@(1/np.sqrt(np.maximum(v+mid*der,1.e-300)))>0:lo=mid
                else:hi=mid
            step=.5*(lo+hi)
        lam[t]+=step
        lam[u]-=step
    assert np.all(lam>=0.) and abs(lam.sum()-1)<1.e-10
    assert -1.e-10<ub-dv<max(1.e-7,tol*2),(ub,dv,it)
    return y,lam,ub,dv,it
def vertices(c,scale=1.,v0=None):
    if v0 is None:v0=np.ones(len(P))
    cv=P*np.sqrt((c+A)*v0)
    if scale==1.:return (cv/cv.sum())[None,:]
    assert scale>1.
    # variances in [v0/scale, scale*v0], so the unnormalised z ratios reach scale
    # after common rescaling. Uniform lower and upper points are redundant.
    z=cv*np.asarray(list(itertools.product([1.,scale],repeat=len(cv))))[1:-1]
    return z/z.sum(1)[:,None]
def fixed_counts(y,q,a,c,budget):
    u=y/(a+c*q)
    k=budget*u
    m=q*k
    if m.min()<1:
        k=(budget-(a+c).sum())*u;m=q*k
        k=np.floor(k).astype('i8')+1;m=np.floor(m).astype('i8')+1
    else:k=np.floor(k).astype('i8');m=np.floor(m).astype('i8')
    assert (k>=m).all() and m.min()>=1 and a@k+c@m<=budget+1.e-8
    return k,m

def solve(c,d,scale):
    z=vertices(c,scale)
    b,q=internal(A,c,d)
    y,lam,ub,lb,it=design(b*z*z)
    return dict(b=b,q=q,y=y,lam=lam,ub=ub,lb=lb,it=it,z=z)
def critical(c,d):
    # A conservative bracket. A value of 65 means no crossing was sought beyond 64.
    b=internal(A,c,d)[0]
    if b.min()>1.-1.e-10:return 1.,1.
    if b.sum()<1.:return 65.,65.
    lo,hi=1.,64.
    if solve(c,d,hi)['ub']<1:return 64.,65.
    for _ in range(26):
        mid=.5*(lo+hi)
        z=solve(c,d,mid)
        if z['ub']<1.:lo=mid
        elif z['lb']>=1.:hi=mid
        else:break
    return lo,hi

def check():
    rng=np.random.default_rng(220512)
    gap=0.;err=0.
    for _ in range(256):
        n=int(rng.integers(2,10))
        a=rng.uniform(.05,4,n)
        c=rng.uniform(.05,4,n)
        d=rng.uniform(.001,1.5,n)
        b,q=internal(a,c,d)
        assert np.allclose((1-d+d/q)*(a+c*q)/(a+c),b)
        z=rng.dirichlet(np.ones(n),int(rng.integers(1,24)))
        y,lam,u,l,t=design(b*z*z)
        gap=max(gap,u-l)
        for x in rng.dirichlet(np.ones(n),7):
            assert (z*z*b@(1/x)).max()>=l-1.e-9
        zz=rng.dirichlet(np.ones(len(z)),6)@z
        assert (zz*zz*b@(1/y)).max()<=u+1.e-8
        ex=design(b*np.eye(n),tol=1.e-9)
        err=max(err,abs(ex[2]-b.sum()))
    assert err<1.e-7
    return dict(seed=220512,checks=256,maxgap=gap,simplex_error=err)
def main():
    res=check()
    print(res)
    cases=[];threshold=[];vectors=[]
    for tag in 'ABCD':
        C=params(tag,'G','G',.8)[0]
        L=A+C
        for d in DELTA:
            lo,hi=critical(C,d)
            b,q=internal(A,C,d)
            rec=dict(cost=tag,upper_delta=d,critical_lo=lo,critical_hi=hi,
                     unrestricted=b.sum(),exact_homo=(P@np.sqrt(L*b))**2/(P@np.sqrt(L))**2)
            threshold.append(rec)
            print(tag,d,np.round([lo,hi,b.sum(),1-rec['exact_homo']],5),flush=True)
            for g in (1.,1.05,1.1,1.2,1.25,1.5,2.,4.,8.,16.,64.):
                r=solve(C,d,g)
                z,y=r['z'],r['y']
                if g==1.:assert abs(r['ub']-rec['exact_homo'])<1.e-9
                row=dict(cost=tag,upper_delta=d,scale=g,continuous_worst=r['ub'],dual=r['lb'],gap=r['ub']-r['lb'],
                         upper_saving=1-r['lb'],feasible_saving=1-r['ub'],iterations=r['it'])
                for cut in (0,1,2,3,4,5,10,20):
                    target=BUDGET*(1-cut/100)
                    k,m=fixed_counts(y,q,A,C,target)
                    worst=np.max(z*z@((1./L)*((1-d)/k+d/m)))*BUDGET
                    row[f'risk_{cut}']=worst
                    row[f'charge_{cut}']=float(A@k+C@m)
                    assert worst>=r['lb']/(1-cut/100)-1.e-8
                cases.append(row)
                vectors.append(dict(cost=tag,upper_delta=d,scale=g,**{s:'|'.join(map(str,r[s])) for s in ['q','b','y','lam']}))
    write_table('synth/robust_competition.csv',cases)
    write_table('synth/robust_designs.csv',vectors)
    write_table('synth/robust_thresholds.csv',threshold)
    write_json('synth/robust_checks.json',res)
if __name__=='__main__':main()
