"""Fixed finite-law second order risk, and weighted predictor optimization by cost-dependent pairs."""
import numpy as np
import math
from utils import write_table,write_json
from finite import stopped_dp

def lawpoly(p,c):
    return np.bincount(c,p,minlength=max(c)+1)
def H(p,c,M):
    # H[u]=E[1/(2+N_u)]. Positive convolutions avoid subtracting almost equal terms.
    a=lawpoly(p,c)
    tail=np.cumsum(a[::-1])[::-1][1:]
    assert np.isclose(tail[0],1)
    z=np.zeros(M+1)
    out=z.copy()
    z[0]=1
    for k in range(M//min(c)+1):
        out+=z/(k+2)
        z=np.convolve(z,a)[:M+1]
    return np.convolve(out,tail)[:M+1]
def risk_series(p,c,y,M):
    k=H(p,c,M)
    pair=np.zeros(2*max(c)+1)
    for j in range(len(c)):
        for i in range(len(c)):
            pair[c[i]+c[j]]+=p[i]*p[j]*np.sum((y[i]-y[j])**2)/2
    return np.convolve(pair,k)[:M+1]
def expansion(p,c,y):
    u=p@c
    W=np.sum((y-p@y)**2,axis=1)
    v=p@W
    d=math.gcd(*c)
    cov=p@((c-u)*W)
    return u,v,d,.5*(p@(c*(c-d)))*v+u*cov,cov
def second():
    tests=[]
    samples=[]
    rng=np.random.default_rng(974143)
    for i in range(16):
        if i<2:
            p=np.full(4,.25)
            c=np.array([1,1,4,4])
            y=np.array([[1.],[-1.],[0.],[0.]])*np.sqrt(2.)
            if i==1:y=y[::-1]
        else:
            p=rng.dirichlet(np.ones(6))
            c=rng.integers(1,7,6)*(2 if i%3==0 else 1)
            y=rng.normal(size=(6,3))
        mu,v,d,B,cov=expansion(p,c,y)
        T=risk_series(p,c,y,4096)
        k=int(c.max())*3+1
        law=[(w,x,int(x),a,np.zeros_like(a),False) for w,x,a in zip(p,c,y)]
        est=stopped_dp(k,law)[0]
        assert abs(est-T[k])<1.e-11
        for M in [64,128,256,512,1024,2048,2049,4095,4096]:
            corr=B+(M%d)*mu*v
            adjusted=mu*v/M+corr/M**2
            residual=(T[M]-mu*v/M)*M*M
            tests.append(dict(example=i,M=M,mean=mu,variance=v,span=d,cov_cost_energy=cov,
                    leading=mu*v,second=corr,recovered=residual,err=abs(corr-residual),
                    risk=T[M],relative_first=T[M]*M/(mu*v)-1,relative_second=T[M]/adjusted-1))
        samples.append(dict(p=p,X=c,Y=y))
        if i<2:print('fixed law',i,B,residual,T[4096],flush=True)
    assert max(abs(r['relative_second']) for r in tests if r['M']==4096)<1.e-4
    write_table('renewal/second.csv',tests)
    write_json('renewal/laws.json',samples)
def qlaw(p,t,x,y,G,q):
    # A random initial stratum G is observed, as is Y only when audited.
    n=len(y)
    prob=np.r_[p*q,p*(1-q)]
    c=np.r_[t,x]
    target=np.r_[y/q,y*0.]
    D=np.eye(1+max(G))[G]
    U=np.concatenate([D*(1-1/q),D])
    return prob,c,np.column_stack([target,U])
def kernel(p,c,y,M):
    d=y[:,None]-y[None,:]
    mass=np.outer(p,p)
    infinite=np.einsum('ijk,ijl,ij->kl',d,d,mass)*.5
    g=H(p,c,M)
    w=mass*g[M-c[:,None]-c[None,:]]
    stopped=np.einsum('ijk,ijl,ij->kl',d,d,w)*.5
    return infinite,stopped
def minimum(K):
    sol=np.r_[1.,-np.linalg.solve(K[1:,1:],K[1:,0])]
    return sol,sol@K@sol
def predict():
    records=[]
    rng=np.random.default_rng(441684)
    cases=[]
    for i in range(104):
        if i==0:
            p=np.array([.5,.5])
            t=np.array([2,8])
            x=np.array([1,1])
            y=np.array([0.,1.])
            G=np.array([0,0])
            q=.5
        else:
            p=rng.dirichlet(np.ones(9))
            t=rng.integers(3,10,9)
            G=np.repeat(np.arange(3),3)
            x=G+1
            y=rng.random(9)
            q=rng.uniform(.2,.95)
        a,c,f=qlaw(p,t,x,y,G,q)
        cases.append(dict(p=p,t=t,x=x,y=y,group=G,q=q))
        h=max(c)
        for M in ([25,26,30,32,35,40,50,100,204,401,800] if i==0 else [int(3*h+1),int(7*h),int(25*h+1)]):
            V,R=kernel(a,c,f,M)
            pop,_=minimum(V)
            tail,v=minimum(R)
            full=pop@R@pop
            bound=(5*h/(2*M-h))**2
            local=H(a,c,M)[M-c[:,None]-c[None,:]]
            refined=((local.max()-local.min())/(local.max()+local.min()))**2
            benefit=1-v/full
            expected=np.bincount(G,p*y)/np.bincount(G,p)
            assert abs(pop[1:]-expected).max()<1.e-8
            assert np.all(np.linalg.eigvalsh(V)>-1.e-9) and min(v,full)>0
            assert -1.e-10<=benefit<=min(refined,bound)+1.e-9
            if i<=2 and M<46:
                law=[(w,cost,cost,z[None],z[None],False) for w,cost,z in zip(a,c,f@tail)]
                direct=stopped_dp(M,law)[0]
                assert abs(direct-v)<1.e-10
            records.append(dict(case=i,M=M,h=h,population='|'.join(map(str,pop[1:])),
                      hard='|'.join(map(str,tail[1:])),max_shift=abs(pop-tail).max(),
                      usual_risk=full,optimal_risk=v,gain=benefit,upper=bound,kernel_bound=refined))
            if i==0 and M in (25,40,100):print('prediction',M,pop[1],tail[1],benefit,refined)
    print('max predictive gain',max(r['gain'] for r in records))
    write_table('renewal/predictors.csv',records)
    write_json('renewal/predictor_laws.json',cases)
def rare_associated():
    # Test the compound Poisson formula with informative early choices and biased predictors.
    # Each base type is accessible through an observable prefix category. The predictor
    # is constant within that category; residual variance and savings may be correlated.
    p=np.array([.25,.15,.2,.2,.2])
    y=np.array([.1,.6,.5,.95,.82])
    B=np.array([.7,.7,-.1,-.1,0.])
    A=np.array([1,1,1,1,0],bool)
    L=6
    saved=np.array([2,2,5,5,0])
    V=p@((y-p@y)**2)
    r=p@((y-B)**2*A)/V
    w=np.bincount(saved,p,minlength=L)
    results=[]
    for u in [0,2,5]:
        for lam in [.25,1.,2.,4.]:
            xi=np.zeros(L)
            xi[u]=1.
            t=math.exp(-lam)
            prob=t*xi
            for k in range(1,120):
                xi=sum(np.roll(xi,a)*w[a] for a in range(L))
                t*=lam/k
                prob+=t*xi
            assert np.isclose(prob.sum(),1.)
            pred=lam*(r-p@saved/L)+(prob@np.arange(L)-u)/L
            for n in (20,60,160,512,1024):
                e=lam/n
                costs=np.r_[L-saved,L+0*saved]
                pay=np.r_[e*p,(1-e)*p]
                vals=np.r_[np.where(A,B,y),y+e/(1-e)*A*(y-B)]
                M=n*L+u
                risk=risk_series(pay,costs,vals[:,None],M)[-1]
                stat=n*(n*risk/V-1.)
                results.append(dict(u=u,lambda_=lam,n=n,relative=n*risk/V-1.,
                               scaled=stat,limit=pred,abs_error=abs(stat-pred)))
            assert abs(stat-pred)<.2
    write_table('renewal/compound.csv',results)
    print('compound max error at n=1024',max(r['abs_error'] for r in results if r['n']==1024))
if __name__=='__main__':
    second()
    predict()
    rare_associated()
