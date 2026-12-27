"""Optimal signed conditional calibration of an IID fixed-size batch.
The dual is a graph Laplacian with complete elliptic graph. No answer information.
"""
from balance_flow import DEST,records
from causal_data import Segments
from utils import write_json,write_table,table
from itertools import product
from functools import lru_cache
import numpy as np,math
ROOT=DEST/'optimal'
@lru_cache(None)
def rule(k):
    return np.polynomial.legendre.leggauss(k)
def laplace(n,r,k=32):
    # Integral for 1/(r_1+...+r_n). Positive quadrature over doubling intervals.
    lower=n*r.min()
    z,w=rule(k)
    a,b=0.,1./(n*r.max())
    t=[];h=[]
    while True:
        t.append((a+b)*.5+((b-a)*.5)*z)
        h.append(w*((b-a)*.5))
        if lower*b>50.:break
        a,b=b,2.*b
    return np.concatenate(t),np.concatenate(h)
def solution(p,M,r,n,k=32):
    """n*w_i = r_i (v_i+(n-sum_j r_j v_j)/sum_j r_j).
    The necessary conditonal constraint is E[n*w_i|i]=M_i.
    """
    assert n>=2 and np.min(r)>0 and np.min(p)>0
    assert abs(p.sum()-1.)<1.e-11 and abs(M@p-1.)<1.e-11
    t,h=laplace(n,r,k)
    X=np.exp(-r[:,None]*t)
    B=p@X
    g=n*r*(X@(h*B**(n-1)))
    base=n*(h@B**n)
    w=h*B**(n-2)
    def apply(v):
        return (n-1)*r*(X@(w*((v*p*r)@X)))
    den=apply(np.ones(len(M)))
    b=M-g
    # Remove the one-dimensional null space after every iterate.
    v=b/den
    for it in range(512):
        v=v-(p@v)
        e=b-den*v+apply(v)
        if np.max(abs(e))<3.e-12:break
        v+=e/den
    err=max(abs(e))
    assert err<1.e-10 and abs(p@g-1.)<1.e-11
    val=base+(p*b)@v
    # An independent definition of the graph diagonal via the inverse-square moment.
    alt=r-r*r*(X@(h*(B**(n-1))))
    assert np.max(abs(alt-den))<1.e-11
    raw=p@(M**2/r)
    tau=p@(M-1.)**2
    assert raw+tau/((n-1)*(p@r))<=val+1.e-9
    assert val<=raw+tau*(p@(1./r))/(n-1)+1.e-8
    return v,val,err,it+1
def weights(r,v):
    n=r.shape[-1]
    return r*(v+(n-(r*v).sum(axis=-1,keepdims=True))/r.sum(axis=-1,keepdims=True))/n
def tiny():
    rng=np.random.default_rng(934520)
    tests=[]
    for d,n in product(range(2,6),range(2,6)):
        for _ in range(5):
            p=rng.dirichlet(np.ones(d))
            m=np.exp(rng.normal(size=d))
            m/=p@m
            r=np.exp(rng.normal(size=d))
            v,val,er,num=solution(p,m,r,n)
            ids=np.array(list(product(range(d),repeat=n)))
            prob=p[ids].prod(1)
            w=weights(r[ids],v[ids])
            check=np.bincount(ids.ravel(),(w*prob[:,None]).ravel())/p
            a=n*prob@(w*w/r[ids]).sum(1)
            assert np.max(abs(w.sum(1)-1))<1.e-11 and np.max(abs(check-m))<1.e-9
            assert abs(a-val)<1.e-9
            # Every alternate calibrated linear estimator is quadratically further by exactly its distance.
            s=m[ids]-1.
            u=(1.+s-(s.sum(1,keepdims=True)-s)/(n-1))/n
            b=n*prob@(u*u/r[ids]).sum(1)
            dist=n*prob@((u-w)**2/r[ids]).sum(1)
            assert abs(a+dist-b)<1.e-9
            tests.append(dict(d=d,n=n,support=d**n,error=float(max(abs(a-val),abs(a+dist-b),np.max(abs(check-m)))),iterations=num))
    return dict(seed=934520,n=len(tests),tuples=sum(t['support'] for t in tests),maxerr=max(t['error'] for t in tests))
def main():
    ROOT.mkdir(exist_ok=True,parents=True)
    data=[]
    check=tiny()
    print('validation',check,flush=True)
    d=Segments('train')
    ref=table(DEST/'pairs'/'work.csv')
    models=[512,1024]
    for f,p,m,L,C,V in records(d):
        p=p/p.sum();m=m/(m@p)
        tau=p@((m-1.)**2)
        for lam in models:
            S=1.+lam*V/m**2
            a=1.+lam/L
            assert np.min(S-a)>-1.e-7
            raw=p@(m*m*S)
            fee=p@C
            for n in (2,3,4,5,6,7,8,12,16,32):
                q=dict(policy=f,lam=lam,n=n,limit=fee*raw,bill=fee,tau=tau)
                for kind,s in [('scalar',S),('token',a)]:
                    r=1./s
                    v,val,err,it=solution(p,m,r,n)
                    b=v
                    if n in (2,4,8):
                        v1,t1,e1,it1=solution(p,m,r,n,40)
                        assert abs(t1-val)<1.e-9 and abs(v1-v).max()<1.e-7
                    q[kind]=fee*(raw+val-p@(s*m*m))
                    q[kind+'_err']=err
                    q[kind+'_iter']=it
                    q[kind+'_lower']=fee*(raw+tau/(n-1)/(p@r))
                    q[kind+'_simple']=fee*(raw+tau/(n-1)*(p@s))
                    if lam==512 and n in (2,3,4,5,6,7,8):
                        path=ROOT/f'{f}_{n}_{kind}.npz'
                        if not path.exists():
                            with path.open('xb') as out:np.savez_compressed(out,p=p,m=m,r=r,v=b,t=L)
                assert q['token']<=q['scalar']+1.e-7
                a0=[z for z in ref if z['split']=='train' and z['method']==f and int(z['lam'])==lam]
                slope=(float(a0[0]['positive'])-float(a0[0]['limit']))*(int(a0[0]['n'])-1)
                q['positive']=raw*fee+slope/(n-1)
                assert q['positive']+1.e-8>=q['scalar']
                data.append(q)
            print(f,lam,'done',flush=True)
    comp=[]
    for v in data:
        lam,n=v['lam'],v['n']
        if v['policy']!=f'effects_{lam}':continue
        pool=[x for x in data if x['lam']==lam and x['n']==n and x['policy'] not in ('effects_512','effects_1024')]
        oracle=next(x for x in pool if x['policy']==f'effects_full_{lam}')['limit']
        for key in ('positive','token','scalar','token_lower','scalar_lower'):
            other=min(pool,key=lambda z:z['token'])
            bestpos=min(pool,key=lambda z:z['positive'])
            comp.append(dict(lam=lam,n=n,form=key,product=v[key],limit=v['limit'],full_oracle=oracle,
                    optimal_menu=other['policy'],menu=other['token'],positive_menu=bestpos['policy'],positive=bestpos['positive'],
                    vs_positive=1-v[key]/bestpos['positive'],vs_signed=1-v[key]/other['token'],vs_known=1.-v[key]/oracle))
        if n<=8:print(lam,n,[round(v[t],5) for t in ('token_lower','token','scalar','positive')],round(other['token'],5),round(bestpos['positive'],5),round(oracle,5))
    write_table(ROOT/'results.csv',data)
    write_table(ROOT/'front.csv',comp)
    write_json(ROOT/'validation.json',check)
if __name__=='__main__':main()
