"""Independent integer, exact-rational and differentiable renewal checks for the proofs."""
import math,itertools
from fractions import Fraction as F
from functools import lru_cache
import numpy as np
from utils import pava,write_json,write_table,ratio

@lru_cache(None)
def binary(M,a,L,q):
    """Exact law of stopped count N and long count J, by terminal slack."""
    assert isinstance(q,F) and 0<q<=1 and M>=L>a
    b=L-a
    A=D=second=mass=share=slack0=slack1=F(0)
    for n in range(M//L,M//a+1):
        for j in range(max(0,(M-L-a*n)//b+1),min(n,(M-a*n)//b)+1):
            left=M-a*n-b*j
            assert 0<=left<L
            prob=math.comb(n,j)*q**j*(1-q)**(n-j)*(1 if left<a else q)
            u=F(j,n)
            mass+=prob
            A+=prob/n
            D+=prob*u/n/q**2
            second+=prob*u*u
            share+=prob*u
            slack0+=prob*left/n
            slack1+=prob*left*u/n/q**2
    assert mass==1 and share==q
    assert A<=F(1,M//L)<=D
    assert A*M==a+b*q+slack0
    assert D*M==(a+b*q)/q+b*(second-q*q)/q**2+slack1
    return A,D,second-q*q,slack0,slack1

def lattice(M,a,L):
    n=M//L
    pairs=[((M-(L-a)*m)//a,m) for m in range(1,n+1)]
    cutoff=max((F(m*(k-n),n*(k-m)) for k,m in pairs if k>n),default=F(0))
    return n,pairs,cutoff

def exact_checks():
    cases=0
    limits=[]
    for L in range(2,10):
        for a in range(1,L):
            for M in range(3*L+1,7*L+1):
                n,pairs,t=lattice(M,a,L)
                for r in [F(i,10) for i in range(11)]+[t]:
                    best=min(n*((1-r)/k+r/m) for k,m in pairs)
                    assert (best<1)==(r<t)
                for q in [F(1,4),F(1,2),F(4,5),F(19,20)]:
                    A,D,*_=binary(M,a,L,q)
                    cutoff=(F(1,n)-A)/(D-A)
                    if M%L==0:
                        assert cutoff<=F(L-a,L)
                        assert t<=F(L-a,L)
                    if M%L>=a:assert t==1
                    cases+=1
                limits.append(dict(M=M,a=a,L=L,n=n,slack=M%L,integer_threshold=float(t)))
    write_table('integer_limits.csv',limits)
    return cases

def stopped_dp(M,law):
    # Dual-number convolution: each new branch carries P, E(sum), E||sum||² and first derivatives.
    # law entries (base probability, full cost, prefix cost, full vector, predicted vector, eligibility).
    d=len(law[0][3])
    step=[]
    for p,X,x,g,b,A in law:
        h=1. if A else 0.
        s=np.array([p,*(p*g),p*(g@g)])
        t=np.array([-h*p,*(-h*p*b),h*p*(g@g-2*g@b)])
        step.append((X,s,t))
        if A:step.append((x,s*0,np.array([p,*(p*b),p*(b@b)])))
    init=np.zeros((2,d+2))
    init[0,0]=1
    old={0:init}
    total=np.zeros_like(init)
    for count in range(M+1):
        nxt={}
        for cost,(a,da) in old.items():
            for c,r,u in step:
                if cost+c>M:
                    assert count>0
                    f=np.array([1]+[1/count]*d+[1/count**2])
                    total[0]+=a*r[0]*f
                    total[1]+=(da*r[0]+a*u[0])*f
                else:
                    key=cost+c
                    if key not in nxt:nxt[key]=np.zeros_like(init)
                    def plus(a,r):
                        z=a*r[0]+a[0]*r
                        z[0]=a[0]*r[0]
                        z[-1]+=2*(a[1:-1]@r[1:-1])
                        return z
                    nxt[key][0]+=plus(a,r)
                    nxt[key][1]+=plus(da,r)+plus(a,u)
        old=nxt
        if not old:break
    mu=sum(p*g for p,X,x,g,b,A in law)
    assert np.allclose(total[0,:-1],[1,*mu],atol=1e-11)
    assert abs(total[1,:-1]).max()<1e-10
    return total[0,-1]-mu@mu,total[1,-1]

def derivative(M,law):
    # Closed form of (11), separately from the recursion over marked sums.
    base=np.zeros(M+1)
    for p,X,x,g,b,A in law:base[X]+=p
    pair=np.zeros_like(base)
    for p,X,_,g,*_ in law:
        for w,Y,_,f,*_ in law:
            pair[X+Y]+=p*w*np.dot(g-f,g-f)/2
    h=np.full(M+1,.5)
    k=np.zeros(M+1)
    carry=base.copy()
    v=pair.copy()
    for m in range(1,M+1):
        f=1/((m+1)*(m+2))
        h-=np.cumsum(carry)[::-1]*f
        k+=m*f*np.cumsum(v)[::-1]
        carry=np.convolve(carry,base)[:M+1]
        v=np.convolve(v,base)[:M+1]
    ans=0.
    for p,X,x,g,b,A in law:
        if not A:continue
        first=sum(w*(np.dot(g-b,g-b)*h[X+Y]-np.dot(b-f,b-f)*(h[X+Y]-h[x+Y]))
                  for w,Y,_,f,*_ in law)
        ans+=p*(first-(k[x]-k[X]))
    return h@pair,ans

def derivative_checks():
    rg=np.random.default_rng(501392)
    rows=[]
    for trial in range(90):
        n=rg.integers(2,7)
        c=rg.integers(2,7,size=n)
        w=rg.dirichlet(np.ones(n))
        M=int(max(c)*3+1+rg.integers(7))
        law=[(p,int(X),int(rg.integers(1,X)),rg.standard_normal(3),rg.standard_normal(3),rg.random()>.3) for X,p in zip(c,w)]
        base,dp=stopped_dp(M,law)
        val,d=derivative(M,law)
        raw=np.sum([p*(g@g) for p,_,_,g,*_ in law])-np.linalg.norm(sum(p*g for p,_,_,g,*_ in law))**2
        mean_cost=w@c
        assert raw*mean_cost/(M+2*max(c))-1e-10<=val<=raw*mean_cost/(M-3*max(c))+1e-10
        rows.append(dict(test=trial,M=M,dp=dp,formula=d,abs_error=abs(dp-d),base_error=abs(base-val)))
    for M in range(31,53):
        for r in [.4,.8]:
            law=[]
            for i,j in itertools.product([-1,1],repeat=2):
                b=np.sqrt(1-r)*i
                g=np.array([b+np.sqrt(r)*j])
                law.append((.25,10,3,g,np.array([b]),True))
            n=M//10
            target=r/n if M%10<3 else ((n+2)*r-n-1)/(n*(n+1))
            val,d=derivative(M,law)
            assert abs(d-target)<1e-10
    err=max(max(v['abs_error'],v['base_error']) for v in rows)
    assert err<1e-10
    write_table('derivative_checks.csv',rows)
    return err

def mlmc_checks():
    rng=np.random.default_rng(541)
    for i in range(1000):
        J=int(rng.integers(2,14))
        c=rng.uniform(.1,12,size=J)
        v=np.exp(rng.normal(size=J))
        groups=pava(v,c)
        val=sum(np.sqrt(b*d) for _,_,b,d in groups)**2
        ref=c.sum()*v.sum()
        assert (val<ref-1e-9)==any(v[k:].sum()/v.sum()<c[k:].sum()/c.sum()-1e-12 for k in range(1,J))
        n=np.zeros(J)
        for left,right,V,C in groups:n[left:right]=np.sqrt(V/C)
        assert np.diff(n).max()<1e-12 and abs((n@c)*(v@(1/n))-val)<1e-8
        # Enumerate every contiguous grouping for small systems.
        if J<=7:
            vs,cs=np.cumsum(np.r_[0,v]),np.cumsum(np.r_[0,c])
            best=ref
            for mask in range(1<<(J-1)):
                idx=[0]+[j for j in range(1,J) if mask>>(j-1)&1]+[J]
                a,b=np.diff(vs[idx]),np.diff(cs[idx])
                if np.all(np.diff(a/b)<=1e-11):best=min(best,np.sqrt(a*b).sum()**2)
            assert abs(best-val)<1e-8
    return 1000

def illustrations():
    rows=[]
    for M in [40,43,49,80,83,200,203,400,403]:
        n,pairs,t=lattice(M,3,10)
        for q in [F(i,100) for i in [20,35,50,60,70,80,90,95,98,99,100]]:
            A,D,h,s0,s1=binary(M,3,10,q)
            for r in [F(2,5),F(4,5)]:
                asymp=ratio(q,F(7,10),r)
                penalty=7*r*h/q**2+(1-r)*s0+r*s1
                exact=n*((1-r)*A+r*D)
                assert M*exact/n==10*asymp+penalty
                best,k,m=min((n*((1-r)/k+r/m),k,m) for k,m in pairs)
                rows.append(dict(M=M,a=3,L=10,n=n,q=float(q),r=float(r),exact=float(exact),asymptotic=float(asymp),
                         quota_ratio=float(best),quota_k=k,quota_m=m,integer_threshold=float(t),
                         randomized_threshold=float((F(1,n)-A)/(D-A)) if D>A else '',
                         extra_random=float(7*r*h/q**2),extra_slack=float((1-r)*s0+r*s1),
                         exact_fraction=str(exact)))
    write_table('hard_budget.csv',rows)
    for row in rows:
        if row['M'] in [40,43] and row['q'] in [.5,.99]:
            print(*(row[k] for k in ['M','q','r','exact','asymptotic','quota_ratio','quota_k','quota_m']))

if __name__=='__main__':
    counts=exact_checks()
    e=derivative_checks()
    m=mlmc_checks()
    illustrations()
    info=dict(exact_rational=counts,arbitrary_laws=90,deterministic_derivatives=44,max_derivative_or_risk_error=e,convex_pooling=m)
    print(info)
    write_json('finite_checks.json',info)
