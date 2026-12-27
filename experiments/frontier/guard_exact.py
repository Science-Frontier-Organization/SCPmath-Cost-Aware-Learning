"""Exact positive-cell allocation and a bounded counterexample. No fitted quantities.
Rational identities for deterministic versus randomized integer designs and same-risk savings.
"""
from fractions import Fraction as F
from itertools import combinations,product
from math import gcd,comb,isqrt
from functools import lru_cache
import sys,time
from utils import OUT,hash_of,write_json,write_table
DEST=OUT/'quality'/'guard_exact'

@lru_cache(None)
def partitions(n,d,least=1):
    if d==1:return ((n,),) if n>=least else ()
    return tuple((k,)+tail for k in range(least,n//d+1) for tail in partitions(n-k,d-1,k))
def ceilings(z):return (z.numerator+z.denominator-1)//z.denominator
def deterministic(N,m):
    n=sum(N);d=len(N);k=m-d+1
    values=sorted((F(a,j) for a in N for j in range(1,a+1)),reverse=True)
    optimum=values[k-1]
    assert sum(ceilings(q/optimum) for q in N)<=m
    assert sum(q//optimum+1 for q in N)>m
    return optimum
def global_dual(n,d,m):
    J=m-d+1
    # For fixed threshold R, can n observations support at least J terms >= R?
    def ok(t):
        return any(sum(max(1,ceilings(t*b)) for b in idx)<=n for idx in partitions(J,d,0))
    grid=sorted(set(F(a,j) for a in range(1,n-d+2) for j in range(1,min(a,J)+1)))
    lo=-1;hi=len(grid)
    while hi-lo>1:
        mid=(lo+hi)//2
        if ok(grid[mid]):lo=mid
        else:hi=mid
    assert lo>=0 and ok(grid[lo])
    return grid[lo]
def inverse(a,t):
    if t>=a:return F(1)
    i=a//t
    return F(2*i+1)-t*i*(i+1)/a
def mixed(N,m):
    n=sum(N)
    def price(r):return sum(inverse(a,r) for a in N)
    if n==m:r=F(1)
    else:
        grid=sorted(set(F(a,j) for a in N for j in range(1,a+1)))
        lo=0;hi=len(grid)-1
        while hi-lo>1:
            mid=(lo+hi)//2
            if price(grid[mid])>m:lo=mid
            else:hi=mid
        left=grid[lo];right=grid[hi]
        f=price(left);g=price(right)
        r=left+(right-left)*(f-m)/(f-g)
    x=[inverse(a,r) for a in N]
    assert sum(x)==m
    # One common shift achieves fractional counts using floor and ceiling on every coordinate.
    cuts={F(0),F(1)}
    sums=[F(0)]
    for a in x:
        sums.append(sums[-1]+a)
        cuts.add((-sums[-1])%1)
    cuts=sorted(cuts)
    exp=[F(0)]*len(N)
    for u,v in zip(cuts,cuts[1:]):
        s=(u+v)/2
        counts=[(b+s)//1-(a+s)//1 for a,b in zip(sums,sums[1:])]
        assert sum(counts)==m
        for j,y in enumerate(counts):
            assert 1<=y<=N[j]
            exp[j]+=(v-u)*N[j]/y
    assert max(exp)==r
    return r
def simple(N,m):
    n=sum(N);d=len(N);J=m-d+1
    val=[]
    for a in N:
        want=F(n-d+1,J)*(1-F(comb(n-d-a+1,J),comb(n-d+1,J)))
        got=sum(F(a*comb(a-1,j)*comb(n-d-a+1,J-1-j),comb(n-d,J-1)*(j+1))
               for j in range(J))
        assert want==got
        val.append(got)
    return max(val)
def integers():
    rec=[];compositions=total=0
    for n in range(2,19):
        for d in range(2,min(5,n)+1):
            for m in range(d,n+1):
                J=m-d+1
                best=F(0);second=F(0);alt=F(0)
                for N in partitions(n,d):
                    compositions+=1
                    q=deterministic(N,m)
                    w=mixed(N,m)
                    h=simple(N,m)
                    assert w<=q and w<=h<=F(n-d+1,J)
                    if n<=12:
                        # Enumerate every feasible allocation in these smaller systems.
                        scores=[]
                        for x in product(*(range(1,k+1) for k in N)):
                            if sum(x)==m:scores.append(max(F(a,b) for a,b in zip(N,x)))
                        total+=len(scores)
                        assert min(scores)==q
                    if q>best:best=q;witness=N
                    second=max(w,second);alt=max(alt,h)
                assert second==alt==F(n-d+1,J)
                assert best==global_dual(n,d,m)
                assert (best==F(n,J))==(gcd(n,J)>=d)
                assert best>=second
                rec.append(dict(n=n,d=d,m=m,counts=len(partitions(n,d)),worst=' '.join(map(str,witness)),
                       det=str(best*m/n),random=str(second*m/n),integer_bound=str(F(m,J)),
                       gcd=gcd(n,J),equal_bound=int(best==F(n,J)),mixed_better=int(second<best)))
    return rec,compositions,total
def polyclear(poly):
    p=list(poly)
    while p and p[-1]==0:p.pop()
    return p
def conditional(n,m,tie,k):
    if k==0:return F(0)
    if k==n:return F(1,m)
    if n==4 and m==3 and k==2:
        inv=tie/2+(1-tie)
    else:
        lo=max(1,m-(n-k));hi=min(k,m-1)
        assert lo==hi and lo>0
        inv=F(1,lo)
    return F(k,n)**2*inv
def pcoef(n,m,tie):
    # Coefficient of p times conditional residual variance when all remaining uncertainty is in cell 1.
    poly=[F(0)]*n
    for k in range(1,n+1):
        w=comb(n,k)*conditional(n,m,tie,k)
        for j in range(n-k+1):
            poly[k-1+j]+=w*(-1)**j*comb(n-k,j)
    return polyclear(poly)
def pval(p,x):return sum(a*x**i for i,a in enumerate(p))
def sqrt_interval(k,N=40):
    q=10**N
    s=isqrt(q*q*k)
    return F(s,q),F(s+1,q)
def flips():
    rows=[]
    B=31
    x=F(2,5)
    for n in range(1,B+1):
        for m in range(1,n+1):
            if n+9*m>B or (m<2 and n!=1):continue
            for tie in ([F(0),F(1,2),F(1)] if (n,m)==(4,3) else [F(1,2)]):
                p1=pcoef(n,m,tie);p0=pcoef(n,m,1-tie)
                z1=pval(p1,F(1,2));z0=pval(p0,F(1,2))
                risk=x/n+(1-x)*max(z1,z0)
                if m==2:
                    assert z1==z0==F(1,2)+F(1,2*n)-F(1,2**n)
                    assert risk>F(1,3)
                if n==4 and m==3:
                    if tie==F(1,2):
                        assert p1==p0==[F(1,4),F(3,8),-F(3,8),F(1,12)]
                        assert z1==z0==F(17,48) and risk==F(5,16)
                    else:assert max(z1,z0)==F(77,192) and risk==F(109,320)
                rows.append(dict(n=n,m=m,charge=n+9*m,tie=str(tie),v1=str(z1),v0=str(z0),
                     worst_p_half=str(risk),relative=float(risk),polynomial=' '.join(map(str,p1))))
    n=4;m=3
    # Exact derivative root p=(3-sqrt(3))/2. Verify in Q[sqrt(3)].
    def times(a,b):
        return (a[0]*b[0]+3*a[1]*b[1],a[0]*b[1]+a[1]*b[0])
    def polynomial(coeff,p):
        v=(F(0),F(0))
        for u in reversed(coeff):
            z=times(v,p);v=z[0]+u,z[1]
        return v
    p=(F(3,2),-F(1,2))
    co=pcoef(n,m,F(1,2))
    assert polynomial([i*co[i] for i in range(1,len(co))],p)==(0,0)
    assert polynomial(co,p)==(F(1,4),F(1,16))
    l,h=sqrt_interval(3)
    rho_hi=(20+3*h)/80
    rho_lo=(20+3*l)/80
    save_lo=1-F(31,10)*rho_hi
    save_hi=1-F(31,10)*rho_lo
    assert F(2,100)<save_lo<save_hi<F(3,100)
    return rows,dict(lower=str(save_lo),upper=str(save_hi),worst=float(rho_hi),saving=float(save_lo),
      thresholds=['1/5','13/29'],worst_p=float((3-l)/2),saving_at_half=float(1-F(31,10)*F(5,16)))
def main():
    start=time.perf_counter()
    rows,meta=flips();rp,c,k=integers()
    meta.update(grid=len(rp),compositions=c,splits=k,strict=sum(a['mixed_better'] for a in rp),
       ties=sum(a['equal_bound'] for a in rp),source=hash_of(__file__),seconds=time.perf_counter()-start)
    print(meta)
    write_table(DEST/'rounding.csv',rp)
    write_table(DEST/'flip.csv',rows)
    write_json(DEST/'summary.json',meta)
if __name__=='__main__':main()
