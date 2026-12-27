"""Near-full hard budget risk. Rigorous rational enclosures for examples with many sign changes.
Only the zero-mean residual, uncorrelated two-stage special case is needed for these examples.
"""
import math
from fractions import Fraction as F
from decimal import Decimal,localcontext
from finite import binary
from utils import write_table,write_json
import numpy as np

def ceil(a,b):return -(-a//b)
def floorceil(frac,unit):
    return (frac.numerator*unit//frac.denominator,ceil(frac.numerator*unit,frac.denominator))
def power(q,n,unit):
    # Integer interval arithmetic, no rounded float enters the certification.
    a,b=floorceil(q,unit)
    u=v=unit
    while n:
        if n&1:u,v=u*a//unit,ceil(v*b,unit)
        n//=2
        a,b=a*a//unit,ceil(b*b,unit)
    return u,v
def bound(n,L,a,u,r,lam,K=240,places=96):
    """Enclose n*(MSE relative to full - 1) by summing outcome counts k<=K.
    N=n+floor((u+(L-a)*k)/L) for K_N=k is forced by remaining space in [0,L-1].
    """
    assert 0<=u<L and n>=1 and 0<a<L and 0<=lam<n
    eps=F(lam)/n
    q=1-eps
    scale=10**places
    p0,p1=power(q,n,scale)
    upto=(L*n+u)//a
    lo=hi=0
    for k in range(min(K,upto)+1):
        j,left=divmod(u+(L-a)*k,L)
        m=n+j
        coeff=math.comb(m,k)*eps**k*q**(j-k+int(left>=a))
        R=n*((1-r)/m+r*(m-k)/(m*m*q*q))
        e,f=floorceil(coeff*R,scale)
        lo+=e;hi+=f
    rem=math.comb(upto,K+1)*eps**(K+1)/q**2 if K<upto else F(0)
    A=n*(F(lo*p0,scale**2)-1)
    B=n*(F(hi*p1,scale**2)+rem-1)
    assert A<=B
    return A,B,n*rem
def nice(fr):
    with localcontext() as c:
        c.prec=24
        return str(Decimal(fr.numerator)/Decimal(fr.denominator))
def limit(L,a,u,r,lam):
    # Exact limiting form for the 3-cycle, positive Poisson summation otherwise.
    if (L,a,u,r)==(3,2,1,F(1,3)):
        return 2/(3*math.sqrt(3))*math.exp(-1.5*lam)*math.sin(math.sqrt(3)*lam/2)
    p=math.exp(-lam)
    value=0.
    for k in range(200):
        value+=p*((u+(L-a)*k)//L)
        p*=float(lam)/(k+1)
    return float(r)*float(lam)-value

def rows():
    checks=0
    for L in range(2,8):
        for a in range(1,L):
            for n in [4,5]:
                for left in range(L):
                    for lam in [F(3,5),F(3,2)]:
                        r=F(2,5)
                        q=1-lam/n
                        A,D,*_=binary(n*L+left,a,L,q)
                        exact=n*(n*((1-r)*A+r*D)-1)
                        lo,hi,rem=bound(n,L,a,left,r,lam,48,48)
                        assert lo<=exact<=hi and (hi-lo)<F(1,10**30)
                        checks+=1
    print('rational checks',checks,flush=True)
    out=[]
    verified=[]
    for L,a,u,r in [(3,2,1,F(1,3)),(10,3,0,F(2,5)),(10,3,3,F(4,5))]:
        if L==3:
            lambdas=[F(i) for i in [1,4,5,6,9,13,17]]
            sizes=[10**k for k in [2,3,4,5,6,8,12,18]]
        else:
            lambdas=[F(i,10) for i in [1,2,5,10,20,30,50,70]]
            sizes=[20,100,1000,10000,100000]
        for n in sizes:
            signs=[]
            for lam in lambdas:
                lo,hi,rem=bound(n,L,a,u,r,lam,K=240 if L==3 else 220,places=96)
                # Store outward rational endpoints; cap digit count without changing sign.
                unit=10**52
                lo=F(floorceil(lo,unit)[0],unit)
                hi=F(floorceil(hi,unit)[1],unit)
                val=limit(L,a,u,r,float(lam))
                assert hi-lo<F(1,10**28)
                sign=1 if lo>0 else (-1 if hi<0 else 0)
                if lam in [1,5,9,13,17]:signs.append(sign)
                if L==3 and n in [100000,10**18]:
                    print('sample',n,lam,sign,nice(lo),nice(hi),val,flush=True)
                out.append(dict(L=L,a=a,slack=u,r=str(r),n=n,lambda_=float(lam),q=str(1-lam/n),
                         sign=sign,scaled_lo=nice(lo),scaled_hi=nice(hi),width=nice(hi-lo),
                         lower_rat=str(lo),upper_rat=str(hi),scaled_tail_bound=nice(rem),poisson=val,
                         rel_change=nice((lo+hi)/(2*n))))
            if L==3:verified.append((n,signs))
    assert verified[-1][1]==[1,-1,1,-1,1]
    write_table('rare_enclosures.csv',out)
    write_json('rare_checks.json',dict(rational=checks,points=len(out),signs_at=[1,5,9,13,17],
                                    signs=verified,precision=96))
    grid=[]
    for L,a,u,r in [(3,2,1,F(1,3)),(10,3,0,F(2,5)),(10,3,3,F(4,5)),(10,3,0,F(4,5)),(10,3,3,F(2,5))]:
        for l in np.linspace(0,18,721):
            raw=limit(L,a,u,r,l)
            grid.append(dict(L=L,a=a,u=u,r=str(r),lambda_=l,scaled=raw,linear=(float(r)-(L-a)/L)*l))
    write_table('poisson.csv',grid)
if __name__=='__main__':rows()
