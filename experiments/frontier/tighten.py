"""Integer witnesses and rational brackets for a hard MSE-competitive allocation.
Only a continuous lower bound and feasible integer upper bound are claimed.
All reported signs of a witness are checked with exact rational inequalities.
"""
from fractions import Fraction as F
import itertools,math
import numpy as np
from competitive import internal,design,vertices
from synthetic import params,P,A,BUDGET,SHAPES
from utils import write_table,write_json
DIGITS=28
G=10**DIGITS
def lower_root(x):
    n=math.isqrt((x.numerator*G**2)//x.denominator)
    assert n*n*x.denominator<=x.numerator*G**2<(n+1)**2*x.denominator
    return F(n,G)
def upper_root(x):return lower_root(x)+F(1,G)

def costs(tag):
    p=[F(str(v)) for v in P]
    raw=[F(str(v)) for v in SHAPES[tag]]
    den=sum(x*y for x,y in zip(p,raw))
    c=[8*v/den for v in raw]
    return p,c
def exact(tag,d,g,k,m,lam):
    p,c=costs(tag)
    d,g=F(str(d)),F(str(g))
    K,M=map(list,([int(v) for v in k],[int(v) for v in m]))
    assert all(a>=b>=1 for a,b in zip(K,M))
    L=[x+2 for x in c]
    cash=sum(2*a+x*b for a,x,b in zip(K,c,M))
    # Include redundant all-high/all-low points in the feasibility check as well.
    corners=list(itertools.product([F(1),g],repeat=len(c)))
    tests=[corners[0]] if g==1 else corners[1:-1]
    assert len(lam)==len(tests)
    lower=[lower_root(v) for v in L]
    upper=[upper_root(v) for v in L]
    def denom(w,v):return sum(a*b*h for a,b,h in zip(p,w,v))**2
    risk=[u*u*((1-d)/a+d/b) for u,a,b in zip(p,K,M)]
    top=max(BUDGET*sum(u*v*v for u,v in zip(risk,w))/denom(w,lower) for w in corners)
    if top>1:
        # At a common scale the lower square-root approximation might round exact
        # equality outward. No weakened inequality is accepted.
        raise ArithmeticError((tag,d,g,float(top)))
    # The dual lower bound grants all counts to be continuous.
    b=[v if d>=x/v else (lower_root(2*(1-d))+lower_root(x*d))**2 for x,v in zip(c,L)]
    wts=[F(str(u)) for u in lam]
    normalize=sum(wts)
    assert min(wts)>=0 and normalize>0
    v=[s/denom(w,upper) for s,w in zip(wts,tests)]
    lo=sum(lower_root(b[i]*p[i]**2*sum(z*w[i]**2 for z,w in zip(v,tests))/normalize) for i in range(5))**2
    assert lo<=cash/BUDGET
    # Integer outward-rounded fractions with a fixed 10^-10 grid, easy to audit.
    unit=10**10
    return dict(exact_cost=str(cash),cost=float(cash),maxrisk_up=math.ceil(top*unit)/unit,
                saving_lb=math.floor((1-cash/BUDGET)*unit)/unit,saving_ub=math.ceil((1-lo)*unit)/unit,
                k='|'.join(map(str,K)),m='|'.join(map(str,M)),lam='|'.join(map(str,lam)))

def expand(C,d,scale):
    L=C+A
    z=vertices(C,scale)
    B=internal(A,C,d)[0]
    y,lam,ub,lb,it=design(B*z*z)
    prices=[];idx=[];coef=[]
    for i in range(len(C)):
        v=z[:,i]**2/L[i]
        if d>=C[i]/L[i]:
            idx.append((i,i+len(C)))
            prices.append(L[i]);coef.append(v)
        else:
            idx.extend([(i,),(i+len(C),)])
            prices.extend([A[i],C[i]])
            coef.extend([v*(1-d),v*d])
    A0=np.stack(coef,1)
    p=np.array(prices)
    h=lam@A0
    opt=np.sum(np.sqrt(h*p))*BUDGET*np.sqrt(h/p)
    assert abs(opt@p-lb*BUDGET)<1.e-6
    return idx,p,A0*BUDGET,opt,lam

def snap(idx,p,B,opt):
    width=len(idx)
    chosen=np.zeros(10,int)
    for j,cols in enumerate(idx):chosen[list(cols)]=j
    # Round all but one coordinate, then solve the missing scalar inequality exactly
    # in floating point. The final winner gets a separate fully rational certificate.
    best=math.inf;selected=None
    T=np.asarray(list(itertools.product(range(2),repeat=width-1)))
    for j in range(width):
        picked=np.arange(width)!=j
        W=np.zeros((len(T),width),int)
        W[:,picked]=np.maximum(1,np.floor(opt[picked]).astype(int)+T)
        rem=1.-(1/W[:,picked])@B[:,picked].T
        valid=(rem>1.e-10).all(1)
        W=W[valid];rem=rem[valid]
        if not len(W):continue
        W[:,j]=np.maximum(1,np.ceil(np.max(B[:,j]/rem,axis=1)+1.e-9)).astype('i8')
        k=W[:,chosen[:5]];m=W[:,chosen[5:]]
        ok=(k>=m).all(1)
        if not ok.any():continue
        price=np.where(ok,W@p,np.inf)
        loc=np.argmin(price)
        if price[loc]<best:
            best=price[loc];selected=(k[loc].copy(),m[loc].copy())
    assert selected is not None
    return selected
def one(tag,d,g):
    C=params(tag,'G','G',d)[0]
    idx,p,B,opt,lam=expand(C,d,g)
    k,m=snap(idx,p,B,opt)
    res=exact(tag,d,g,k,m,lam)
    return dict(cost_family=tag,delta_max=d,variance_width=g,baseline=BUDGET,**res)
def main():
    out=[]
    for tag in 'ABCD':
        for d in (.5,.65,.7,.75,.8,.85,.9,.95):
            for g in (1.,1.05,1.1,1.2,1.25,1.35,1.5):
                r=one(tag,d,g)
                out.append(r)
                if g==1.1 or d==.8:print(tag,d,g,np.round([r['saving_lb'],r['saving_ub']],6),flush=True)
    write_table('synth/integer_competition.csv',out)
    write_json('synth/integer_check.json',dict(corners=32,integer_plans=len(out),unit=1.e-10,
               sqrt_digits=DIGITS,worst_bracket=max(x['saving_ub']-x['saving_lb'] for x in out)))
if __name__=='__main__':main()
