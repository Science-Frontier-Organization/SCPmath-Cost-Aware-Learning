"""Check non-asymptotic bounds using only the Python standard library.
Float may PROPOSE a price multiplier. Every bound is constructed or validated by integers/rationals.
Use a fresh output directory to reproduce. Do not use -O (the assertions are the checks).
"""
import argparse,csv,math,hashlib,json
from collections import Counter,defaultdict
from pathlib import Path
from fractions import Fraction as F
from itertools import groupby
from time import perf_counter
if not __debug__:raise RuntimeError('Assertions must be enabled.')
DEFAULT=Path(__file__).resolve().parent/'results'/'causal'/'effects'/'balance'/'relaxed'/'global'/'proof'
M=10**15
D=10**40
R=128
A=1<<88
BIG=1<<300
Z=1<<160
# Relative error of the kernel in terms of the estimate, plus an absolute grid quantum.
ERR=F(1,200000000)
def down(x,den=M):return x.numerator*den//x.denominator
def up(x,den=M):return -down(-x,den)
def sf(x):return math.isqrt(down(x,M*M))
def sqrt_up(x):return F(sf(x)+1,M)
def flo(x):return F(down(x),M)
def cei(x):return F(up(x),M)
def show(x,top=False,d=10):
    s=10**d
    u=(up if top else down)(x,s)
    return ('-' if u<0 else '')+str(abs(u)//s)+'.'+f'{abs(u)%s:0{d}d}'
def work(t):return 3*(3*(2*t*(64*192+3*64*172)+2*64*t*(t+1))+2*t*64*512)
U=work(64)
assert U==69574656

def story_masses(h):
    assert len(dict(h))==len(h) and all(y>0 and c>0 for y,c in h)
    N=sum(c for y,c in h)
    assert N==9500
    a=math.lcm(*(y for y,c in h))
    p=Counter();units=0
    for y,c in h:
        m=a//y
        for j in range(0,y,512):
            L=min(512,y-j)
            p[L]+=L*c*m
            units+=c
    assert sum(p.values())==N*a and units==11460 and min(p)==1 and max(p)==512
    return dict(sorted(p.items())),N*a

def proof_error():
    # Integral after change of variable by n: z=sum r_i/n lies in [1/1025,1].
    # Composite Simpson with R panels per interval, width per panel length/R.
    # max y^5 exp(-y)<100 (at y=5 and e>2), first interval <=1.
    quadrature=F(1+16*100,2880*R**4)
    tail=F(1,2**63)
    assert F(2**16,1025)>63
    # Fixed-point exponential lower bound and successive product error.
    seed=F(1,2*Z)+F(2*Z,BIG)
    assert seed< F(1,2**137)
    step=(2*R*2**16)*(seed+F(1,BIG))+F(1,A)
    assert step<F(1,2**87)
    # Product of at most 8 factors, total area 2^16. r for a single extra moment
    # rounded down on the same grid. No subtraction in the positive kernels.
    eps=quadrature+tail+8*step*2**16
    eps=eps+F(1025,A)*(1+eps)
    assert eps<ERR/(1+ERR)
    return eps

def spectrum(t,lam,n):
    # A one-sided lower approximation to exp(-t/(lam+t)/(n*2R)).
    v=BIG-(t*BIG+Z*(lam+t)*n*2*R-1)//(Z*(lam+t)*n*2*R)
    for _ in range(160):v=(v*v)//BIG
    assert 0<v<BIG
    out=[]
    # Emit midpoints and endpoints, including shared endpoints twice for simplicity.
    first=BIG
    for h in range(17):
        x=first
        for _ in range(2*R+1):
            out.append(x>>(300-88))
            last=x
            x=x*v//BIG
        first=last
        if h>=1:v=v*v//BIG
    return out
def areas(n):
    # Each interval has R panels and 2R+1 endpoints plus midpoints.
    h=[1]+[4 if j%2 else 2 for j in range(1,2*R)]+[1]
    scales=[1]+[2**i for i in range(16)]
    weights=[x*a for x in scales for a in h]
    assert sum(weights)==(1<<16)*6*R
    return weights,n*6*R

def arrays(X,n,lam,Q,V):
    # Collapse identical retained lengths for the denominator. Costs and targets are checked below.
    masses=Counter();powers=Counter()
    for L,t,p,v in X:
        masses[t]+=p
        powers[t]+=p*v
    ts=sorted(masses)
    data=[spectrum(t,lam,n) for t in ts]
    ps=[masses[t] for t in ts]
    rs=[masses[t]*(A*t//(lam+t)) for t in ts]
    us=[powers[t]*(A*t//(lam+t)) for t in ts]
    coeff,den=areas(n)
    # The nth power is factored into the first n-2 terms and two endpoint kernels.
    phi=[];rho=[];alt=[]
    for cost,z in zip(coeff,zip(*data)):
        B=sum(a*b for a,b in zip(z,ps))
        K=cost*B**(n-2)
        phi.append(K*B)
        rho.append(K*sum(a*b for a,b in zip(z,rs)))
        alt.append(K*sum(a*b for a,b in zip(z,us)))
    scale=den*A*(A*Q)**(n-1)
    memo={}
    for t,z in zip(ts,data):
        # For a positive moment x stored as y, |x-y| <= ERR*y + 2/D.
        memo[t]=tuple(F(sum(i*j for i,j in zip(z,row))*D//(scale*a),D)
                        for row,a in [(phi,1),(rho,A),(alt,A*V)])
    return memo
def interval(q):return ERR*q+F(2,D)

def feasible(case,Q,V,mu,den):
    lam,n,X=case['lam'],case['n'],case['law']
    assert n in (2,4,8) and lam in (512,1024)
    assert sum(p for l,t,p,v in X)==Q and min(p for l,t,p,v in X)>0
    assert all(type(j) is int for row in X for j in row)
    assert [tuple(r[:2]) for r in X]==sorted({tuple(r[:2]) for r in X})
    assert min(v for l,t,p,v in X)>=0
    assert all(0<t<=l<=512 and (t==l or t%64==0) for l,t,p,v in X)
    assert {l for l,t,p,v in X if l==t}==set(mu)
    if case['kind']=='full':assert all(t==l for l,t,p,v in X)
    else:assert case['kind']=='stop'
    kernel=arrays(X,n,lam,Q,V)
    # Exact chain Laplacian. A rational proof is not tied to a particular numerical optimizer.
    h=defaultdict(F)
    for l,rows in groupby(X,key=lambda z:z[0]):
        group=list(rows);mass=sum(p for _,_,p,_ in group)
        assert group[-1][1]==l
        u=0
        for _,t,p,v in group:
            if u:
                factor=F(mass*u*t*(v-previous),Q*V*lam*(t-u))
                h[l,t]+=factor
                h[l,u]-=factor
            mass-=p
            u=t;previous=v
    cost=F(sum(p*work(t) for l,t,p,v in X),Q*U)
    mean_r=sum(F(p*t,Q*(lam+t)) for l,t,p,v in X)
    rmax=F(512,lam+512)
    # Bound n E[1/R]+b'v+e'v and the exact positive correction e' L^+ e.
    qsum=0;radius=0;norm=0
    for l,t,k,z in X:
        p=F(k,Q);r=F(t,lam+t);v=F(z,V)
        j,r1,rv=kernel[t]
        target=F((D*mu[l])//den,D) if l==t else F(0)
        b=target-n*p*r*j
        db=n*p*r*interval(j)+(F(1,D) if l==t else 0)
        e=b-h[l,t]-(n-1)*p*r*(v*r1-rv)
        de=db+(n-1)*p*r*(v*interval(r1)+interval(rv))
        qsum+=down(n*p*j+(b+e)*v,D)
        radius+=up(n*p*interval(j)+(db+de)*v,D)+1
        norm+=up((abs(e)+de)**2/(p*r),D)
    residual=F(norm,D)*(n*rmax)/((n-1)*mean_r)
    lo=cost*F(qsum-radius,D)
    high=cost*(F(qsum+radius,D)+residual)
    assert 0<lo<=high and high-lo<F(1,1000)
    return flo(lo),cei(high),cei(cost*residual),cost

def exact_known(mu,N,lam):
    # All IID full proposals, all batch sizes, even if given the common center for free.
    lower=sum(x*sf(F((lam+L)*work(L),L*U)) for L,x in mu.items())
    return flo(F(lower,N*M)**2)
def primitives(mu,lam,rho,kind):
    # Formula for each innovation; cost, cumulative moment and price stored separately.
    b=1+rho
    for L in mu:
        ts=[L] if kind=='full' else list(range(64,L,64))+[L]
        total=b+F(lam,L)
        u=0;z=F(0)
        base=[]
        for t in ts:
            e=total**2*lam*(t-u)/((lam+b*t)*(lam+b*u))
            z+=e
            base.append((t,work(t),work(t)-work(u),z,e))
            u=t
        assert z==total
        yield L,base
def suggestion(pl,mu,N,rho):
    # Only propose gamma. No floating value below is used as a proof of feasibility.
    vals=[(mu[l]/N,[(float(s),c/U) for t,c,_,s,e in v]) for l,v in pl]
    a=float(rho)
    def norm(g):
        return sum(p*math.sqrt(max(s/(a+g*c) for s,c in row)) for p,row in vals)
    hi=1.;lo=0.
    while norm(hi)>1:hi*=2.
    for _ in range(58):
        mid=(lo+hi)/2
        if norm(mid)>1:lo=mid
        else:hi=mid
    return F(int(lo*(1.-1.e-9)*M),M)
def certified_lower(mu,N,kind,lam,rho):
    items=list(primitives(mu,lam,rho,kind))
    gamma=suggestion(items,mu,N,rho)
    assert gamma>0
    Z0=spend=first=price1=last_r=0
    for l,stats in items:
        u=sf(max(z/(rho+gamma*F(c,U)) for t,c,delta,z,e in stats))
        Z0+=mu[l]*u
        first+=mu[l]*u*stats[0][1]
        price1=max(price1,stats[0][1])
        last_r+=mu[l]*u*up(F(l,lam+l))
        suffix=F(0)
        for ix in range(len(stats)-1,-1,-1):
            t,c,delta,z,e=stats[ix]
            w=u if ix==0 else min(u,sf(e/(gamma*F(delta,U))))
            charge=gamma*F(delta,U)+(rho if ix==0 else 0)
            suffix+=e-charge*F(w*w,M*M)
            assert suffix>=0 and w>0
            spend+=mu[l]*w*delta
    # Larger normalization denominator only makes the suffix inequalities stronger.
    assert Z0>=N*M
    bottom=flo(gamma*F(spend,U*Z0)**2)
    return bottom,flo(F(first,U*Z0)),F(price1,U),cei(F(last_r,Z0*M))
def bound(mu,N,kind,lam,n,ceiling):
    big=F(512,512+lam);small=F(1,lam+1)
    maximum=big
    initial=None
    records=[]
    for _ in range(24):
        rho=flo(1/((n-1)*maximum))
        low,C1,top,avg=certified_lower(mu,N,kind,lam,rho)
        if initial is None:initial=low
        assert low<=ceiling
        gap=ceiling-low
        Cmin=max(F(work(1),U),C1-sqrt_up(gap*top/rho))
        alt=cei(avg+(big-small)*sqrt_up(gap/(rho*Cmin))/2)
        records.append((low,rho,alt))
        if alt>=maximum or maximum-alt<F(1,10**9):break
        maximum=alt
    return max(x[0] for x in records),initial,len(records)

def one(spec,case,out):
    n,lam,tag=case['n'],case['lam'],case['kind']
    path=out/f'{lam}_{n}_{tag}.json'
    if path.exists():
        record=json.loads(path.read_text())
        assert record['file']==spec['file'] and record['check']==spec['check']
        return record
    begin=perf_counter()
    mu,N=story_masses(spec['lengths'])
    lo,hi,penalty,price=feasible(case,spec['Q'],spec['V'],mu,N)
    low,init,num=bound(mu,N,tag,lam,n,hi)
    assert low<=lo
    known=exact_known(mu,N,lam)
    res=dict(n=n,lam=lam,arm=tag,known_lower=show(known),initial_bound=show(init),
           minimum_lower=show(low),achieved_lower=show(lo),achieved_upper=show(hi,True),
           residue=show(penalty,True,14),cost_lower=show(price),steps=num,
           file=spec['file'],check=spec['check'],seconds=perf_counter()-begin)
    print(tag,lam,n,'lower',res['minimum_lower'],'witness',res['achieved_lower'],res['achieved_upper'],
          'known',res['known_lower'],'s',round(res['seconds'],2),flush=True)
    with path.open('x',encoding='utf8') as handle:json.dump(res,handle,indent=2)
    return res
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--path',type=Path,default=DEFAULT/'witness.json')
    parser.add_argument('--output',type=Path,default=DEFAULT/'checked')
    opt=parser.parse_args()
    check=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    tmp=opt.path.read_bytes()
    data=json.loads(tmp)
    data.update(file=hashlib.sha256(tmp).hexdigest(),check=check)
    eps=proof_error()
    print('Kernel error less than',show(eps,True,12),flush=True)
    opt.output.mkdir(parents=True,exist_ok=True)
    cases=[one(data,x,opt.output) for x in data['cases']]
    keys={(x['lam'],x['n'],x['arm']):x for x in cases}
    assert len(keys)==len(cases)==12
    ratios=[]
    for lam in (512,1024):
        for n in (2,4,8):
            c,a=[keys[lam,n,t] for t in ('full','stop')]
            lower=1-F(a['achieved_upper'])/F(c['minimum_lower'])
            upper=1-F(a['minimum_lower'])/F(c['achieved_upper'])
            free=1-F(a['achieved_upper'])/F(c['known_lower'])
            assert upper>=lower>0
            if lam==512:assert free>0
            ratios.append(dict(lam=lam,n=n,full_lower=c['minimum_lower'],full_upper=c['achieved_upper'],
                   stop_lower=a['minimum_lower'],stop_upper=a['achieved_upper'],full_free=c['known_lower'],
                   advantage_min=show(lower),advantage_max=show(upper,True),free_min=show(free)))
    for name,rows in [('witness',cases),('gains',ratios)]:
        with (opt.output/f'{name}.csv').open('x',encoding='utf8',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]))
            w.writeheader();w.writerows(rows)
    print(ratios)
if __name__=='__main__':main()
