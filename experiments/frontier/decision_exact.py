"""Finite Bayesian experiment: exact price, all policy trees, rigorous loss brackets.
No sampled population, no SciPy. Python integers only in the solver.
"""
from fractions import Fraction as F
from functools import lru_cache
from itertools import product
from math import comb
import time,sys,numpy as np
from utils import OUT,ROOT,hash_of,write_json,write_table,table
BASE=OUT/'quality'/'decision'
CHANNELS=((50,50),(75,40),(80,40),(85,35),(90,40),(90,32),(90,30),(95,30),(98,30))
SCALE=10**28
STEPS=36
HIGH=40
MARGINS=(0,1,3,5)
A=2;B=5;P=A+B;R=100
NOISE_B=F(A*B,P*(P+1))
def harmonic(k):return sum(F(1,j) for j in range(1,k+1))
NOISE_L=harmonic(P)-(A*harmonic(A)+B*harmonic(B))/P
NAMES=('full','prefix','fixed','after_x','sequential')
def ceil(a,b):return -((-a)//b)
def bound(n,d):
    return n*SCALE//d,ceil(n*SCALE,d)
def scaled(f):return bound(f.numerator,f.denominator)
def minus(x,y):return x[0]-y[1],x[1]-y[0]
def add(x,y):return x[0]+y[0],x[1]+y[1]
def scaled_ratio(x,u,v):return x[0]*u//v,ceil(x[1]*u,v)
def multiply(x,f):return scaled_ratio(x,f.numerator,f.denominator)
def less(x,y):
    """Three-valued comparison of x <= y. A shared exact interval is still undecided."""
    return 1 if x[1]<=y[0] else -1 if x[0]>y[1] else 0
def ln_series(a,b):
    # 2 * atanh(a/b), reduced to [0,1/3].
    assert 0<=3*a<=b
    lo,hi=bound(a,b)
    x=y=0
    for i in range(STEPS):
        k=2*i+1
        x+=2*lo//k;y+=ceil(2*hi,k)
        lo=lo*a*a//(b*b)
        hi=ceil(hi*a*a,b*b)
    tail=ceil(9*SCALE,4*(2*STEPS+1)*3**(2*STEPS+1))
    return x,y+tail
L2=ln_series(1,3)
@lru_cache(None)
def nlog(u,v):
    assert 0<u<=v
    k=0
    while u<v:u*=2;k+=1
    assert v<=u<2*v
    t=ln_series(u-v,u+v)
    return k*L2[0]-t[1],k*L2[1]-t[0]
def cross(u,v,a,b):
    # true conditional event probability u/v. forecast a/b. outputs Brier and log loss.
    assert 0<u<v and 0<a<b
    brier=bound((v-u)*a*a+u*(b-a)*(b-a),v*b*b)
    log=add(scaled_ratio(nlog(a,b),u,v),scaled_ratio(nlog(b-a,b),v-u,v))
    return brier+log
@lru_cache(None)
def entropy(u,v):
    f=F(u,v)
    return cross(f.numerator,f.denominator,f.numerator,f.denominator)
def combine(q,x,y):
    # q x + (1-q) y
    a,b=q
    assert 0<=a<=b
    return tuple((ceil if i%2 else int.__floordiv__)(a*l+(b-a)*r,b) for i,(l,r) in enumerate(zip(x,y)))
def expectation(items):
    ans=[0,0,0,0]
    for p,u in items:
        a,b=p.numerator,p.denominator
        for j,w in enumerate(u):ans[j]+=ceil(w*a,b) if j%2 else w*a//b
    return tuple(ans)
def opt(v):
    return tuple(map(min,zip(*v)))
def args(v):
    return tuple(min(range(len(v)),key=lambda i:(v[i][k+1],v[i][k])) for k in [0,2])
def subset(x,y):
    # x is the less constrained class. Intervals must agree with x <= y.
    return all(x[j]<=y[j+1] for j in (0,2))
def near(a,b):
    return a[0]<=b[1] and b[0]<=a[1]
def midpoint(x):return (x[0]+x[1])/(2*SCALE)
def moments(a,b,k):
    p=F(1)
    for j in range(k):p*=F(a+j,a+b+j)
    return p
def coeff(a,b):
    # Conditional X channels alpha,beta independent of theta, with Beta priors.
    # Risk weighted by theta(1-theta) tilts theta from Beta(A,B) to Beta(A+1,B+1).
    def side(a,b):
        x,y=F(a,100),F(b,100)
        def mean(i,j):return moments(A*x,A*(1-x),i)*moments(B*y,B*(1-y),j)
        total=F(A+1,P+2)
        p1=total*mean(2,1)+(1-total)*mean(1,2)
        p2=(total*F(A+2,P+3)*mean(3,1)+2*total*F(B+1,P+3)*mean(2,2)
              +(1-total)*F(B+2,P+3)*mean(1,3))
        return F(3,8)*(mean(1,1)-p1)+p2/12
    return F(1,4)+side(a,b)+side(100-a,100-b)
@lru_cache(None)
def beta_binomial(n,a,b):
    # a,b in units 1/R. All are strictly positive.
    mass=F(1)
    for j in range(n):mass*=F(b+R*j,a+b+R*j)
    out=[mass]
    for j in range(n):
        mass*=F((n-j)*(a+R*j),(j+1)*(b+R*(n-j-1)))
        out.append(mass)
    assert sum(out)==1
    return tuple(out)
@lru_cache(None)
def full(n):
    p=beta_binomial(n,A*R,B*R)
    val=expectation((p[i],entropy(A+i,P+n)) for i in range(n+1))
    known=scaled(NOISE_B*(1+F(1,P+n)))
    assert near(val[:2],known)
    return val
class Experiment:
    def __init__(self,a,b):
        self.a=a;self.b=b
        self.z=(A*a+B*b);self.w=P*R-self.z
        self.s=A*a;self.r=A*R-self.s
        self.policy=[];self.exact=[]
        self.cache={};self.cnt=0;self.width=0;self.ties=0
        self.grid={};self.curves={};self.choices={}
        self.c=coeff(a,b)
    def posterior(self,k,l,m1,y1,m0,y0):
        z,w=self.z,self.w
        # Posterior mean p E[Y|1]+(1-p) E[Y|0]. Independent posteriors.
        k1=z+R*m1;k0=w+R*m0
        u=(z+R*k)*(self.s+R*y1)*k0+(w+R*l)*(self.r+R*y0)*k1
        v=(z+w+R*(k+l))*k0*k1
        return u,v
    def walk(self,k,l,m1,y1,m0,y0,left):
        key=(k,l,m1,y1,m0,y0,left)
        if key in self.cache:return self.cache[key]
        vals=[entropy(*self.posterior(k,l,m1,y1,m0,y0))]
        moves=[0]
        if left:
            p=(self.z+k*R,(P+k+l)*R)
            vals.append(combine(p,self.walk(k+1,l,m1,y1,m0,y0,left-1),self.walk(k,l+1,m1,y1,m0,y0,left-1)))
            moves.append(1)
        if left>=9 and k>m1:
            p=(self.s+R*y1,self.z+R*m1)
            vals.append(combine(p,self.walk(k,l,m1+1,y1+1,m0,y0,left-9),self.walk(k,l,m1+1,y1,m0,y0,left-9)))
            moves.append(2)
        if left>=9 and l>m0:
            p=(self.r+R*y0,self.w+R*m0)
            vals.append(combine(p,self.walk(k,l,m1,y1,m0+1,y0+1,left-9),self.walk(k,l,m1,y1,m0+1,y0,left-9)))
            moves.append(3)
        answer=opt(vals)
        j,h=args(vals)
        tied=[]
        for ix in (0,2):tied.append(sum(a[ix]<=answer[ix+1] for a in vals)>1)
        self.policy.append((*key,moves[j],moves[h],int(tied[0]),int(tied[1])))
        self.cnt+=1;self.ties+=int(any(tied))
        self.width=max(self.width,answer[1]-answer[0],answer[3]-answer[2])
        self.cache[key]=answer
        return answer
    def averaged(self,k,l,m1,m0,linear=False):
        pr=beta_binomial(m1,self.s,self.z-self.s)
        ps=beta_binomial(m0,self.r,self.w-self.r)
        rows=[]
        for y1,w1 in enumerate(pr):
            for y0,w0 in enumerate(ps):
                u,v=self.posterior(k,l,m1,y1,m0,y0)
                if linear:
                    assert k+l==4 and m1+m0==3
                    val=(k*F(y1,max(1,m1))+l*F(y0,max(1,m0)))/4
                    forecast=(val+A*self.c)/(1+P*self.c)
                    ans=cross(u,v,forecast.numerator,forecast.denominator)
                else:ans=entropy(u,v)
                rows.append((w1*w0,ans))
        return expectation(rows)
    def fixed(self,n,m):
        if (n,m) in self.grid:return self.grid[n,m]
        p=beta_binomial(n,self.z,self.w)
        uniform=[];stratified=[]
        chosen=[]
        for k,q in enumerate(p):
            l=n-k
            lo=max(0,m-l);hi=min(m,k)
            cond=[self.averaged(k,l,i,m-i) for i in range(lo,hi+1)]
            stratified.append((q,opt(cond)))
            jb,jl=args(cond)
            chosen.append((n,m,k,lo+jb,lo+jl))
            w=[F(comb(k,i)*comb(l,m-i),comb(n,m)) for i in range(lo,hi+1)]
            assert sum(w)==1
            uniform.append((q,expectation(zip(w,cond))))
        cold=expectation(uniform);warm=expectation(stratified)
        assert subset(warm,cold)
        if n==m:
            assert all(near(cold[j:j+2],full(n)[j:j+2]) for j in (0,2))
        self.exact.extend(chosen)
        self.grid[n,m]=cold,warm
        return cold,warm
    def price(self,budget):
        # Additional X's never hurt a Bayes-optimal terminal action; observed values can be ignored.
        all_plans=[self.fixed(budget-9*m,m) for m in range(budget//10+1)]
        fixed,look=map(list,zip(*all_plans))
        seq=self.walk(0,0,0,0,0,0,budget)
        vals=[full(budget//10),fixed[0],opt(fixed),opt(look),seq]
        assert subset(vals[2],vals[0]) and subset(vals[2],vals[1])
        assert subset(vals[3],vals[2]) and subset(vals[4],vals[3])
        if budget:
            for a,b in zip(vals,self.curves[budget-1]):assert subset(a,b)
        self.curves[budget]=vals
        self.choices[budget]=[args(fixed),args(look)]
    def four(self):
        rows=[]
        for rule in ('linear','posterior','give0','give1'):
            w=beta_binomial(4,self.z,self.w)
            vals=[]
            for k,q in enumerate(w):
                if k==2:
                    p=F(1,2) if rule in ('linear','posterior') else F(int(rule=='give1'))
                    t=expectation([(p,self.averaged(k,4-k,2,1,rule=='linear')),
                                   (1-p,self.averaged(k,4-k,1,2,rule=='linear'))])
                else:
                    m1=0 if k==0 else (1 if k==1 else (2 if k==3 else 3))
                    t=self.averaged(k,4-k,m1,3-m1,rule=='linear')
                vals.append((q,t))
            result=expectation(vals)
            if rule=='linear':
                expected=NOISE_B+NOISE_B/(P+1/self.c)
                assert near(result[:2],scaled(expected))
            rows.append(dict(alpha=self.a,beta=self.b,arm=rule,**record(result)))
        return rows
def record(v):
    u=minus(v[:2],scaled(NOISE_B))
    w=minus(v[2:],scaled(NOISE_L))
    return dict(brier=midpoint(v[:2]),mse=midpoint(u),nll=midpoint(v[2:]),kl=midpoint(w),
             brier_lo=v[0],brier_hi=v[1],nll_lo=v[2],nll_hi=v[3])
def fees(e):
    ref=e.curves[HIGH][0]
    rows=[]
    scale=F(1,SCALE)
    for j,arm in enumerate(NAMES):
        for metric in ('mse','kl','ppl'):
            for p in MARGINS:
                def classify(v):
                    if metric=='ppl':
                        d=minus(v[2:],ref[2:])
                        ln=nlog(100,100+p)
                        return less(d,ln)
                    k=0 if metric=='mse' else 2
                    h=scaled(NOISE_B if k==0 else NOISE_L)
                    return less(minus(v[k:k+2],h),multiply(minus(ref[k:k+2],h),F(100+p,100)))
                xs=[]
                for price in range(HIGH+1):
                    value=classify(e.curves[price][j])
                    # If the full design fits, feasibility is known by nesting (except for prefix only).
                    if price>=HIGH and arm!='prefix':value=1
                    xs.append(value)
                low=next((k for k,x in enumerate(xs) if x>=0),None)
                high=next((k for k,x in enumerate(xs) if x==1),None)
                rows.append(dict(alpha=e.a,beta=e.b,method=arm,metric=metric,tolerance=p,ref=HIGH,possible=low,
                           supported=high,gain=1.-high/HIGH if high is not None else None))
    return rows
def exact_run(save):
    rows=[];summ=[];fours=[];prices=[];steps=[];allstates=0
    start=time.perf_counter()
    for a,b in (CHANNELS if save else [(90,30)]):
        e=Experiment(a,b)
        for n in range(HIGH+1):
            e.price(n)
            for j,name in enumerate(NAMES):
                mb,ml=e.choices[n][j-2] if j in (2,3) else (None,None)
                rows.append(dict(alpha=a,beta=b,price=n,method=name,fixed_m_brier=mb,fixed_m_nll=ml,
                           **record(e.curves[n][j])))
        fours+=e.four()
        prices+=fees(e)
        for (n,m),(cold,look) in sorted(e.grid.items()):
            for idx,v in enumerate((cold,look)):
                steps.append(dict(alpha=a,beta=b,n=n,m=m,price=n+9*m,observe_before_choice=idx,**record(v)))
        for count in (1,5,10,31,100,1000):
            need=ceil((count/e.c).numerator,(count/e.c).denominator)
            summ.append(dict(alpha=a,beta=b,blocks=count,coef=str(e.c),long_save=str(1-F(31,10)*e.c),
                  saving_continuous=1.-3.1*float(e.c),full_labels=need,fee=31*count,ref_fee=10*need,
                  finite_save=1.-31*count/(10*need),mse=str(NOISE_B/(P+count/e.c)),states=e.cnt,
                  close_actions=e.ties,max_width=e.width))
        print(a,b,'states',e.cnt,'width',e.width,'c',e.c,'at31',np.round([record(z)['mse'] for z in e.curves[31]],8),
              'sec',round(time.perf_counter()-start,2),flush=True)
        assert e.width<10**7
        if save:
            root=BASE/f'trace_{a}_{b}.npz';root.parent.mkdir(exist_ok=True,parents=True)
            with root.open('xb') as f:np.savez_compressed(f,states=np.array(e.policy,np.uint8),after_x=np.array(e.exact,np.uint8),
                  columns=['k1','k0','m1','y1','m0','y0','left','best_brier','best_log','amb_brier','amb_log'],
                  choice=['n','m','k1','m1_brier','m1_log'])
        allstates+=e.cnt
        e.cache.clear();entropy.cache_clear();nlog.cache_clear();beta_binomial.cache_clear();full.cache_clear()
    if save:
        for k,r in [('risks',rows),('four',fours),('fees',prices),('blocks',summ),('plans',steps)]:
            write_table(BASE/f'{k}.csv',r)
        write_json(BASE/'verified.json',dict(script=hash_of(__file__),spec=hash_of(ROOT/'docs'/'有限决策约定.md'),
           scale=SCALE,terms=STEPS,noise=[str(NOISE_B),str(NOISE_L)],channels=CHANNELS,states=allstates,
           seconds=time.perf_counter()-start,ambiguous=sum(r['supported']!=r['possible'] for r in prices)))
if __name__=='__main__':exact_run({'run':True,'test':False}[sys.argv[1]])
