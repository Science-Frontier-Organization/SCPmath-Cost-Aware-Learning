"""Two fidelities, unknown shift. Optimal linear weights for iid and dependent batch counts.
All curves use average work times trace variance. The main statements are analytic.
"""
from fractions import Fraction as F
from itertools import product
from utils import OUT,write_table,write_json,read_json
import heapq,math,time
import numpy as np
DEST=OUT/'count_law'
def params(u,v,cov,s,n,shift=0.):
    # d and a are normalized by v. shift is squared mean gap.
    beta=cov/u
    r=1-cov*cov/(u*v)
    a=(u*(1-beta)**2+n*shift)/v
    assert 0<r<=1. and a>=0 and 0<s<1
    return r,a
def can(n,s,r,a):
    b=r+a
    rd=r*b/(b-a/n)
    # r==b corresponds to a=0: iid can still improve.
    iid=rd<s
    quota=n>1 and r<s*(n-1)/(n-s)
    return iid,quota,iid or quota,rd
def optimal(counts,r,a):
    n=len(counts)-1
    x=np.arange(n+1)/n
    v=x/(r+a*x)
    h=counts@v
    assert h>0
    coef=v/h
    assert abs(counts@coef-1)<1.e-9
    return 1.-r-a+1./h,coef
def probs(n,q,law):
    k=np.arange(n+1)
    if law=='iid':
        return np.array([math.comb(n,t)*q**t*(1.-q)**(n-t) for t in k])
    if law in ('quota','rounded'):return (1.-abs(k-n*q)).clip(0.)
    raise KeyError(law)
def evaluate(n,s,r,a,q,law):
    p=probs(n,q,law)
    val,_=optimal(p,r,a)
    return (1-s+s*q)*val
def split(C):
    # de Casteljau subdivision at 1/2. Columns are numerator and denominator.
    n=len(C)
    left=np.empty_like(C)
    right=np.empty_like(C)
    for j in range(n):
        left[j]=C[0]
        right[n-1-j]=C[-1]
        C=(C[:-1]+C[1:])*.5
    return left,right
def bound(segments,tol=2.e-11):
    queue=[]
    val=1.;point=1.
    def add(lo,hi,T):
        nonlocal val,point
        use=T[:,1]>0
        assert use.any() and (T[~use,0]>=0).all()
        lower=np.min(T[use,0]/T[use,1])
        for x,(a,b) in [(lo,T[0]),(hi,T[-1])]:
            if b and a/b<val-3.e-15:val,point=float(a/b),float(x)
        if lower<val:heapq.heappush(queue,(float(lower),lo,hi,T))
    for lo,hi,T in segments:add(lo,hi,T)
    depth=0
    while queue and queue[0][0]<val-tol:
        lower,lo,hi,T=heapq.heappop(queue)
        below,above=split(T)
        mid=(lo+hi)*.5
        add(lo,mid,below)
        add(mid,hi,above)
        depth+=1
        assert depth<5000
    return point,val,val-min(val,queue[0][0] if queue else val),depth
def search(n,s,r,a,law):
    x=np.arange(n+1)/n
    c=1.-s+s*x
    h=x/(r+a*x)
    y=1.+(1.-r-a)*h
    if law=='quota':
        z=c[1:]*y[1:]/h[1:]
        i=int(np.argmin(z))+1
        return x[i],min(1.,float(z.min())),0.,0
    if law=='iid':
        t=np.arange(n+2)/(n+1)
        num=(1.-s)*(1.-t)*np.r_[y,0.]+t*np.r_[0.,y]
        den=(1.-t)*np.r_[h,0.]+t*np.r_[0.,h]
        seg=[(0.,1.,np.stack([num,den],1))]
    elif law=='rounded':
        seg=[]
        for i in range(n):
            num=[c[i]*y[i],.5*(c[i]*y[i+1]+c[i+1]*y[i]),c[i+1]*y[i+1]]
            den=[h[i],.5*(h[i]+h[i+1]),h[i+1]]
            seg.append((x[i],x[i+1],np.stack([num,den],1)))
    else:raise KeyError(law)
    result=bound(seg)
    assert abs(evaluate(n,s,r,a,result[0],law)-result[1])<1.e-8
    return result
def solution(n,u,v,cov,s,shift=0.,**key):
    r,a=params(u,v,cov,s,n,shift)
    iid,quota,rounded,rd=can(n,s,r,a)
    out=dict(**key,n=n,u=u,v=v,cov=cov,s=s,shift=shift,beta=cov/u,r=r,a=a,rd=rd)
    vals=[]
    for law,ok in zip(('iid','quota','rounded'),(iid,quota,rounded)):
        if ok:q,t,gap,it=search(n,s,r,a,law)
        else:q,t,gap,it=1.,1.,0.,0
        coeff=optimal(probs(n,q,law),r,a)[1]
        out[law+'_strict']=int(ok)
        out[law+'_q']=q;out[law+'_gain']=1.-t
        out[law+'_gap']=gap;out[law+'_splits']=it
        out[law+'_min_full']=float((probs(n,q,law)*np.arange(n+1)).sum())
        out[law+'_mass_last']=coeff[-1]
        vals.append(t)
    assert vals[-1]<min(vals[:2])+2.e-9
    return out
def exact():
    """Independent rational counts, variance expansion and sensitivity to random mass."""
    total=positives=0
    for n,s,r,a in product((1,2,3,4,7,9),(F(1,5),F(1,2),F(4,5)),
            (F(1,10),F(1,2),F(3,4),F(9,10)),(F(0),F(1,4),F(1),F(12))):
        x=[F(i,n) for i in range(n+1)]
        best=F(1);best2=F(1)
        B=r+a
        rn=r*B/(B-a/n)
        vals=[z/(r+a*z) for z in x]
        for j in [1,2,3,5,7,9,11,12,13,15,16,17,18,19,20]:
            q=F(j,20)
            law=[math.comb(n,t)*q**t*(1-q)**(n-t) for t in range(n+1)]
            cheap=[max(F(0),1-abs(t-n*q)) for t in range(n+1)]
            losses=[]
            for p in (law,cheap):
                h=sum(i*y for i,y in zip(vals,p))
                alpha=[i/h for i in vals]
                assert sum(i*b for i,b in zip(alpha,p))==1
                risk=1-r-a+1/h
                alt=1-r+sum(a*(b-1)**2*w for b,w in zip(alpha,p))+sum(r*b*b*w/t for b,w,t in zip(alpha[1:],p[1:],x[1:]))
                assert risk==alt
                losses.append((1-s+s*q)*risk)
                total+=1
            assert losses[1]<=losses[0]
            assert losses[0]>0
            assert losses[0]>=(1-s+s*q)*(1+rn*(1-q)/q)
            best=min(best,losses[0]);best2=min(best2,losses[1])
        if best<1:assert rn<s
        if best2<1:assert rn<s or r<s*F(n-1,1)/(n-s)
        if rn<s:positives+=1
    return total,positives
def trials():
    rng=np.random.default_rng(720641)
    rows=[]
    for i in range(360):
        n=int(rng.choice([1,2,3,4,6,8,12,16,32]))
        u,v=np.exp(rng.normal(size=2))
        cov=rng.uniform(-.995,.995)*math.sqrt(u*v)
        s=rng.uniform(.02,.98)
        delta=rng.uniform(0.,.1) if i%3==2 else 0.
        r,a=params(u,v,cov,s,n,delta)
        iid,quota,rounded,rd=can(n,s,r,a)
        vals=[]
        for law,ok in zip(('iid','quota','rounded'),(iid,quota,rounded)):
            q,val,gap,it=search(n,s,r,a,law)
            if not ok:assert val>=1.-1.e-10
            if ok and abs(s-rd)>1.e-4 and abs(r-s*(n-1)/(n-s))>1.e-4:
                assert val<1.-1.e-13
            rows.append(dict(index=i,n=n,s=s,r=r,a=a,law=law,strict=int(ok),q=q,ratio=val,gap=gap,iterations=it))
            vals.append(val)
        assert vals[-1]<min(vals[:2])+1.e-9
    return rows
def main():
    DEST.mkdir(exist_ok=True,parents=True)
    nt,np0=exact()
    tests=trials()
    print('rational',nt,'continuous',len(tests),'maxgap',max(v['gap'] for v in tests),flush=True)
    data=[]
    for label,u,v,t,s,shift in [('threshold',1,1,.5,.8,0.),('positive',1,1,.9,.30,0.),
               ('negative',1,1,-.8,.50,0.),('gap',1,1,.9,.3,.36),('independent',.2,1,.2,.8,0.)]:
        for n in (1,2,3,4,5,6,7,8,12,16,24,32,64):
            row=solution(n,u,v,t,s,shift,label=label)
            data.append(row)
            if n in (1,2,3,4,5,8,32):
                print(label,n,np.round([100*row[k+'_gain'] for k in ('iid','quota','rounded')],5))
    write_table(DEST/'examples.csv',data)
    write_table(DEST/'numerical.csv',tests)
    write_json(DEST/'check.json',dict(rational=nt,true_iid=np0,seed=720641,tests=len(tests),maxgap=max(v['gap'] for v in tests)))
if __name__=='__main__':main()
