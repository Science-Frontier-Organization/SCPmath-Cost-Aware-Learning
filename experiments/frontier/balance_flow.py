"""Finite iid batch calibration. Exact checks by rational max flow and by every subset.
Numerical applications only use known metadata. No label or gradient is loaded.
"""
from itertools import product,combinations_with_replacement
from fractions import Fraction as F
from collections import deque
from math import comb,prod,factorial
from effects_policy import P,Plan,ARMS,OUT
from causal_data import Segments,M,W
from chain import UNIT,flops
from utils import write_table,write_json
import numpy as np
DEST=OUT/'balance'
def maxflow(p,q,n,a,b):
    # Count vectors suffice by permutation symmetry. Capacity in target-mass units,
    # including the shift for signed bounds. Also build a minimizing assignment.
    d=len(p)
    counts=[];prob=[]
    for z in combinations_with_replacement(range(d),n):
        t=[z.count(i) for i in range(d)]
        counts.append(t)
        r=prod(p[i] for i in z)*(factorial(n)//prod(factorial(k) for k in t))
        prob.append(r)
    assert sum(prob)==1
    s,t=-1,-2
    graph={i:{} for i in range(-2,d+len(prob))}
    def edge(i,j,c):
        assert c>=0
        if not c:return
        graph[i][j]=c
        graph[j][i]=F(0)
    for j,w in enumerate(prob):
        edge(s,j+d,w*(1+a))
        for i,k in enumerate(counts[j]):edge(j+d,i,w*(a+b)*k/n)
    for i in range(d):edge(i,t,q[i]+a*p[i])
    solved=F(0)
    while True:
        prev={s:s}
        stack=deque([s])
        while stack and t not in prev:
            x=stack.popleft()
            for y,c in graph[x].items():
                if c and y not in prev:prev[y]=x;stack.append(y)
        if t not in prev:break
        path=[]
        y=t
        while y!=s:
            x=prev[y]
            path.append((x,y))
            y=x
        f=min(graph[x][y] for x,y in path)
        solved+=f
        for x,y in path:
            graph[x][y]-=f
            graph[y][x]+=f
    gap=1+a-solved
    # Fill every unmatched unit into some available slot(s), regardless of target overflow.
    mat=[]
    for j,r in enumerate(prob):
        h=d+j
        miss=graph[s][h]
        w=[]
        for i,k in enumerate(counts[j]):
            add=min(graph[h].get(i,0),miss)
            miss-=add
            value=graph[i].get(h,F(0))+add-a*r*k/n
            assert -a*r*k/n<=value<=b*r*k/n
            w.append(value)
        assert not miss and sum(w)==r
        mat.append(w)
    diff=[sum(v[i] for v in mat)-q[i] for i in range(d)]
    assert sum(abs(x) for x in diff)==2*gap
    if a==0 and b==n and n>=2:
        # Realize the exact signed optimum by moving excess mass along co-occurrences.
        for i in range(d):
            for k in range(d):
                amt=min(max(0,diff[i]),max(0,-diff[k]))
                if amt<=0:continue
                j=next(j for j,r in enumerate(counts) if r[i] and r[k])
                mat[j][i]-=amt
                mat[j][k]+=amt
                diff[i]-=amt
                diff[k]+=amt
        assert not any(diff)
        assert sum(max(0,-x) for v in mat for x in v)==gap
        for j,r in enumerate(prob):assert sum(mat[j])==r
    return gap

def subgap(p,q,n,a,b,take):
    x=sum(p[i] for i in take)
    cap=sum(comb(n,k)*x**k*(1-x)**(n-k)*min(b*k/n,1+a*(n-k)/n) for k in range(n+1))
    return sum(q[i] for i in take)-cap
def exact():
    rng=np.random.default_rng(207012)
    out=[]
    def rational(d):
        x=list(map(int,rng.integers(1,19,d)))
        return [F(i,sum(x)) for i in x]
    for i in range(72):
        d=2+i%4
        n=1+(i//4)%5
        p,q=rational(d),rational(d)
        rank=sorted(range(d),key=lambda j:-q[j]/p[j])
        for a,b in [(F(0),F(n)),(F(0),F(3,2)),(F(1,3),F(9,5)),(F(9,4),F(9,4))]:
            allsets=max(subgap(p,q,n,a,b,[j for j in range(d) if on[j]]) for on in product([0,1],repeat=d))
            cuts=max(subgap(p,q,n,a,b,rank[:j]) for j in range(d+1))
            actual=maxflow(p,q,n,a,b)
            assert allsets==cuts==actual
            test=Envelope(list(map(float,p)),[float(v/u) for v,u in zip(q,p)],n)
            assert abs(test.gap(float(a),float(b))[0]-float(cuts))<1.e-12
            out.append(dict(example=i,d=d,n=n,p='|'.join(map(str,p)),q='|'.join(map(str,q)),
                       lower=a,upper=b,exact=cuts,positive=int(cuts>0)))
    return out

def records(d):
    """Collapse every length-equivalent plan before looking up the support of M."""
    p=np.bincount(d.L,d.targ,minlength=W*M+1)[1:]
    L=np.arange(1,W*M+1)
    K=(L+W-1)//W
    t=np.minimum(L[:,None],W*np.arange(1,M+1))
    valid=np.diff(np.c_[np.zeros(len(L),dtype=int),t],axis=1)
    C=flops(t)/UNIT
    live=(np.arange(M)<K[:,None])
    for f in ('uniform','length05','length085')+ARMS:
        for c in (range(2) if f in ARMS else [0]):
            if f in ARMS:
                plan=Plan(d,f,c,991)
                z=np.ones(W*M)
                z[d.L-1]=plan.pr
                gamma=plan.gamma/z[:,None,None]
                pi=-np.diff(np.pad(plan.q*live,((0,0),(0,1))),axis=1)
                tag=f+'_'+str(plan.lam)
            else:
                x={'uniform':0.,'length05':.5,'length085':.85}[f]
                z=(flops(L)/UNIT)**(-x);z/=p@z
                pi=np.eye(M)[K-1]
                gamma=np.broadcast_to(live[:,None,:]/(L*z)[:,None,None],(len(L),M,M))
                tag=f
            prob=(p*z)[:,None]*pi
            mass=np.einsum('ihj,ij->ih',gamma,valid)
            vsq=np.einsum('ihj,ij->ih',gamma**2,valid)
            good=prob>0.
            assert abs(prob.sum()-1)<1.e-10 and abs((prob*mass).sum()-1)<1.e-10
            assert np.min(mass[good])>0 and gamma[good].min()>-1.e-11
            yield tag,prob[good],mass[good],t[good],C[good],vsq[good]

class Envelope:
    def __init__(self,p,m,n):
        p=np.asarray(p,float);m=np.asarray(m,float)
        ix=np.argsort(-m,kind='stable')
        assert (p>0).all() and abs(p.sum()-1)<1.e-9 and abs(p@m-1)<1.e-9
        p=p[ix]/p.sum()
        q=p*m[ix];q/=q.sum()
        self.p=x=np.cumsum(p)[:-1]
        self.q=np.cumsum(q)[:-1]
        self.r=y=np.cumsum(p[::-1])[-2::-1]
        self.s=np.cumsum(q[::-1])[-2::-1]
        self.n=n
        self.k=k=np.arange(n+1)/n
        # Use the lower tail to avoid cancellation for very large sets.
        self.large=x>.5
        self.bern=np.array([comb(n,l)*x**l*y**(n-l) for l in range(n+1)]).T
        self.bern/=self.bern.sum(1,keepdims=True)
        self.gap0=self.gap(0.,float(n))[0]
    def gap(self,a,b):
        g=np.minimum(b*self.k,1+a*(1-self.k))
        gap=np.where(self.large,self.bern@(1-g)-self.s,self.q-self.bern@g)
        i=int(np.argmax(gap))
        return max(0.,gap[i]),self.p[i],self.q[i],float(np.max(gap/np.minimum(self.p,self.r)))
    def bound(self,signed):
        if self.n==1:return None if self.gap0>1.e-10 else 1.
        if not signed and self.gap(0.,float(self.n))[3]>1.e-10:return None
        a=1.;b=2. if signed else float(self.n)
        def ok(t):return self.gap(t if signed else 0.,t)[3]<=1.e-11
        while not ok(b):
            b*=2
            if b>1.e7:raise ArithmeticError(self.n)
        for _ in range(46):
            x=.5*(a+b)
            if ok(x):b=x
            else:a=x
        return b
def main():
    DEST.mkdir(exist_ok=True,parents=True)
    dst=DEST/'rational.csv'
    if not dst.exists():write_table(dst,exact())
    rows=[]
    for split in ('train','test'):
        d=Segments(split)
        for tag,p,m,t,c,v in records(d):
            for n in (1,2,3,4,5,6,8,12,16,24,32):
                a=Envelope(p,m,n)
                gap,x,y,_=a.gap(0.,n)
                ns=a.bound(False);sg=a.bound(True)
                assert ns is None or sg<=ns+1.e-8
                if n>1:assert sg<=1+m.max()-m.min()+1.e-8
                row=dict(split=split,policy=tag,n=n,pmass=p.sum(),variance=p@(m-1.)**2,low=m.min(),high=m.max(),
                         nonnegative_bias=gap,forced_negative=gap if n>=2 else None,worst_P=x,worst_Q=y,
                         bounded_positive=ns,bounded_signed=sg,leaveout_cap=1.+m.max()-m.min() if n>=2 else None,
                         positive15=a.gap(0,1.5)[0],positive2=a.gap(0,2.)[0],signed15=a.gap(1.5,1.5)[0])
                rows.append(row)
                if split=='train' and n in (1,2,3,4,8):
                    print(tag,n,round(gap,7),round(ns,5) if ns else '-',round(sg,5) if sg else '-',flush=True)
    write_table(DEST/'real.csv',rows)
if __name__=='__main__':main()
