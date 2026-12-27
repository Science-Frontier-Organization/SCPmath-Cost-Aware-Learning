"""Verify a strict finite batch-size threshold vs all complete IID proposals.
Uses Python stdlib and integer/rational computations. The relaxed gamma proposal is untrusted.
"""
import json,csv,argparse,hashlib
from fractions import Fraction as F
from pathlib import Path
from itertools import groupby
from certificate_check import DEFAULT,work,U,M,show,sf,up,down,story_masses,certified_lower
if not __debug__:raise RuntimeError('Assertions required.')
DIR=DEFAULT/'switch'
FINE=10**32
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def price(mu,N,lam):
    sums=sum(x*sf(F(work(L)*(lam+L),U*L)) for L,x in mu.items())
    return F(sums,M*N)**2,F(sums+N,M*N)**2
def grid(t):return (*range(64,t,64),t)
def interval(row,S,mu,N):
    # For n=4, lam=1024. Check every attainable endpoint, including those absent in a witness.
    lo,hi,u,eta,v0=(F(row[k]) for k in ['lower','upper','u','eta','v0'])
    assert 0<lo<hi<=F(1,3) and u>=0 and eta<=0
    D=F(2,3)+2*hi
    slope=hi-4*v0/D
    assert slope>=0
    all_v=row['f']
    assert len(all_v)==len(mu)
    ratio=0
    minimum=10**30
    count=0
    cap={}
    for L,q in zip(mu,all_v):
        ts=grid(L)
        assert len(ts)==len(q) and all(type(k) is int for k in q)
        energy=F(0)
        last=0;prev=F(0)
        for t,m in zip(ts,q):
            v=F(m,S)
            if t not in cap:
                r=F(t,1024+t)
                g=r-lo
                right=F(work(t),U)+eta*g-3*u*u*(slope*g*g+2*v0*v0/D)
                cap[t]=r,u*g,right
            r,c,right=cap[t]
            if last:energy+=F(last*t,1024*(t-last))*(v-prev)**2
            slack=right-energy-r*(v-c)**2
            assert slack>=0,(lo,hi,L,t,show(slack))
            minimum=min(minimum,down(slack,10**24))
            last=t;prev=v
            count+=1
        ratio+=mu[L]*q[-1]
    bound=F(ratio,N*S)-u*(hi-lo)
    assert bound>0 and bound**2>F('29.1625')
    return lo,hi,bound**2,F(minimum,10**24),count

def upper(case,Q,mu,N):
    lam,n,rho,X=case['lam'],case['n'],F(case['rho']),case['law']
    assert (lam,n) in ((512,2),(1024,5)) and rho>0
    assert all(type(x) is int for row in X for x in row)
    assert all(l in mu and t in grid(l) and p>0 for l,t,p in X)
    assert sum(p for l,t,p in X)==Q
    assert [tuple(x[:2]) for x in X]==sorted({tuple(x[:2]) for x in X})
    assert {l for l,t,p in X if l==t}==set(mu)
    C=F(sum(work(t)*p for l,t,p in X),Q*U)
    inverse=sum(F(p*(lam+t),Q*t) for l,t,p in X)
    adjust=inverse/(n-1)-rho
    H=1+rho;low=high=0
    mean=0
    for l,it in groupby(X,key=lambda x:x[0]):
        group=list(it);z=sum(p for _,_,p in group)
        target=F(mu[l],N)
        factor=H+F(lam,l)
        value=F(0);previous=F(0);mass=F(0);rest=F(0)
        for _,t,p in group:
            moment=t/(lam+H*t)
            innovation=moment-previous
            rate=target*Q/z
            mass+=factor*innovation*rate
            value+=factor**2*innovation*target*rate
            rest+=F(p,Q)*(mass-1)**2
            previous=moment
            mean+=p*mass
            z-=p
        assert z==0
        value+=rest*adjust
        low+=down(value,FINE)
        high+=up(value,FINE)
    assert mean==Q
    return C*(F(low,FINE)-rho),C*(F(high,FINE)-rho),C,inverse
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--plan',type=Path,default=DIR/'plan.json')
    p.add_argument('--output',type=Path,default=DIR/'checked')
    opt=p.parse_args()
    data=json.loads(opt.plan.read_bytes())
    S=data['S'];Q=data['Q']
    assert type(S) is int and type(Q) is int and min(S,Q)>0
    mu,N=story_masses(data['hist'])
    assert data['hist']==json.loads((DEFAULT/'witness.json').read_bytes())['lengths']
    # n=1: arbitrary rho, since every realized total is 1.
    one=certified_lower(mu,N,'stop',512,F(5))[0]
    # n=4, b<=.225: 1/(3b) >= 40/27.
    small=certified_lower(mu,N,'stop',1024,F(40,27))[0]
    print('relaxations',show(one),show(small),flush=True)
    lower=small
    rows=[]
    frontier=F('.225')
    for i,row in enumerate(data['intervals']):
        lo,hi,bound,slack,num=interval(row,S,mu,N)
        assert lo==frontier
        frontier=hi
        lower=min(lower,bound)
        rows.append(dict(index=i,b_lo=row['lower'],b_hi=row['upper'],u=row['u'],eta=row['eta'],v0=row['v0'],
                 bound=show(bound),slack=show(slack,d=18),constraints=num))
        if (i+1)%25==0:print(i+1,show(frontier),show(lower),flush=True)
    assert frontier==F(1,3)
    horizons=[]
    for case in data['upper']:
        lam,n=case['lam'],case['n']
        low,hi,cost,inverse=upper(case,Q,mu,N)
        k0,k1=price(mu,N,lam)
        below=lower if lam==1024 else one
        assert hi<k0<=k1<below
        z=dict(lam=lam,threshold=n,known_lower=show(k0),known_upper=show(k1,True),prior_minimum=show(below),
                excess_min=show(below/k1-1),witness_min=show(low),witness_max=show(hi,True),
                advantage_min=show(1-hi/k0),work=show(cost,True),inverse=show(inverse,True))
        print(z,flush=True)
        horizons.append(z)
    assert sorted(x['lam'] for x in horizons)==[512,1024]
    report=dict(intervals=len(rows),endpoints=sum(r['constraints'] for r in rows),
          lam512_single_lower=show(one),lam1024_small_lower=show(small),lam1024_four_lower=show(lower),
          min_slack=min(r['slack'] for r in rows),proof=digest(opt.plan),verifier=digest(Path(__file__)),
          support=digest(Path(__file__).with_name('certificate_check.py')))
    print(report)
    opt.output.mkdir(parents=True,exist_ok=True)
    for path,items in [('partition',rows),('thresholds',horizons)]:
        with (opt.output/f'{path}.csv').open('x',encoding='utf8',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(items[0]))
            w.writeheader();w.writerows(items)
    with (opt.output/'result.json').open('x',encoding='utf8') as f:json.dump(report,f,indent=2)
if __name__=='__main__':main()
