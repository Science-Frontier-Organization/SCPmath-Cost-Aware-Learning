"""Integer and rational audit of the 32-token and 16-token plans; all token endpoints for n<=3."""
from certificate_check import (DEFAULT,F,U,M,D,story_masses,sf,flo,cei,up,down,show,work,
                               arrays,interval,proof_error)
from switch_check import digest,price
from pathlib import Path
from collections import defaultdict
from itertools import groupby
import json,csv,argparse
if not __debug__:raise RuntimeError('Assertions must be enabled.')
BASE=DEFAULT/'mesh'
def unit_lower(mu,N,gamma):
    # Relaxed all-integer-endpoint price at rho=1/(2 r_max)=3/2.
    lam=1024;rho=F(3,2);b=1+rho
    assert gamma>0
    mass=spend=count=0
    for l,weight in mu.items():
        B=b+F(lam,l)
        stats=[];first=F(0);old=F(0)
        for t in range(1,l+1):
            a=work(t)-work(t-1)
            y=B*B*t/(lam+b*t)
            first=max(first,y/(rho+gamma*F(work(t),U)))
            stats.append((t,a,y-old))
            old=y
        assert old==B
        h=sf(first);mass+=weight*h
        excess=F(0)
        for j,c,e in reversed(stats):
            s=gamma*F(c,U)
            w=h if j==1 else min(h,sf(e/s))
            excess+=e-(s+(rho if j==1 else 0))*F(w*w,M*M)
            assert w>0 and excess>=0
            spend+=weight*w*c
            count+=1
    assert mass>=N*M
    return flo(gamma*F(spend,U*mass)**2),count

def witness(case,Q,V,mu,N):
    n=4;lam=1024
    grid,X=case['step'],case['law']
    assert grid in (16,32) and all(type(a) is int for row in X for a in row)
    assert all(l in mu and 0<t<=l and (t==l or t%grid==0) and p>0 and v>=0 for l,t,p,v in X)
    assert sum(p for l,t,p,v in X)==Q and [tuple(row[:2]) for row in X]==sorted({tuple(row[:2]) for row in X})
    assert {l for l,t,p,v in X if t==l}==set(mu)
    values=arrays(X,n,lam,Q,V)
    C=F(sum(p*work(t) for l,t,p,v in X),Q*U)
    mean_r=sum(F(p*t,Q*(lam+t)) for l,t,p,v in X)
    chain=defaultdict(F)
    for l,group in groupby(X,key=lambda z:z[0]):
        g=list(group);mass=sum(i[2] for i in g)
        l0=t0=w0=0
        for _,t,p,w in g:
            if t0:
                edge=F(mass*t0*t*(w-w0),lam*(t-t0)*Q*V)
                chain[l,t]+=edge
                chain[l,t0]-=edge
            t0=t;w0=w;mass-=p
        assert mass==0
    target=error=penalty=0
    for l,t,p,w in X:
        # Evaluate b and b-Lv. J, E[r2/R|x], E[r2*v2/R|x] are separate positive integrals.
        q=F(p,Q);v=F(w,V);r=F(t,t+lam)
        j,a,b=values[t]
        moment=F(mu[l],N) if t==l else F(0)
        rhs=moment-n*q*r*j
        delta=rhs-chain[l,t]-(n-1)*q*r*(a*v-b)
        eps1=n*q*r*interval(j)
        eps2=eps1+(n-1)*q*r*(v*interval(a)+interval(b))
        target+=down(n*q*j+(rhs+delta)*v,D)
        error+=up(n*q*interval(j)+(eps1+eps2)*v,D)+1
        penalty+=up((abs(delta)+eps2)**2/(q*r),D)
    # Complete-graph bound of section 24, with r_max=1/3.
    rem=F(penalty,D)*F(4,9)/mean_r
    low=flo(C*F(target-error,D))
    hi=cei(C*(F(target+error,D)+rem))
    assert 0<low<=hi and hi-low<F(1,10000)
    return low,hi,C,rem
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--plan',type=Path,default=BASE/'plan.json')
    p.add_argument('--output',type=Path,default=BASE/'checked')
    opt=p.parse_args()
    data=json.loads(opt.plan.read_bytes())
    mu,N=story_masses(json.loads((DEFAULT/'witness.json').read_bytes())['lengths'])
    Q,V=data['Q'],data['V']
    assert type(Q) is int and type(V) is int and min(Q,V)>0
    B0,B1=price(mu,N,1024)
    lower,k=unit_lower(mu,N,F(data['gamma']))
    assert lower>B1
    print('all token grid lower',show(lower),'all full upper',show(B1,True),'constraints',k,flush=True)
    eps=proof_error()
    rows=[]
    for case in data['cases']:
        low,hi,C,res=witness(case,Q,V,mu,N)
        assert hi<B0
        row=dict(step=case['step'],n=4,lam=1024,known_lower=show(B0),known_upper=show(B1,True),
            all_grid_three_lower=show(lower),achieved_lower=show(low),achieved_upper=show(hi,True),
            work=show(C,True),kernel_eps=show(eps,True,12),penalty_upper=show(res*C,True,16),
            savings_lower=show(1-hi/B0),extra_cost_max_lower=show(B0/hi-1))
        rows.append(row)
        print(row,flush=True)
    assert sorted(x['step'] for x in rows)==[16,32]
    opt.output.mkdir(parents=True,exist_ok=True)
    with (opt.output/'results.csv').open('x',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    with (opt.output/'audit.json').open('x',encoding='utf8') as f:
        json.dump(dict(grid_constraints=k,verifier=digest(Path(__file__)),plan=digest(opt.plan),
            kernel=digest(Path(__file__).with_name('certificate_check.py')),
            prices=digest(Path(__file__).with_name('switch_check.py'))),f,indent=2)
if __name__=='__main__':main()
