"""Rational lower bounds on every token coefficient, or a strictly negative realized configuration.
Verifies sign of the exact optimal weights for the supplied rational endpoint laws.
"""
from certificate_check import (DEFAULT,F,U,M,D,story_masses,up,down,show,work,arrays,
                               interval,proof_error,ERR,A,sqrt_up)
from switch_check import digest,price
from collections import defaultdict
from itertools import groupby
from pathlib import Path
import json,csv,argparse
if not __debug__:raise RuntimeError('Assertions must be enabled.')
OUT=DEFAULT/'positive'
def bounds(raw,n,lam,step,Q,V,mu,N):
    assert step in (64,32,16) and 2<=n<=16 and lam in (512,1024)
    assert all(type(c) is int for row in raw for c in row)
    assert all(l in mu and (t==l or t%step==0) and 0<t<=l and p>0 and v>=0 for l,t,p,v in raw)
    assert [tuple(x[:2]) for x in raw]==sorted({tuple(x[:2]) for x in raw})
    assert {l for l,t,p,v in raw if t==l}==set(mu) and sum(p for l,t,p,v in raw)==Q
    # Extend the kernel product roundoff estimate of certificate_check to n<=16.
    extra=8*F(2**16,2**87)*(1+F(1025,A))
    assert proof_error()+extra<ERR/(1+ERR)
    values=arrays(raw,n,lam,Q,V)
    C=F(sum(work(t)*p for l,t,p,v in raw),Q*U)
    pr=[F(p*t,Q*(lam+t)) for l,t,p,v in raw]
    mean=sum(pr);least=min(pr)
    factor=n*F(512,512+lam)/((n-1)*mean)
    chain=defaultdict(F)
    edge_max=F(0)
    low_shift=min(F(lam+t,t)-F(v,V) for l,t,p,v in raw)
    all_bound=F(100);example=F(100)
    for l,group in groupby(raw,key=lambda z:z[0]):
        g=list(group);mass=sum(i[2] for i in g)
        last=old=0
        prefix=F(10**9)
        for _,t,p,v in g:
            if last:
                edge=F(mass*last*t*(v-old),lam*(t-last)*Q*V)
                chain[l,t]+=edge
                chain[l,last]-=edge
                edge_max=max(edge_max,F(lam*last*Q,mass*t*(t-last)))
            f=F(t*v-last*old,V*(t-last))
            prefix=min(prefix,f)
            gap=(prefix-F(v,V))/lam
            all_bound=min(all_bound,gap+(F(v,V)+low_shift)/(lam+t))
            repeated=gap+F(1,t)
            if repeated<example:example=repeated;test=(l,t,p)
            old=v;last=t;mass-=p
        assert mass==0
    target=error=energy=0
    for l,t,p,v in raw:
        j,m,s=values[t]
        h=F(v,V);q=F(p,Q);r=F(t,lam+t)
        t0=F(mu[l],N) if t==l else F(0)
        b=t0-n*q*r*j
        e=b-chain[l,t]-(n-1)*q*r*(m*h-s)
        db=n*q*r*interval(j)
        de=db+(n-1)*q*r*(interval(m)*h+interval(s))
        target+=down(n*q*j+(b+e)*h,D)
        error+=up(n*q*interval(j)+(db+de)*h,D)+1
        energy+=up((abs(e)+de)**2/(q*r),D)
    xi=F(energy,D)*factor
    lo=C*F(target-error,D)
    hi=C*(F(target+error,D)+xi)
    # Center the potential error under P*r. The Laplacian controls both each node and
    # the increment from an endpoint to its preceding observed interval.
    node_radius=sqrt_up(xi*factor/least)
    jump=sqrt_up(xi*edge_max)
    delta=(4*node_radius+jump)/lam
    safe=all_bound-delta
    fail=example+(2*node_radius+jump)/lam
    kind='nonnegative' if safe>=0 else ('negative' if fail<0 else 'uncertain')
    L,t,p=test
    ref=price(mu,N,lam)[0]
    return dict(lam=lam,n=n,grid=step,classification=kind,all_lower=show(safe,d=13),
           specific_upper=show(fail,True,13),repeat_L=L,repeat_t=t,repeat_mass=show(F(p,Q),d=15),
           event_probability=show(F(p,Q)**n,d=75),approx_lower=show(all_bound,d=13),
           uncertainty=show(delta,True,13),risk_lo=show(lo),risk_hi=show(hi,True),
           minimum_gain=show(1-hi/ref),max_energy=show(xi,True,22),node_radius=show(node_radius,True,12))
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--output',type=Path,default=OUT/'checked')
    args=p.parse_args()
    aux=OUT/'plan.json';one=DEFAULT/'witness.json';two=DEFAULT/'mesh'/'plan.json'
    data=json.loads(aux.read_bytes())
    source=json.loads(one.read_bytes())
    mesh=json.loads(two.read_bytes())
    assert data['main']==digest(one) and data['mesh']==digest(two)
    assert all(type(s[key]) is int and s[key]==source[key]>0 for s in [data,mesh] for key in ['Q','V'])
    mu,N=story_masses(source['lengths'])
    cases=[(case['law'],case['n'],case['lam'],64) for case in source['cases'] if case['kind']=='stop']
    cases.extend([(case['law'],4,1024,case['step']) for case in mesh['cases']])
    cases.extend([(case['law'],case['n'],case['lam'],64) for case in data['cases']])
    rows=[];by={}
    for raw,n,lam,step in cases:
        result=bounds(raw,n,lam,step,data['Q'],data['V'],mu,N)
        print(lam,n,step,result['classification'],result['all_lower'],result['specific_upper'],
                 result['risk_hi'],result['minimum_gain'],flush=True)
        rows.append(result);by[lam,n,step]=result
    assert len(by)==len(rows)
    for key in [(512,2,64),(1024,5,64),(1024,4,32),(1024,4,16)]:
        assert by[key]['classification']=='nonnegative' and F(by[key]['minimum_gain'])>0
    args.output.mkdir(exist_ok=True,parents=True)
    with (args.output/'signs.csv').open('x',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    with (args.output/'verified.json').open('x',encoding='utf8') as h:
        json.dump(dict(items=len(rows),signs=[r['classification'] for r in rows],input=digest(aux),
              verifier=digest(Path(__file__)),kernel=digest(Path(__file__).with_name('certificate_check.py'))),h,indent=2)
if __name__=='__main__':main()
