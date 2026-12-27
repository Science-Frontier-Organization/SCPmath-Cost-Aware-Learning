"""Exact rare-event compensation for nonnegative marginal weights, including unseen batches.
Only rational arithmetic. Rebuild the coefficient and energy bound independently from the plan.
"""
from positive_check import bounds,DEFAULT,OUT,digest
from certificate_check import F,story_masses,show
from pathlib import Path
import json,argparse,csv
from collections import Counter

def convolve(hist,count,limit):
    dist=[1]+[0]*(limit-1)
    for j in range(count):
        tmp=[0]*limit
        for k,w in hist.items():
            if k>=limit:continue
            for i in range(limit-k):
                if dist[i]:tmp[i+k]+=w*dist[i]
        dist=tmp
    return dist
def verify_gate(X,Q,V,n,lam,sign,factor,limit):
    # A plan gets assigned an integer lower bound on 1 - r (v + min_y (1/r_y - v_y)).
    rad=F(sign['node_radius'])
    worst=F(sign['all_lower'])
    rmax=F(512,lam+512)
    a=min(F(lam+t,t)-F(v,V) for _,t,p,v in X)
    codes=[];hist=Counter()
    minmass=n
    for l,t,p,v in X:
        r=F(t,t+lam)
        w=r*(a+F(v,V))
        minmass=min(minmass,w-2*r*rad)
        s=max(0,int((1-w-2*r*rad)*factor//1))
        codes.append(s)
        hist[s]+=p
    assert minmass>0 and sum(hist.values())==Q and min(hist)==0
    bins=convolve(hist,n-1,limit)
    bad=F(sum(bins),Q**(n-1))
    assert 0<bad<1 and min(bins)>=0
    safe=worst+F(limit,factor)/(n*rmax*(lam+512))
    lowest=min(minmass/512,(safe-n*bad)/(1-bad))
    assert lowest>0
    price=F(sign['risk_hi'])/(1-bad)
    row=dict(grid=factor,cutoff=limit,min_mass=show(minmass,d=12),
          probability=show(bad,True,22),exception_bound=show(n*bad,True,22),
          relative_penalty=show(bad/(1-bad),True,22),safe_weight=show(safe,d=14),weight_lower=show(lowest,d=14),
          product_upper=show(price,True,13))
    return row,codes,bad
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--output',type=Path,default=OUT/'repair')
    opt=p.parse_args()
    src=OUT/'plan.json'
    plans=json.loads(src.read_bytes())
    file=DEFAULT/'witness.json'
    assert plans['main']==digest(file)
    mu,N=story_masses(json.loads(file.read_bytes())['lengths'])
    case=next(z for z in plans['cases'] if z['lam']==512 and z['n']==16)
    X=case['law'];Q=plans['Q'];V=plans['V']
    sign=bounds(X,16,512,64,Q,V,mu,N)
    assert sign['classification']=='negative'
    rows=[]
    for scale,limit in [(10,7),(20,14),(50,33),(100,66),(500,330),(1000,660)]:
        row,codes,bad=verify_gate(X,Q,V,16,512,sign,scale,limit)
        rows.append(row)
        print(row,flush=True)
    assert bad<F(1,10**14)
    opt.output.mkdir(exist_ok=True,parents=True)
    with (opt.output/'bounds.csv').open('x',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    with (opt.output/'gate.json').open('x',encoding='utf8') as f:
        json.dump(dict(plan=digest(src),program=digest(Path(__file__)),source=digest(Path(__file__).with_name('positive_check.py')),
           lam=512,n=16,codes=codes,scale=scale,limit=limit,bad_num=bad.numerator,bad_den=bad.denominator,
           sign=sign),f,indent=2)
if __name__=='__main__':main()
