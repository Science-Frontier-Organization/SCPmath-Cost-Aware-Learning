"""Integer batch-size mixtures on a frozen population, allowing the full menu to change proposal and n."""
from utils import read_json,write_json,write_table,table,hash_of,OUT
from collections import namedtuple
from itertools import product
from bisect import bisect_right
import numpy as np
from math import inf
BASE=OUT/'causal'/'effects'
CENTER=BASE/'centers'/'results.csv'
PAIR=BASE/'balance'/'real_gradient'
PART=PAIR/'decomposed.csv'
DEST=PAIR/'hull'
CAND=('effects_512','effects_1024')
Arm=namedtuple('Arm','name method start price a b')
Point=namedtuple('Point','p y a i')

def methods():
    # Each non-anticipative rule has expected work n*price and risk (a+b/(n-1))/(n*price).
    x=table(CENTER)
    y=table(PART)
    states=sorted(set((v['state'],v['metric']) for v in x))
    for st,m in states:
        a=[];z={}
        for t in x:
            if (t['state'],t['metric'])!=(st,m) or t['source']=='train192':continue
            if t['source']=='momentum' and t['model']=='uniform':continue
            arm=Arm(t['model'],t['source'],1,float(t['bill']),float(t['product']),0.)
            z[(arm.name,arm.method)]=arm.a
            a.append(arm)
        for t in y:
            if (t['state'],t['metric'])!=(st,m):continue
            arm=Arm(t['method'],t['rule'],2,float(t['bill']),float(t['limit']),float(t['extra_at_two']))
            assert abs(float(t['uncentered'])-z[(arm.name,'zero')])<2.e-8
            assert arm.a>0. and arm.b>=-1.e-9
            a.append(arm._replace(b=max(0.,arm.b)))
        yield st,m,[v for v in a if v.name in CAND],[v for v in a if v.name not in CAND]

def product_at(arm,n):
    assert n>=arm.start
    return arm.a+(arm.b/(n-1) if n>1 else 0.)
def point(arm,n):
    p=arm.price*n
    return Point(p,product_at(arm,n)/p,arm,n)
def crossing(a,full,tolerance):
    # Strict inequality in t=1/(n-1). Include time cost overhead proportional to sample work.
    low,top=-inf,inf
    for v in full:
        c=v.a-(1+tolerance)*a.a
        b=(1+tolerance)*a.b-v.b
        if b>0:top=min(top,c/b)
        elif b<0:low=max(low,c/b)
        elif c<=0:low=inf
    ok=low<top and top>0. and low<1.
    first=last=None
    if ok:
        first=max(2,int(np.floor(1./top))+2)
        if low>0:last=int(np.ceil(1./low))
        if last is not None and first>last:first=last=None
    for n in range(2,181):
        value=(1+tolerance)*product_at(a,n)
        comp=min(product_at(v,n) for v in full)
        in_set=first is not None and n>=first and (last is None or n<=last)
        if abs(value-comp)>1.e-10*max(value,comp):assert (value<comp)==in_set
    return first,last
def hull(arms,N):
    rows=sorted(point(v,i) for v in arms for i in range(v.start,N+1))
    h=[]
    for z in rows:
        if h and z.y>=h[-1].y:continue
        while len(h)>1:
            a,b=h[-2:]
            if (b.y-a.y)*(z.p-b.p)<(z.y-b.y)*(b.p-a.p):break
            h.pop()
        h.append(z)
    assert all(u.p<v.p and v.y<u.y for u,v in zip(h,h[1:]))
    return h,rows
def interpolate(h,u,way):
    x=[v.p if way=='price' else -v.y for v in h]
    goal=u if way=='price' else -u
    if goal<x[0]:return None
    j=bisect_right(x,goal)
    assert j<len(x)
    f=(goal-x[j-1])/(x[j]-x[j-1])
    a,b=h[j-1:j+1]
    intercept=a.p+(b.p-a.p)*a.y/(a.y-b.y)
    return a,b,f,(1-f)*a.p+f*b.p,(1-f)*a.y+f*b.y,intercept

def report():
    N=640
    cross=[];hulls=[];detail=[]
    error=0.;min_slack=inf
    for state,metric,cand,full in methods():
        h,rows=hull(full,N)
        low=min(v.price for v in full)*(N+1)
        core=dict(state=state,metric=metric)
        for j,pt in enumerate(h):
            hulls.append(dict(**core,node=j,p=pt.p,mse=pt.y,arm=pt.a.name,rule=pt.a.method,n=pt.i))
        for arm in cand:
            meta=dict(**core,method=arm.name,rule=arm.method)
            for extra in (0.,.01,.03,.05):
                first,last=crossing(arm,full,extra)
                cross.append(dict(**meta,extra=extra,first=first,last=last,
                            exists=first is not None,unbounded=(last is None and first is not None)))
            for n in (2,3,4,5,6,7,8,12,16,32,64,128):
                t=point(arm,n)
                match=min((point(q,n) for q in full),key=lambda z:z.p*z.y)
                result=dict(**meta,n=n,cost=t.p,mse=t.y,product=t.p*t.y,match=match.a.name,
                            matched_rule=match.a.method,gain_same_n=1.-t.p*t.y/(match.p*match.y))
                for label,u in (('price',t.p),('error',t.y)):
                    # If the desired MSE is already met at the minimum feasible cost, use that endpoint.
                    if label=='error' and t.y>=h[0].y:sol=(h[0],h[0],0.,h[0].p,h[0].y,h[0].p)
                    else:sol=interpolate(h,u,label)
                    assert sol is not None
                    a,b,f,p,y,at=sol
                    # Any omitted n>N point has a price above the zero of this supporting line.
                    assert at<low
                    min_slack=min(min_slack,low-at)
                    if a!=b:
                        error=max(error,abs((p if label=='price' else y)/u-1.))
                    for tag,q in [('a',a),('b',b)]:
                        result[label+'_'+tag]=q.a.name+'_'+q.a.method
                        result[label+'_'+tag+'_n']=q.i
                    result[label+'_pB']=f
                    result[label+'_work']=p
                    result[label+'_risk']=y
                    result[label+'_zero']=at
                    result[label+'_gain']=1.-(t.y/y if label=='price' else t.p/p)
                assert result['error_gain']*result['price_gain']>=-1.e-9
                detail.append(result)
                if metric in ('identity','direction') and arm.name=='effects_512' and arm.method=='positive' and n in (4,8,16):
                    print(state,metric,n,'product, MSE, inverse',np.round(100*np.array([result[k] for k in ('gain_same_n','price_gain','error_gain')]),3))
    # All previous product calculations agree with the direct comparison.
    prev={(v['state'],v['metric'],v['method'],v['rule'],int(v['n'])):float(v['vs_best'])
                           for v in table(PAIR/'comparisons.csv')}
    overlap=0
    for v in detail:
        if v['rule'] not in ('positive','signed'):continue
        key=tuple(v[k] for k in ('state','metric','method','rule','n'))
        error=max(error,abs(v['gain_same_n']-prev[key]))
        overlap+=1
    assert len(prev)==overlap==len(detail)//2 and error<1.e-9
    DEST.mkdir(exist_ok=False)
    for key,rows in [('same_n',cross),('points',hulls),('front',detail)]:write_table(DEST/(key+'.csv'),rows)
    write_json(DEST/'tests.json',dict(N=N,comparisons=len(detail),bands=len(cross),relative_error=error,
         min_gap_price=min_slack,sources=[hash_of(v) for v in (CENTER,PART,__file__)]))
if __name__=='__main__':report()
