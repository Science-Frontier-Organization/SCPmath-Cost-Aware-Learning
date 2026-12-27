"""Sensitivity to a bias allowance, new paired sample replay and fixed-price strata.
Keep the original hard-cap sensitivity tables intact.
"""
from count_hard import case,frontier,mixture
from countlaw import DEST
from utils import write_table,table,write_json
from chain import flops
from fractions import Fraction as F
from statistics import NormalDist
import numpy as np
SEED=720954
N=65536
def bias(n0,menu,u,D):
    # Same bounded gap, linear translation equivariance, unbiasedness no longer imposed.
    rows=[]
    for n,m,r,l,k in menu:
        z=1-l/(2*(k+D))
        rows.append((r-l*l/(4*(k+D)),n,m,z))
    complete=min(q for q in rows if q[1]==q[2]) if any(q[1]==q[2] for q in rows) else None
    return min(rows+[(u/n0+D,n0,0,0.)]),complete
def analytic():
    rows=[]
    for row in table(DEST/'hard.csv'):
        a,c,B=[int(row[k]) for k in ('a','c','B')]
        u,b,d,D=[F(row[k]) for k in ('u','beta','d','D2')]
        n0,t,geo=frontier(a,c,B,u,b,d)
        best,_=bias(n0,t,u,D)
        # Even if the maximal-n entry for a given m has n>m, all-complete is feasible.
        m0=B//(a+c)
        full=(u*b*b+d)/m0
        l=2*(d-u*b*(1-b))/m0
        v=(d+u*(1-b)**2)/m0+D
        fb=full-l*l/(4*v)
        assert best[0]<=fb<=full
        rows.append(dict(a=a,c=c,B=B,u=u,b=b,d=d,D2=D,full=float(full),full_biased=float(fb),
                    det_unbiased=float(F(row['deterministic'])),mixed=float(row['optimum']),
                    min_biased=float(best[0]),n=best[1],m=best[2],z=best[3],better_mixed=int(float(row['optimum'])<float(fb)-1.e-10)))
    return rows
def replay():
    rng=np.random.default_rng(SEED)
    # Paired 16-dimensional skew innovations, unit first-stage variance, residual variance .36.
    # Save all primitive inputs including the randomized menu choice.
    pi=rng.random(N)
    f=(rng.exponential(size=(N,6,16))-1.)/4
    e=(rng.exponential(size=(N,6,16))-1.)*(.6/4)
    path=DEST/'hard_replay.npz'
    if not path.exists():
        with path.open('xb') as q:np.savez_compressed(q,f=f,e=e,pi=pi,seed=SEED)
    with np.load(path) as q:
        for key,v in [('pi',pi),('f',f),('e',e)]:assert np.array_equal(q[key],v)
    results=[]
    for D in (F(0),F(1,100),F(1,10),F(1,2),F(1),F(2),F(41,20),F(3)):
        z=case(3,7,20,F(1),F(4,5),F(9,25),D)
        gap=np.zeros(16);gap[0]=np.sqrt(float(D))
        # EF=0, EG=gap. Only the estimator formula sees the realized observations.
        g=.8*f+e+gap
        full=g[:,:2].mean(1)
        def out(n,m,x):
            a=f[:,:n].mean(1)*(1.-.2*x)
            if m:a+=x*(g[:,:m]-.8*f[:,:m]).mean(1)
            return a
        chosen=pi<z['prob']
        v=np.where(chosen[:,None],out(z['n1'],z['m1'],z['z1']),out(z['n2'],z['m2'],z['z2']))
        err=lambda a:((a-gap)**2).sum(1)
        diff=2*(err(full)-err(v))
        gains=diff.mean()
        se=diff.std(ddof=1)/N**.5
        k=NormalDist().inv_cdf(1-.05/2/8)
        t=float((gains-z['gain'])/se) if se else 0.
        results.append(dict(D2=D,design=z['gain'],mc=gains,se=se,lo=gains-k*se,hi=gains+k*se,z=t,
                    arm1=chosen.mean(),max_bias=abs(v.mean(0)-gap).max(),
                    max_price=max(3*z['n1']+7*z['m1'],3*z['n2']+7*z['m2'])))
    return results
def cap():
    # Use the same paid length for every example within K, including the masked final padding.
    # The frozen test moments set an oracle performance limit; no change to training sampling.
    from count_real import TAGS,METRICS,gather
    results=[];pools=[]
    for st in TAGS:
        observed=list(gather(st))
        for h in (1,2,3,4,6,8,12,16,32):
            for r in observed:
                if not r['h']:continue
                k=r['K'];j=r['h'];v=r['v']
                a=flops(64*j);c=flops(64*k)-a
                u=r['u']/v
                b=r['cov']/r['u']
                d=1.-u*b*b
                D=r['shift']/v
                n0,menu,geo=frontier(a,c,h*(a+c),u,b,d)
                y=mixture(n0,menu,u,D)
                bb,_=bias(n0,menu,u,D)
                results.append(dict(state=st,metric=r['metric'],K=k,cut=j,h=h,r=d,s=c/(a+c),D=D,
                           det=1.-geo[2]*h,mixed=1.-y['optimum']*h,biased=1.-bb[0]*h,
                           n=geo[0],m=geo[1],critical=geo[4],**y))
            for met in METRICS:
                rr=[v for v in results if (v['state'],v['metric'],v['h'])==(st,met,h)]
                raw=[v for v in observed if v['metric']==met and not v['h']]
                weight=np.array([i['v']*i['factor'] for i in raw])
                rho=weight/weight.sum()
                # One h-equivalent block per group, even if group sizes or variances are uneven.
                # Minimize the total MSE over the choice of cut in each group separately.
                items={}
                for key in ('det','mixed'):
                    val=np.array([max([0.]+[v[key] for v in rr if v['K']==z['K']]) for z in raw])
                    items[key]=rho@val
                pools.append(dict(state=st,metric=met,h=h,det=items['det'],mixed=items['mixed'],
                         extra=(items['mixed']-items['det'])/(1.-items['det'])))
    return results,pools
def main():
    a=analytic()
    b=replay()
    print('MC',[(str(r['D2']),np.round([r[k]*100 for k in ('design','mc','lo','hi')],4).tolist()) for r in b],flush=True)
    print('biased',next(r for r in a if r['a']==3 and r['B']==20 and r['b']==F(4,5) and r['D2']==F(1,10)))
    c,d=cap()
    for v in d:
        if v['state']=='causal' and v['metric']=='identity':print(v['h'],np.round([100*v[k] for k in ('det','mixed','extra')],5))
    for k,x in [('bias',a),('paired',b),('cap',c),('cap_pooled',d)]:write_table(DEST/f'hard_{k}.csv',x)
if __name__=='__main__':main()
