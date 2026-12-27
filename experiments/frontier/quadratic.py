"""Exact minimax quadratic experiment and an SGD propagation stress test.
Costs are abstract observation units. Arithmetic, not simulated wall time, defines the oracle.
"""
import math,itertools
import numpy as np
from utils import OUT,write_table,write_json,ratio,best
from finite import lattice

A,B=3,7
FULL=A+B
H=np.array([1.,16.])
MU=np.array([.8,.6])
HORIZON=4800
PAIRS=(('slow','fast'),('fast','slow'),('equal','equal'))
R=(.1,.4,.7,.85,.95)
SEED=64199
DRAWS=8192
def variances(x,r):
    mix={'slow':np.array([.99,.01]),'fast':np.array([.01,.99]),'equal':np.array([.5,.5])}
    return np.stack([(1-r)*mix[x[0]],r*mix[x[1]]])
def best_counts(bill,v):
    n=bill//FULL
    m=np.arange(1,n+1)
    k=(bill-B*m)//A
    risk=v[0]/k+v[1]/m
    j=np.argmin(risk)
    return k[j],m[j],risk[j]
def cost_to_target(v,full_n):
    target=sum(v)/full_n
    lo=FULL-1
    hi=full_n*FULL
    while hi-lo>1:
        mid=(lo+hi)//2
        if best_counts(mid,v)[2]>target+1.e-16:lo=mid
        else:hi=mid
    k,m,c=best_counts(hi,v)
    assert hi==k*A+m*B
    return hi,k,m,c
def summaries(bill,v):
    n=bill//FULL
    V=v.sum(0)
    ve=v.sum(1)
    vh=v@(1/H)
    tau=vh[1]/vh.sum()
    ke,me,_=best_counts(bill,ve)
    kh,mh,opt=best_counts(bill,vh)
    base=vh.sum()/n
    cost,k,m,res=cost_to_target(vh,n)
    return dict(budget=bill,n=n,int_threshold=float(lattice(bill,A,FULL)[2]),
                euclidean_ratio=ve[1]/ve.sum(),loss_ratio=tau,
                euclidean_prefix=ke,euclidean_audits=me,
                grad_relative=n*((1-ve[1]/ve.sum())/ke+ve[1]/ve.sum()/me),
                terminal_if_euclidean=n*((1-tau)/ke+tau/me),
                prefix=kh,audits=mh,full_excess=base/2,opt_excess=opt/2,
                excess_ratio=opt/base,cost_matched=cost,matched_prefix=k,matched_audits=m,
                matched_ratio=res/base,matched_saving=1-cost/(n*FULL))

def gaussian_means(rng,counts):
    # Aggregate exactly by independent increments of disjoint sets of observations.
    # Draw common samples for all methods up to the shorter length in each layer.
    counts=np.asarray(counts,int)
    idx,rev=np.unique(counts,return_inverse=True)
    z=rng.normal(size=(len(idx),DRAWS,2))
    S=np.cumsum(z*np.sqrt(np.diff(np.r_[0,idx]))[:,None,None],axis=0)
    return S[rev]/counts[:,None,None]
def verify_minimax(rng,v,row):
    ns=[row['n'],row['euclidean_prefix'],row['prefix'],row['matched_prefix']]
    ms=[row['n'],row['euclidean_audits'],row['audits'],row['matched_audits']]
    z=gaussian_means(rng,ns)*np.sqrt(v[0])+gaussian_means(rng,ms)*np.sqrt(v[1])
    losses=np.sum(z*z/H,2)/2
    target=row['full_excess']*np.array([1.,row['terminal_if_euclidean'],row['excess_ratio'],row['matched_ratio']])
    zscore=np.abs((losses.mean(1)/target-1)*np.sqrt(DRAWS)/np.sqrt(2))
    assert zscore.max()<6.
    return losses,zscore.max()

def rates(T):
    base=np.arange(T)/T
    for peak in [.0125,.025,.04,.055,.075,.095,.11,.122]:
        for label,s in [('flat',np.ones(T)),('cos',.02+.98*(1+np.cos(np.pi*base))/2),
                        ('inv',1/(1+7*base))]:
            yield label,peak,peak*s

def bridge(rate):
    # Backward sensitivity per stage plus deterministic error.
    z=(1-rate[:,None]*H)
    after=np.concatenate([np.cumprod(z[::-1],0)[-2::-1],np.ones((1,2))])
    coeff=(after*rate[:,None])**2*H
    offset=np.sum((np.prod(z,0)*MU)**2/H)/2
    return coeff,offset
def strategy(rate,bill,v,kind):
    if kind=='full':
        n=bill//FULL
        return np.full((len(rate),2),n)
    n,pairs,_=lattice(bill,A,FULL)
    candidates=np.array(pairs)
    risk=(1/candidates)@v
    coeff,_=bridge(rate)
    if kind=='static':
        i=np.argmin(risk@coeff.sum(0))
        return np.tile(candidates[i],(len(rate),1))
    if kind=='trace':
        i=np.argmin(risk.sum(1))
        return np.tile(candidates[i],(len(rate),1))
    if kind=='dynamic':
        return candidates[np.argmin(coeff@risk.T,axis=1)]
    raise KeyError(kind)
def recursion(rate,km,v):
    # Each theta update is independent noise given the history. Bias and variance propagated separately.
    diff=-MU/H
    sig=np.zeros(2)
    out=[]
    for t,(a,n) in enumerate(zip(rate,km)):
        diff*=1-a*H
        sig=(1-a*H)**2*sig+a*a*((1/n)@v)
        out.append((t+1,(H@(diff*diff))/2,(H@sig)/2))
    return np.array(out)
def sgd(v,meta):
    grid=[]
    curves=[]
    methods=('full','trace','static','dynamic')
    chosen={}
    for n in (1,2,3,4,6,8,10,12,16,20,24,30,40):
        T=HORIZON//(n*FULL)
        assert T*n*FULL==HORIZON
        for sched,peak,rate in rates(T):
            coeff,det=bridge(rate)
            for kind in methods:
                km=strategy(rate,n*FULL,v,kind)
                noise=np.sum(coeff*((1/km)@v))/2
                total=int(km.sum(0)@[A,B])
                assert total<=HORIZON and (km[:,0]>=km[:,1]).all() and km.min()>0
                row=dict(**meta,method=kind,steps=T,full_equivalents=n,lr=peak,schedule=sched,
                      paid=total,deterministic=det,stochastic=noise,terminal=det+noise)
                grid.append(row)
                if kind not in chosen or det+noise<chosen[kind][0]['terminal']:chosen[kind]=(row,rate,km)
    results=[]
    for kind,(row,rate,km) in chosen.items():
        path=recursion(rate,km,v)
        assert abs(path[-1,1:].sum()-row['terminal'])<1.e-10
        ratio=row['terminal']/chosen['full'][0]['terminal']
        results.append(dict(**row,relative=ratio))
        spent=km@[A,B]
        for k,stage in enumerate(path):
            curves.append(dict(**meta,method=kind,step=k+1,lr=rate[k],prefix=km[k,0],complete=km[k,1],
                         cumulative=spent[:k+1].sum(),bias_contrib=stage[1],noise_contrib=stage[2],loss=stage[1]+stage[2]))
    return results,grid,curves,chosen

def paired_run(rng,v,plans):
    """Couple two independent Gaussian streams indexed by paid samples, across arbitrary schedules."""
    # Draw contiguous prefixes of two streams. Scale by group covariance. Means reset by update.
    cap=max(np.max(km.sum(0)) for _,_,km in plans.values())
    T=2048
    losses=np.zeros((len(plans),T))
    for j in range(0,T,256):
        raw=rng.normal(size=(2,cap,256,2))
        raw*=np.sqrt(v)[:,None,None,:]
        S=np.pad(raw.cumsum(1),((0,0),(1,0),(0,0),(0,0)))
        for i,(row,rate,km) in enumerate(plans.values()):
            end=np.cumsum(km,0)
            start=end-km
            err=np.zeros((len(rate),256,2))
            for q in range(2):
                inc=S[q,end[:,q]]-S[q,start[:,q]]
                err+=inc/km[:,q,None,None]
            theta=np.zeros((256,2))
            for eps,a in zip(err,rate):theta-=a*(theta*H-MU-eps)
            losses[i,j:j+256]=((theta-MU/H)**2)@H/2
    targets=np.array([x[0]['terminal'] for x in plans.values()])
    Z=abs(losses.mean(1)-targets)/(losses.std(1,ddof=1)/np.sqrt(T))
    assert Z.max()<6.
    return losses,Z.max()

def main():
    out=OUT/'quad'
    out.mkdir(parents=True,exist_ok=True)
    summaries_all=[]
    comps=[]
    curves=[]
    grid=[]
    risks=[]
    mm=[]
    rng=np.random.default_rng(SEED)
    z=0.
    for pair,r in itertools.product(PAIRS,R):
        v=variances(pair,r)
        meta=dict(prefix_axis=pair[0],residual_axis=pair[1],r=r)
        for bill in [40,43,400,4000]:
            row=dict(**meta,**summaries(bill,v))
            losses,err=verify_minimax(rng,v,row)
            z=max(z,err)
            row.update(max_z=err)
            summaries_all.append(row)
            mm.append(losses)
        result,tab,crv,pls=sgd(v,meta)
        losses,err=paired_run(rng,v,pls)
        z=max(z,err)
        for a,b in zip(result,losses):
            a.update(mc=b.mean(),mc_se=b.std(ddof=1)/np.sqrt(len(b)))
        comps.extend(result)
        curves.extend(crv)
        grid.extend(tab)
        risks.append(losses)
        print(pair,r,'terminal ratios',np.round([a['relative'] for a in result],4),flush=True)
    write_table(out/'frontier.csv',summaries_all)
    write_table(out/'sgd.csv',comps)
    write_table(out/'tuning.csv',grid)
    write_table(out/'curves.csv',curves)
    with (out/'replays.npz').open('xb') as f:
        np.savez_compressed(f,means=np.stack(mm),sgd=np.stack(risks))
    write_json(out/'design.json',dict(full=FULL,prefix=A,H=H,mean=MU,seed=SEED,draws=DRAWS,
               budget=HORIZON,sgd_draws=2048,max_mc_z=z,rows_minimax=len(mm),rows_sgd=len(risks),
               ordering='means in frontier.csv order [full,euclidean,optimal,matched]. sgd every 4 rows of sgd.csv'))
    print('max mc z',z)
if __name__=='__main__':main()
