"""An unknown law: no group information beyond non-arrival until the revealed outcome.
Stage times are on a known clock. Fit and optional guard see only fully paid pilot data.
"""
from pathlib import Path
import numpy as np,itertools,time,json
from synthetic import P,A,params,PROFILES,BUDGET,DIM,DELTA,tail_rule
from pilots import spherical
from utils import write_table,write_json,OUT
NREP=256
SEED=513312
PILOT=(16,64,128)

def fit(levels,ix,x):
    n=len(ix)
    counts=np.bincount(ix,minlength=5)
    # Empirical center with a pseudocount per possible time for tail calibration.
    center=x.mean(0)
    energy=np.sum((x-center)**2,axis=1)
    sums=np.bincount(ix,energy,minlength=5)
    d=(sums+max(energy.mean(),1e-8))/(n+5)
    freq=(counts+1.)/(n+5)
    work=np.diff(np.r_[0.,levels])*np.cumsum(freq[::-1])[::-1]
    q=np.maximum(.10,tail_rule(d,work))
    # Two independently defined safeguards: refuse to exclude poorly covered bins;
    # preserve monotonicity by also raising all earlier survival probabilities.
    limited=np.where(counts<2,1.,q)
    qg=np.maximum.accumulate(limited[::-1])[::-1]
    return center,q,qg
def benchmark(tag,signal,noise,delta,ix,obs):
    C,mu,v=params(tag,signal,noise,delta)
    T=A+C
    maxT=T[-1]
    assert BUDGET-128*maxT>3*maxT
    work=np.diff(np.r_[0.,T])*np.cumsum(P[::-1])[::-1]
    m=P@mu
    V=P@(v+np.sum((mu-m)**2,1))
    full=V*(P@T)
    ref_lo=full/(BUDGET+2*maxT)
    ref_hi=full/(BUDGET-3*maxT)
    rec=[]
    pilotraw=[]
    for count in PILOT:
        pred=[fit(T,j[:count],x[:count]) for j,x in zip(ix,obs)]
        b,q,qg=(np.array(u) for u in zip(*pred))
        cost0=np.sum(T[ix[:,:count]],axis=1)
        residual=v+np.sum((mu[None,:,:]-b[:,None,:])**2,axis=-1)
        for name,qp in [('raw',q),('guarded',qg)]:
            # Evaluate only: distribution moments and true residuals, independent post-pilot draws.
            unit=qp@work
            var=V+((1/qp-1)*residual)@P
            remaining=BUDGET-cost0
            k=var*unit
            risk_hi=k/(remaining-3*maxT)
            risk_lo=k/(remaining+2*maxT)
            lower=1-risk_hi/ref_lo
            upper=1-risk_lo/ref_hi
            mid=1-(k/remaining)/(full/BUDGET)
            rec.append(dict(cost=tag,signal=signal,noise=noise,delta=delta,method=name,n0=count,
                    bill=cost0.mean(),post_cost=unit.mean(),post_var=var.mean(),nominal=mid.mean(),
                    mean_lower=lower.mean(),mean_upper=upper.mean(),lower_mc_se=lower.std(ddof=1)/np.sqrt(NREP),
                    upper_mc_se=upper.std(ddof=1)/np.sqrt(NREP),
                    fraction_certified=(lower>0).mean(),fraction_certain_loss=(upper<0).mean(),
                    p01_lower=np.quantile(lower,.01),worst_lower=lower.min()))
            pilotraw.append(np.column_stack([qp,cost0,unit,var,mid,lower,upper]))
    return rec,np.stack(pilotraw)

def main():
    t0=time.perf_counter()
    results=[]
    dest=OUT/'synth'/'hidden'
    dest.mkdir(parents=True,exist_ok=True)
    for sid,(signal,noise,delta) in enumerate(itertools.product(PROFILES,PROFILES,DELTA)):
        path=dest/f'{sid:03}.npz'
        if path.exists():
            with np.load(path) as z:results.extend(json.loads(str(z['summary'])))
            continue
        rng=np.random.default_rng([SEED,sid])
        ix=rng.choice(len(P),size=(NREP,max(PILOT)),p=P)
        _,mu,v=params('A',signal,noise,delta)
        sh=(*ix.shape,DIM)
        obs=mu[ix]+np.sqrt(v[ix])[:,:,None]*(np.sqrt(1-delta)*spherical(rng,sh)+np.sqrt(delta)*spherical(rng,sh))
        raw=[]
        rec=[]
        for tag in 'ABCD':
            rows,arr=benchmark(tag,signal,noise,delta,ix,obs)
            rec.extend(rows)
            raw.append(arr)
        results.extend(rec)
        with path.open('xb') as f:
            np.savez_compressed(f,indices=ix.astype(np.uint8),raw=np.stack(raw),summary=json.dumps(rec))
        if sid%10==0:print(sid,time.perf_counter()-t0,flush=True)
    assert len(results)==3000
    write_table('synth/unknown.csv',results)
    write_json('synth/unknown_protocol.json',dict(seed=SEED,n=PILOT,replications=NREP,budget=BUDGET,
       tensor='cost A-D, pilot size then [raw,guarded], replication, [p1..p5,pilot_cost,unit,variance,nominal,lower,upper]'))
    for k in ('raw','guarded'):
        for tag in 'ABCD':
            rows=[r for r in results if r['n0']==128 and r['method']==k and r['cost']==tag]
            print(k,tag,np.round(np.quantile([r['mean_lower'] for r in rows],[0,.5,1]),4))
if __name__=='__main__':main()
