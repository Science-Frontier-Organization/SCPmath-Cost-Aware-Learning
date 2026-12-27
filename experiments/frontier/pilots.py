"""Paid calibration in the 500 populations. Exact post-calibration risks conditional on fitted rules.
No synthetic conditional mean, true variance, or unobserved answer is supplied to fit().
"""
import numpy as np
from synthetic import P,A,ENVS,BUDGET,DIM,params,PROFILES
from allocation import joint,full
from utils import write_table,write_json,OUT
from pathlib import Path
import argparse, time

PILOTS=(2,8,24,64)
REPS=160
SEED=20261227
def squared(x):
    return np.sum(x*x,axis=-1)
def stats(x):
    return np.sum(np.var(x,axis=2,ddof=1),axis=-1)
def spherical(rng,shape):
    return (2.*rng.integers(0,2,size=shape,dtype=np.int8)-1.)/np.sqrt(DIM)
def batched(m,S,a,c,d,floor=.125):
    # Vectorized certificate construction, compare with scalar solver in run().
    def policy(lam):
        u=m[:,None]+lam[:,None]*a
        v=lam[:,None]*c
        q=np.where(d>=S,1.,np.clip(np.sqrt(d*u/(np.maximum(1.e-30,S-d)*v)),floor,1))
        w=np.sqrt((S+(1/q-1)*d)/(u+v*q))
        return w,q
    lo=np.zeros(len(m))
    hi=np.max(S/a,axis=1)*100
    for _ in range(46):
        mid=(lo+hi)/2
        w,q=policy(mid)
        take=w@P>1
        lo=np.where(take,mid,lo)
        hi=np.where(take,hi,mid)
    w,q=policy(hi)
    assert abs(w@P-1).max()<1.e-7
    w/=np.sum(w*P,1,keepdims=True)
    return w,q

def count_alloc(vf,vr,C,budget,only_full=False):
    # v arrays are estimated within-stratum variances. Stage 1=prefix F; stage 2=R=G-F.
    # If the second slope is larger, pool both stages before allocating.
    mask=vf/A < vr/C
    if only_full:mask[:]=True
    pooled=(vf+vr)/(A+C)
    z1=P*np.sqrt(np.where(mask,pooled,vf/A))
    z2=P*np.sqrt(np.where(mask,pooled,vr/C))
    scalar=budget/(z1@A+z2@C)
    # Reserve one full example for all groups if the continuous rule demands tiny counts.
    # Always feasible for these designs.
    need=(np.minimum(z2,z1)*scalar[:,None]<1).any(1)
    scalar[need]=(budget-(A+C).sum())/(z1@A+z2@C)[need]
    k=(z1*scalar[:,None]).astype(int)+need[:,None]
    m=(z2*scalar[:,None]).astype(int)+need[:,None]
    assert (k>=m).all() and m.min()>=1
    # Integer fill. Feasible moves include a whole trajectory even at k=m.
    free=budget-k@A-m@C
    ix=np.arange(len(k))
    for j in range(800):
        if np.max(free)<(min(A+C) if only_full else min(A))-1e-9:break
        f=P**2*vf/(k*(k+1))
        r=P**2*vr/(m*(m+1))
        gain=np.column_stack([f/A,r/C,(f+r)/(A+C)])
        legal=np.column_stack([np.broadcast_to(True,k.shape),m<k,np.broadcast_to(True,k.shape)])
        if only_full:legal[:,:10]=False
        bills=np.r_[A,C,A+C]
        legal&=bills<=free[:,None]+1e-9
        if not legal.any():break
        eligible=legal.any(1)
        s=np.argmax(np.where(legal,gain,-1.),axis=1)
        k[ix,s%5]+=eligible&((s<5)|(s>=10))
        m[ix,s%5]+=eligible&(s>=5)
        free=budget-k@A-m@C
    assert free.min()>-1e-7 and (k>=m).all()
    return k,m

def fit(x,f,C,budget):
    # Cost group proportions are cheap metadata and the deterministic prices are
    # learned exactly on the first complete sample in each group.
    res=x-f
    s=squared(x).mean(2)
    b=res.mean(2)
    d=stats(res)
    vf=stats(f)
    vg=stats(x)
    g=(x.mean(2)*P[None,:,None]).sum(1)
    mean=squared(g)
    # Numerical protection in nearly degenerate tiny pilots.
    mean=np.minimum(mean,.999*(np.sqrt(s)@P)**2)
    floor=np.maximum(1.e-12,.002*(vg@P)[:,None])
    s=np.maximum(s,floor)
    d=np.maximum(0.,d)
    wf,_=batched(mean,s,A,C,d,1.)
    wr,q=batched(mean,s,A,C,d)
    k0,m0=count_alloc(vg*.5,vg*.5,C,budget,True)
    k,m=count_alloc(vf,d,C,budget)
    return b,wf,wr,q,k0,m0,k,m,vg,vf,d,(mean,s)

def one_case(key,pid,base):
    tag,signal,noise,delta=key
    C,mu,v=params(*key)
    L=C+A
    S=squared(mu)+v
    n0=pid
    pilot=n0*L.sum()
    remain=BUDGET-pilot
    assert remain>0
    x,f=base
    x=x[:,:,:n0]
    f=f[:,:,:n0]
    b,wf,wr,q,k0,m0,k,m,vg,vf,d,(mm,s)=fit(x,f,C,remain)
    # Verify vector optimization using an independent scalar implementation.
    w1,qq,_,_=joint(P,mm[0],s[0],A,C,d[0])
    assert abs(w1-wr[0]).max()<1.e-6 and abs(qq-q[0]).max()<1.e-6
    V0=P@S-1.
    # True moments used for evaluation only. Stratum means never go to fit().
    defect=delta*v+squared(b-.4*mu)
    vftrue=(1-delta)*v
    vrtrue=delta*v
    full_known=(P@np.sqrt(L*v))**2
    nested_known=(P@np.where(delta<C/L,
                 np.sqrt(A*vftrue)+np.sqrt(C*vrtrue),np.sqrt(L*v)))**2
    # Fixed pilot mixture weight uses a homoscedastic reference model, known costs & p only.
    ap=(P@np.sqrt(L))**2/remain
    alpha=ap/(ap+(P@P)/n0)
    pilot_var=np.sum(P**2*v)/n0
    names=[]
    mse=[]
    actual=[]
    def append(name,r,bill):
        names.append(name)
        mse.append(alpha**2*pilot_var+(1-alpha)**2*r)
        actual.append(pilot+bill)
    for name,weight,prob in [('pilot_is',wf,np.ones_like(wf)),('pilot_joint',wr,q)]:
        spend=(weight*(A+C*prob))@P
        n=np.floor(remain/spend)
        sig=((S+(1/prob-1)*defect)/weight)@P-1
        append(name,sig/n,n*spend)
    for name,num,vis in [('pilot_strata',k0,m0),('pilot_nested',k,m)]:
        r=(vftrue/num+vrtrue/vis)@(P**2)
        append(name,r,num@A+vis@C)
    risk=np.stack(mse,1)
    spent=np.stack(actual,1)
    assert (risk>0).all() and np.max(spent)<BUDGET+1.e-7
    assert np.min(risk[:,3])>=nested_known/BUDGET-1e-9
    assert np.min(risk[:,2])>=full_known/BUDGET-1e-9
    # A matched full-only option with length metadata (uniform hypothesized group variance).
    flatz=np.ones((1,5))
    const_k,_=count_alloc(flatz*.5,flatz*.5,C,BUDGET,True)
    flat_risk=np.sum(P**2*v/const_k)
    bench=min(flat_risk,V0/(BUDGET/10),risk[:,0].mean(),risk[:,2].mean())
    med=risk.mean(0)
    improvement=1-med[3]/med[2]
    oracle_improvement=1-med[3]/(full_known/BUDGET)
    # Monte Carlo SE over calibration randomness only. Test risk integrates the new draws.
    residual=(risk[:,3]-(med[3]/med[2])*risk[:,2])/med[2]
    se=residual.std(ddof=1)/np.sqrt(REPS)
    record=dict(cost=tag,signal=signal,noise=noise,delta=delta,n0=n0,n_pilot=5*n0,
                pilot_charge=pilot,alpha=alpha,
                pilot_is=med[0],pilot_joint=med[1],pilot_strata=med[2],pilot_nested=med[3],
                flat_strata=flat_risk,full=V0/(BUDGET/10),best_feasible_full=bench,
                net_vs_strata=improvement,mc_se=se,net_vs_feasible=1-med[3]/bench,
                net_vs_oracle_full=oracle_improvement,mc_se_oracle=risk[:,3].std(ddof=1)/np.sqrt(REPS)*BUDGET/full_known,
                net_joint_vs_is=1-med[1]/med[0],oracle_full=full_known/BUDGET,
                oracle_nested=nested_known/BUDGET)
    packed=np.column_stack([risk,spent,wf,wr,q,k0,k,m])
    return record,packed

def main():
    RDIR=OUT/'synth'
    raw=RDIR/'pilots'
    raw.mkdir(exist_ok=True,parents=True)
    rec=[]
    keys=list(__import__('itertools').product(PROFILES,PROFILES,(.05,.2,.5,.8,1.)))
    for sid,(signal,noise,delta) in enumerate(keys):
        target=raw/(str(sid).zfill(3)+'.npz')
        if target.exists():
            with np.load(target) as a:rec.extend(a['summary'].tolist())
            continue
        t0=time.perf_counter()
        rng=np.random.default_rng([SEED,sid])
        _,mu,v=params('A',signal,noise,delta)
        shape=(REPS,5,max(PILOTS),DIM)
        u=spherical(rng,shape)*np.sqrt((1-delta)*v[:,None,None])
        y=spherical(rng,shape)*np.sqrt(delta*v[:,None,None])
        base=mu[:,None,:]+u+y,.6*mu[:,None,:]+u
        logs=[]
        sub=[]
        for tag in 'ABCD':
            for n0 in PILOTS:
                record,packed=one_case((tag,signal,noise,delta),n0,base)
                logs.append(packed)
                sub.append(record)
        with target.open('xb') as f:
            np.savez_compressed(f,raw=np.stack(logs),summary=np.array([__import__('json').dumps(r) for r in sub]))
        rec.extend(sub)
        if sid%10==0:print(sid,'seconds',time.perf_counter()-t0,flush=True)
    rec=[__import__('json').loads(r) if isinstance(r,str) else r for r in rec]
    assert len(rec)==2000
    write_table('synth/paid.csv',rec)
    write_json('synth/paid_protocol.json',dict(seed=SEED,pilots=PILOTS,draws=REPS,budget=BUDGET,
              per_file='cost A-D outer, pilot n0 inner',columns='MSE contributions[is,joint,strata,nested], bills[4], wf[5], wr[5], q[5], k0[5], k[5], m[5]'))
    for k in PILOTS:
        rows=[r for r in rec if r['n0']==k]
        print(k,'net vs strong',np.round(np.quantile([r['net_vs_oracle_full'] for r in rows],[.05,.5,.95]),4))
if __name__=='__main__':main()
