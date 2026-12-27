"""Paired independent assessment of 24 training-set pilot policies and exact finite-directory costs.
Finite budget risk envelopes are distinct from resampling uncertainty.
"""
import math
import numpy as np
from pathlib import Path
from utils import read_json,write_json,write_table,hash_of
from stats_pair import critical
from causal_data import SEQ,M,Segments
from chain import solver,UNIT,COSTS
from causal_front import grouped,ratios,residual
DIR=SEQ/'grad'
REPS=6000
SEED=7650711
HEIGHT=COSTS[-1]/UNIT
PRIMARY='joint_100'
BUDGETS=(4096,16384,65536)
FEE=(0.,.01,.03,.05)
def designs(fit,te):
    n=len(fit['seeds'])
    w=np.ones((n,te.n))
    q=np.ones((n,te.n,M))
    pilot=np.zeros(n)
    yield 'full',w,q,q,pilot
    for p in [.5,.85]:yield f'cost_{p}',w*(te.actual[None,:]/UNIT)**(-p),q,q,pilot
    for a in (1,3):yield f'rr_{a}',w,q*np.minimum(1,np.sqrt(a/np.arange(1,M+1))),q,pilot
    for h in (1,2):yield f'anchor_{h}',w,q*(1-np.arange(M)//h*h/M),q,pilot
    for a in (.5,.75):yield f'ipw_{a}',w,q*np.where(np.arange(M)<2,1.,a),q,pilot
    for j,name in enumerate(fit['cases'].tolist()):
        K=te.K-1
        yield name,fit['w'][:,j][:,K],fit['q'][:,j][:,K],fit['beta'][:,j][:,K],fit['bills'][:,0]
def oracle(te,m,c,norm,pref,gf,gram,root_mass):
    K=te.K
    mass=te.targ
    p=te.P
    S=grouped(K,mass,norm)
    C=grouped(K,mass,c)
    ff=grouped(K,mass,pref)
    cross=grouped(K,mass,gf)
    lag=np.arange(M)<(np.arange(M)[:,None])
    beta=np.where(lag,np.clip(cross/np.maximum(ff,1.e-14),0.,3.),1.)
    d=np.where(lag,residual(S,ff,cross,beta),0.)
    w0,q0,lam0,v0=solver(p,S,d,C,m,.25,'full_only')
    w,q,L,v=solver(p,S,d,C,m,.25,'joint')
    raw=np.where(lag,residual(S,ff,cross,np.ones_like(ff)),0.)
    v1=solver(p,S,raw,C,m,.25,'joint')[-1]
    # Known group masses and a separate complete-sample quota per group. Continuous allocation.
    mean_group=np.zeros(M)
    for j in range(M):
        idx=K==j+1
        z=mass[idx]/p[j]
        mean_group[j]=z@gram[np.ix_(idx,idx)]@z
    within=np.maximum(0,S-mean_group)
    strat=(p@np.sqrt(C.sum(1)*within))**2
    # A still stronger unattainable oracle with per-outcome proposal weights.
    # The oriented scalar can have one sign everywhere. The zero-variance proposal
    # then exists analytically. Avoid dividing by a numerically tiny variance.
    from allocation import full
    upper=(mass@np.sqrt(np.maximum(norm,0)))**2
    assert upper>=m-1.e-10*max(upper,1.)
    if upper-m<=1.e-12*max(upper,1.e-12):
        extreme=0.
    else:
        extreme=full(mass,m,np.maximum(norm,1.e-18),c.sum(1),np.zeros_like(norm))[-1]
    return dict(oracle_K_full=v0,oracle_K_joint=v,oracle_K_raw=v1,
                oracle_stratified_cont=strat,oracle_individual_full=extreme,oracle_group_count=len(p))
def evaluate(te,z,fit,boot,sw,st,storage):
    K=te.K
    assert np.array_equal(K,z['K']) and np.array_equal(te.L,z['L']) and np.allclose(te.targ,z['p'])
    charge=te.increments(False)
    k=np.arange(M)
    live=k[None,:]<K[:,None]-1
    raw,selections,contrasts,ideal,all_stats=storage
    # p_holdout is normalized within the bootstrap directory. 0th value is actual data.
    for j,label in enumerate(z['metrics'].tolist()):
        key=dict(state=st,metric=label)
        G=z['dot'][j]
        S,FF,GF=ratios(G)
        cross=z['cross'][j]
        center=np.einsum('ij,ij->i',boot@cross,boot)
        assert np.all(center>=-1.e-8)
        ref=oracle(te,center[0],charge,S,FF,GF,cross,te.P)
        ideal.append(dict(**key,**ref))
        score={}
        bills={}
        costs={}
        for name,w,q,b,fees in designs(fit,te):
            assert np.min(q)>0 and np.max(np.diff(q,axis=2))<=1.e-9
            R=np.maximum(0,S[None,:,None]+b*b*FF-2*b*GF)*live[None,:,:]
            energy=S[None,:]+(R[:,:,:-1]*np.diff(1./q,axis=2)).sum(2)
            x=np.sum(charge[None,:,:]*q,axis=2)
            normal=boot@w.T
            work=boot@(w*x).T
            sec=boot@(energy/w).T
            var=normal*sec-center[:,None]
            cost=work/normal
            kappa=cost*var
            assert np.min(var)>0 and np.min(cost)>0
            combo=(sw*kappa).sum(1)
            score[name]=combo
            bills[name]=fees
            costs[name]=kappa[0].copy()
            for i,t in enumerate(fit['seeds']):
                raw.append(dict(**key,method=name,pilot_seed=int(t),pilot_charge=fees[i],
                        expected_cost=cost[0,i],variance=var[0,i],bias_sq=0.,kappa=kappa[0,i]))
            selections.append(dict(**key,method=name,initial_pilot=fees.mean(),mean_cost=cost[0].mean(),
                    mean_variance=var[0].mean(),kappa=combo[0],save_full=1-combo[0]/score['full'][0],
                    save_oracle_K=1-combo[0]/ref['oracle_K_full'],save_oracle_strata=1-combo[0]/ref['oracle_stratified_cont'],
                    sd=combo[1:].std(ddof=1)))
        refs=[a for a in score if not a.startswith(('joint_','residual_'))]
        trials=[a for a in score if a.startswith(('raw_','residual_','joint_','history_'))]
        for a in trials:
            for b in refs:
                if a==b:continue
                net=1-score[a]/score[b]
                row=dict(**key,method=a,reference=b,estimate=net[0],se=net[1:].std(ddof=1))
                contrasts.append((row,net))
                if a!=PRIMARY:continue
                # Guarantee on the finite mixture of recorded pilot policies. The opponent
                # is granted the fitted policy for free. All costs normalized by F(64).
                r=score[a][0]/score[b][0]
                for budget in BUDGETS:
                    for extra in FEE:
                        fees=bills[a]
                        price=1+extra
                        required=fees.max()+price*(3*HEIGHT+(budget+2*HEIGHT)*r)
                        necessary=fees.min()+price*(-2*HEIGHT+(budget-3*HEIGHT)*r)
                        paired=fees+price*(3*HEIGHT+(budget+2*HEIGHT)*costs[a]/costs[b])
                        upper=math.ceil(required*UNIT)/UNIT
                        lower=max(0.,math.floor(necessary*UNIT)/UNIT)
                        all_stats.append(dict(**key,method=a,reference=b,budget=budget,extra=extra,
                                  ratio=r,mean_pilot=fees.mean(),max_pilot=fees.max(),sufficient=upper,
                                  necessary=lower,save_lower=1-upper/budget,save_upper=1-lower/budget,
                                  paired_worst=1-paired.max()/budget,paired_mean=1-paired.mean()/budget,
                                  individually_profitable=np.mean(paired<budget)))
        if label in ('identity','direction'):print(st,label,[(k,round(1-x[0]/score['full'][0],4)) for k,x in score.items() if k in ['cost_0.85','history_100','raw_100','joint_100']],flush=True)

def main():
    lock=read_json(DIR/'pilot_lock.json')
    te=Segments('extra')
    rng=np.random.default_rng(SEED)
    n=len(lock['seeds'])
    w=rng.multinomial(te.N,np.full(te.N,1./te.N),REPS)
    s=rng.multinomial(n,np.full(n,1./n),REPS)
    sw=np.vstack([np.ones(n),s])/n
    weights=np.vstack([np.ones(te.N),w])[:,te.owner]*te.targ
    assert np.max(abs(weights.sum(1)-1))<1.e-9
    storage=tuple([] for _ in range(5))
    for st in (0,4096):
        f=DIR/f'pilotfit_{st}.npz'
        assert hash_of(f)==lock['files'][f.name]
        with np.load(f) as a:fit=dict(a)
        with np.load(DIR/f'extra_{st}.npz') as a:z=dict(a)
        evaluate(te,z,fit,weights,sw,st,storage)
    raw,table,contrasts,ideal,stats=storage
    mat=np.asarray([v for _,v in contrasts])
    est=mat[:,0]
    se=mat[:,1:].std(1,ddof=1)
    assert np.min(se)>1.e-13
    maxstat=np.max(abs((mat[:,1:]-est[:,None])/se[:,None]),0)
    crit=critical(maxstat,.975)
    rows=[]
    for i,(r,_) in enumerate(contrasts):
        lower,upper=np.quantile(mat[i,1:],[.025,.975])
        r.update(lo=est[i]-crit*se[i],hi=est[i]+crit*se[i],point_lo=lower,point_hi=upper)
        rows.append(r)
        if r['method']==PRIMARY and r['metric']=='identity' and r['reference'] in ['cost_0.85','history_100','raw_100','full']:
            print(r['state'],r['reference'],np.round([est[i],r['lo'],r['hi']],5))
    lookup={(r['state'],r['metric'],r['reference']):r['lo'] for r in rows if r['method']==PRIMARY}
    for r in stats:
        lo=lookup[r['state'],r['metric'],r['reference']]
        val=r['max_pilot']+(1+r['extra'])*(3*HEIGHT+(r['budget']+2*HEIGHT)*(1-lo))
        r['with_empirical_uncertainty']=1-val/r['budget']
    dest=SEQ/'holdout'
    dest.mkdir(exist_ok=False)
    for name,x in [('raw',raw),('policies',table),('oracle',ideal),('contrasts',rows),('finite',stats)]:
        write_table(dest/f'{name}.csv',x)
    write_json(dest/'inference.json',dict(seed=SEED,pairs=len(rows),steps=REPS,crit=crit,coverage=.975,
               stories=te.N,segments=te.n,pilots=n,maxcost=HEIGHT,main=PRIMARY))
    with (dest/'bootstrap.npz').open('xb') as h:
        np.savez_compressed(h,seeds=s.astype('u1'),stories=w.astype('u1'),values=mat)
if __name__=='__main__':main()
