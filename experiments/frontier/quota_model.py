"""Fixed-directory prefix predictions from observed lengths. Development and confirmation.
The decision function design() consumes metadata only. Evaluation is a separate function.
"""
from catalog_eval import Directory,METRICS,SCHEMES,Planner
from catalog_inverse import budget_for,full_at,FRACS
from causal_data import Segments,SEQ,M
from chain import UNIT,flops
from quotas import risk
from hard_catalog import hard_cap
from utils import ROOT,table,read_json,write_json,write_table,hash_of
import numpy as np,time,itertools,argparse
from pathlib import Path
from types import SimpleNamespace

ROOT_RUN=SEQ/'replication'
BASE=ROOT_RUN/'prior'
SPEC=ROOT/'docs'/'目录先验复核约定.md'
STATES=('causal','initial','reset64')
LAM=(0,128,256,512,1024,2048)
FAM=('prefix','complete_K','complete_mass','complete_fine')

def methods():
    for a in (0.,.5,1.):
        for u in LAM:yield 'prefix','fine',a,u
    for scheme in SCHEMES:
        for a in (*np.linspace(0.,1.,18).tolist(),.5):yield 'complete_'+scheme,scheme,a,0

def working(p,a,u):
    d=p.d
    L=d.L.astype(float)[:,None]
    T=np.minimum(L,64*np.arange(1,M+1))
    q=p.rho2[:,None]/L**a
    prior=p.mean(q)
    fg=p.mean(q*T/L)
    ff=fg.copy() if u==0 else p.mean(q*T*(u+T)/(L*(u+L)))
    b=fg/ff
    residual=np.clip(prior+ff*b*b-2.*b*fg,0.,None)*p.live
    V=np.c_[prior,residual]*p.mult[:,None]
    assert np.min(b)>=1.-1.e-11 and np.diff(b,axis=1).max()<1.e-10
    return V,b

def weights(beta,n):
    """Entry [s,h,j] equals weight on observed block j for a sample ending at h.
    Includes the 1/n_j denominator but no stratum or story factors.
    """
    g,k=n.shape
    shift=(beta-np.c_[np.zeros(g),beta[:,:-1]])/n
    cs=np.cumsum(shift,axis=1)
    A=beta/n
    return np.tril(cs[:,:,None]-cs[:,None,:]+A[:,None,:])

def batch_guard(beta,n,K,d):
    # Conservative sufficient condition even after reducing the final count on an overflow.
    # Interpolate with the raw prior to keep every weight nonnegative.
    ids=np.arange(len(K))
    rescued=n-d[:,None]*(np.arange(M)[None,:]>=K[:,None]-1)
    assert (rescued>0).all() and (np.diff(rescued,axis=1)<=0).all()
    low=weights(beta,rescued)[ids,K-1,0]
    scale=np.ones(len(K))
    bad=low<0.
    scale[bad]=(1.-1.e-10)/(1.-n[bad,0]*low[bad])
    corrected=1.+scale[:,None]*(beta-1.)
    verify=[]
    for v in (n,rescued):
        A=weights(corrected,v)
        counts=v-np.c_[v[:,1:],np.zeros(len(K))]
        assert np.min(counts)>=0.
        assert np.min(A)>-1.e-10
        assert np.max(abs(np.sum(A*counts[:,:,None],axis=1)-1.))<1.e-9
        verify.append(float(A[ids,K-1,0].min()))
    return corrected,scale,min(verify)

def design(p,spec,frac):
    start=time.perf_counter()
    name,scheme,a,lam=spec
    isfull=name!='prefix'
    V,b=working(p,a,lam)
    c=p.prices['expected']
    h=Planner(p.N,c,V,isfull)
    n=h.integer(frac*h.maxbill)
    assert n.min()>=1 and np.all(n<=p.N[:,None])
    inc=p.d.increments(False)
    last=[inc[ix,p.K[k]-1] for k,ix in enumerate(p.ix)]
    if not isfull:
        plan=hard_cap(p.K,n,c,last)
    else:
        # No overflow truncation for any complete baseline, even on rare events.
        assert np.all(n==n[:,:1])
        cap=sum(np.sort(p.d.actual[ix])[-int(n[k,0]):].sum()/UNIT for k,ix in enumerate(p.ix))
        plan=dict(expected=h.price(n),top=cap,cap=cap,penalty=np.zeros(len(n)),
            p_overflow=0.,d=np.zeros(len(n),int))
    corrected,scale,wmin=batch_guard(b,n,p.K,plan['d'])
    assert np.all(corrected>=1.-1.e-10) and np.allclose(corrected[~p.live],1.)
    work={key:plan[key] for key in ('expected','cap','top','p_overflow')}
    about=dict(family=name,scheme=scheme,alpha=a,lam=lam,frac=frac,starts=int(n[:,0].sum()),
          completes=int(n[:,-1].sum()),census=h.maxbill,clamps=int((scale<1.).sum()),
          min_scale=scale.min(),min_weight=wmin,dropped=int(plan['d'].sum()),**work)
    raw=dict(n=n,d=plan['d'],beta=corrected,beta0=b,scale=scale,penalty=plan['penalty'])
    about['plan_sec']=time.perf_counter()-start
    return about,raw

def score(pops,cv,about,raw,split,state,j,tag):
    p=pops[about['scheme']]
    V=p.residual(raw['beta'])
    out=[]
    for m,metric in enumerate(METRICS):
        v=V[m]
        base=risk(v,raw['n'],p.N)
        extra=raw['penalty']@v[np.arange(len(p.K)),p.K-1]
        target=base+extra
        assert target>=-1.e-10
        def oracle(value,with_cv):
            return min((budget_for(cv[sc][2,m] if with_cv else pop.S[m],pop.N,pop.prices['expected'].sum(1),value),sc)
                       for sc,pop in pops.items())
        expected,_=oracle(base,False)
        cap,which=oracle(target,False)
        aux,aux_which=oracle(target,True)
        at=min(full_at(t.S[m],t.N,t.prices['expected'].sum(1),about['cap']) for t in pops.values())
        assert aux<=cap+1.e-4
        out.append(dict(state=state,split=split,rule=tag,index=j,metric=metric,**about,
            mse=base,extra=extra,bound=target,expected_reference=expected,hard_reference=cap,reference_scheme=which,
            oracle_aux=aux,aux_scheme=aux_which,save_expected=1.-about['expected']/expected,
            save_plain=1.-about['top']/expected,save_cap=1.-about['cap']/cap,
            save_aux=1.-about['cap']/aux,gain_risk=1.-target/at if at>1.e-13 else None))
    return out

def common_inputs():
    return [SPEC,ROOT_RUN/'protocol.json',ROOT_RUN/'primary.json',ROOT/'quota_model.py',ROOT/'quotas.py',
        ROOT/'hard_catalog.py',ROOT/'catalog_eval.py',ROOT/'catalog_inverse.py',ROOT/'catalog_extract.py',
        ROOT/'replication_report.py',ROOT/'catalog_replicate.py',ROOT/'causal_data.py',ROOT/'chain.py']

def develop():
    from replication_report import prepare
    tr=Segments('test')
    masks=np.arange(tr.n)
    data=[]
    for st in STATES:
        with np.load(ROOT_RUN/f'scatter_{st}.npz') as z:
            pops,cv=prepare(tr,masks,'all',z)
        data.append((st,pops,cv))
    logs=[];records=[];specs=list(methods());dump={}
    assert len(specs)==75 and len(set(specs))==75
    cache={}
    for j,spec in enumerate(specs):
        t0=time.perf_counter()
        p=Directory(tr,data[0][1][spec[1]].g)
        assert not hasattr(p,'G')
        about,raw=design(p,spec,.60)
        for k,v in raw.items():dump[f'{j}_{k}']=v
        current=[]
        for st,pops,cv in data:
            current.extend(score(pops,cv,about,raw,'all',st,j,'grid'))
        logs.extend(current)
        r=[v for v in current if v['metric'] in ('identity','diagonal')]
        assert len(r)==6
        row=dict(index=j,**about,min_save=min(v['save_cap'] for v in r),min_aux=min(v['save_aux'] for v in r),
             min_expected=min(v['save_expected'] for v in r),primary=r[0]['save_cap'])
        records.append(row)
        if spec==('prefix','fine',.5,0):
            old=read_json(ROOT_RUN/'primary.json')
            for k in ('expected','cap','top','starts','completes','save_expected','save_cap','mse'):
                assert abs(old[k]-r[0][k])<1.e-8,(k,old[k],r[0][k])
        if j<18 or j%10==0:print(j,spec,round(100*row['min_save'],4),round(100*row['primary'],4),
                                          round(time.perf_counter()-t0,3),flush=True)
    picks={k:max((v for v in records if v['family']==k),key=lambda v:v['min_save'])['index'] for k in FAM}
    picks.update(raw=specs.index(('prefix','fine',.5,0)),published_prior=specs.index(('prefix','fine',.5,512)))
    assert len(logs)==900
    write_table(BASE/'grid.csv',records)
    write_table(BASE/'dev.csv',logs)
    with (BASE/'dev_plans.npz').open('xb') as h:np.savez_compressed(h,**dump)
    deps=common_inputs()+[BASE/'grid.csv',BASE/'dev.csv',BASE/'dev_plans.npz']+[ROOT_RUN/f'scatter_{st}.npz' for st in STATES]
    write_json(BASE/'selection.json',dict(picks=picks,specs=[specs[i] for i in picks.values()],
        inputs={f.relative_to(ROOT).as_posix():hash_of(f) for f in deps}))
    print(picks)
    for k,i in picks.items():print(k,specs[i],records[i]['min_save'],records[i]['primary'])

def smoke():
    """Exhaustive random prefix assignments plus a forced rarer secondary draw."""
    rng=np.random.default_rng(911225)
    tests=[];worst=0.
    for j in range(48):
        N=int(rng.integers(3,7))
        k=int(rng.integers(2,6))
        n=np.sort(rng.integers(1,N+1,k))[::-1].copy()
        n[-1]=min(n[-2],max(n[-1],2))
        n=np.r_[n,np.repeat(n[-1],M-k)]
        W=np.sort(rng.uniform(1.,6.,k-1))[::-1]
        beta=np.r_[W,np.ones(M-k+1)]
        d=int(rng.integers(0,n[-1]))
        b,f,t=batch_guard(beta[None],n[None],np.array([k]),np.array([d]))
        data=rng.normal(size=(N,k,5));truth=data.sum(1).mean(0)
        for rem in (0,d):
            count=n.copy();count[k-1:]-=rem
            A=weights(b,count[None])[0,:k,:k]
            size=count[:k]-np.r_[count[1:k],0]
            coeff=np.zeros((N,k))
            coeff[:count[0]]=A[np.repeat(np.arange(k),size)]
            g=data-data.mean(0)
            G=np.einsum('ikm,ilm->kl',g,g)/(N-1)
            direct=(np.einsum('ij,jk,ik->',coeff,G,coeff)-G.sum()/N)
            F=np.arange(k)
            res=1.-(F[None,:]<np.arange(k)[:,None])*np.r_[0,b[0,:k-1]][:,None]
            V=np.einsum('ij,jk,ik->i',res,G,res)
            calc=V@np.diff(np.r_[1./N,1./count[:k]])
            perms=np.array(list(itertools.permutations(range(N))))
            z=np.einsum('abc,pab->pc',data,coeff[np.argsort(perms,1)])
            bias=np.max(abs(z.mean(0)-truth))
            exact=np.square(z-truth).sum(1).mean()
            err=max(abs(exact-calc),abs(calc-direct),bias)
            worst=max(worst,err)
            assert err<1.e-9 and t>-1.e-10
            tests.append(dict(j=j,N=N,k=k,removed=rem,err=err,min_weight=t,scale=f[0],permutations=len(perms)))
    print('checks',len(tests),'permutations',sum(r['permutations'] for r in tests),'worst',worst,flush=True)
    write_table(BASE/'tests.csv',tests)

if __name__=='__main__':
    BASE.mkdir(parents=True,exist_ok=True)
    a=argparse.ArgumentParser()
    a.add_argument('action',choices=['smoke','develop'])
    globals()[a.parse_args().action]()
