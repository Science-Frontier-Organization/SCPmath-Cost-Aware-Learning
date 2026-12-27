"""Preserve all original pilot draws bit-for-bit, audit integrated risks and add uncertainty."""
import itertools,json,math,time
from statistics import NormalDist
import numpy as np
import pilots as pp,hidden as hh
from synthetic import A,P,DIM,params,PROFILES,BUDGET,DELTA
from utils import table,write_table,write_json,OUT
from stats_pair import holm,binom
DIR=OUT/'synth'
CACHE=DIR/'pilot_inputs'
NTEST=2000*6+3000*2
CRIT=NormalDist().inv_cdf(1.-.05/(2*NTEST))

def bounds(x,y):
    x=np.asarray(x);b=x.mean()/np.mean(y)
    se=((x-b*y)/np.mean(y)).std(ddof=1)/np.sqrt(len(x))
    return 1-b,1-b-CRIT*se,1-b+CRIT*se
def load_draws(i):
    # The generative variables are stored losslessly, not just the random seed.
    rg=np.random.default_rng([pp.SEED,i])
    u=rg.integers(0,2,(2,pp.REPS,5,max(pp.PILOTS),DIM),dtype='i1')
    r=np.random.default_rng([hh.SEED,i])
    a=r.choice(len(P),size=(hh.NREP,max(hh.PILOT)),p=P)
    z=r.integers(0,2,(2,*a.shape,DIM),dtype='i1')
    f=CACHE/f'{i:03}.npz'
    if not f.exists():
        with f.open('xb') as h:np.savez_compressed(h,paid=np.packbits(u,axis=-1),wait=np.packbits(z,axis=-1),ix=a.astype('u1'))
    with np.load(f) as v:
        assert np.array_equal(u,np.unpackbits(v['paid'],axis=-1))
        assert np.array_equal(z,np.unpackbits(v['wait'],axis=-1))
        assert np.array_equal(a,v['ix'])
    return (u*2.-1.)/np.sqrt(DIM),(z*2.-1.)/np.sqrt(DIM),a
def one_paid(i,signal,noise,d,u):
    with np.load(DIR/'pilots'/f'{i:03}.npz') as a:
        raw=a['raw']
        sums=[json.loads(v) for v in a['summary'].tolist()]
    out=[]
    for j,(key,n) in enumerate(itertools.product('ABCD',pp.PILOTS)):
        C,mu,v=params(key,signal,noise,d)
        r=sums[j]
        assert (r['cost'],r['signal'],r['noise'],r['delta'],r['n0'])==(key,signal,noise,d,n)
        obs=raw[j]
        fullis,joint,full,nested=obs[:,:4].T
        assert np.max(obs[:,4:8])<=BUDGET+1.e-6
        wf,w,q,k0,k,m=np.split(obs[:,8:],6,1)
        alpha=r['alpha']
        constant=alpha**2*((P**2)@v)/n
        defect=.4*mu[None,:,:]+np.sqrt(d*v[:,None])*u[1,:,:,:n].mean(2)
        e=np.sum((defect-.4*mu)**2,2)+d*v
        S=np.sum(mu*mu,1)+v
        for wt,pr,goal,idx in [(wf,np.ones_like(wf),fullis,0),(w,q,joint,1)]:
            unit=(wt*(A+pr*C))@P
            qn=(obs[:,4+idx]-r['pilot_charge'])/unit
            assert np.max(abs(qn-np.rint(qn)))<1.e-6
            ex=(((S+(1/pr-1)*e)/wt)@P-1)/qn
            assert np.max(abs(constant+(1-alpha)**2*ex-goal))<1.e-12
        for h,t,b in [(k0,k0,full),(k,m,nested)]:
            ex=((1-d)/h+d/t)@(P*P*v)
            assert np.max(abs(constant+(1-alpha)**2*ex-b))<1.e-12
        v0=dict(cost=key,signal=signal,noise=noise,delta=d,n0=n)
        for label,x,y in [('vs_matched',nested,full),('vs_oracle',nested,r['oracle_full']),
                         ('vs_flat',nested,r['flat_strata']),('vs_uniform',nested,r['full']),
                         ('vs_is',nested,fullis),('joint_vs_is',joint,fullis)]:
            b,l,h=bounds(x,y)
            v0[label]=b;v0[label+'_lo']=l;v0[label+'_hi']=h
        for suffix in ['','_lo','_hi']:
            v0['best_hard'+suffix]=min(v0['vs_matched'+suffix],v0['vs_flat'+suffix])
            v0['best_all'+suffix]=min(v0[k+suffix] for k in ['vs_matched','vs_flat','vs_uniform','vs_is'])
        assert abs(v0['best_all']-r['net_vs_feasible'])<1.e-10
        assert abs(v0['vs_matched']-r['net_vs_strata'])<1.e-10
        wins=int((nested<full).sum());losses=int((nested>full).sum())
        v0.update(R=len(nested),wins=wins,losses=losses,p_win=binom(len(nested),wins),p_loss=binom(len(nested),losses))
        out.append(v0)
    return out

def one_wait(i,signal,noise,d,z,j):
    with np.load(DIR/'hidden'/f'{i:03}.npz') as a:
        assert np.array_equal(j,a['indices'])
        raw=a['raw']
        sums=json.loads(str(a['summary']))
    out=[]
    for t,tag in enumerate('ABCD'):
        c,mu,v=params(tag,signal,noise,d)
        T=c+A
        base=mu[j]+np.sqrt(v[j])[:,:,None]*(np.sqrt(1-d)*z[0]+np.sqrt(d)*z[1])
        for h,(n,kind) in enumerate(itertools.product(hh.PILOT,('raw','guarded'))):
            x=raw[t,h]
            ref=sums[6*t+h]
            assert (ref['cost'],ref['n0'],ref['method'])==(tag,n,kind)
            b,q,qg=hh.fit(T,j[0,:n],base[0,:n])
            assert np.allclose(q if kind=='raw' else qg,x[0,:5],atol=1.e-10)
            center=base[:,:n].mean(1)
            resid=np.sum((center[:,None,:]-mu)**2,2)+v
            var=P@(np.sum((mu-P@mu)**2,1)+v)+((1/x[:,:5]-1.)*resid)@P
            assert np.allclose(var,x[:,7],rtol=1.e-12,atol=1.e-11)
            assert np.allclose(T[j[:,:n]].sum(1),x[:,5])
            l,h1=x[:,9],x[:,10]
            low=l.mean()-CRIT*l.std(ddof=1)/np.sqrt(len(l))
            high=h1.mean()+CRIT*h1.std(ddof=1)/np.sqrt(len(l))
            wins=int((l>0).sum());losses=int((h1<0).sum())
            out.append(dict(cost=tag,signal=signal,noise=noise,delta=d,n0=n,method=kind,lower=l.mean(),
                     upper=h1.mean(),low=low,high=high,wins=wins,losses=losses,R=len(l),
                     p_win=binom(len(l),wins),p_loss=binom(len(l),losses)))
    return out
def main():
    CACHE.mkdir(exist_ok=True)
    paid=[];wait=[]
    t=time.perf_counter()
    for i,(signal,noise,d) in enumerate(itertools.product(PROFILES,PROFILES,DELTA)):
        p,z,j=load_draws(i)
        paid+=one_paid(i,signal,noise,d,p)
        wait+=one_wait(i,signal,noise,d,z,j)
        if i%25==0:print(i,time.perf_counter()-t,flush=True)
    assert len(paid)==2000 and len(wait)==3000
    values=paid+wait
    p=np.array([[r['p_win'],r['p_loss']] for r in values])
    ph=holm(p.ravel()).reshape(p.shape)
    for row,z in zip(values,ph):row.update(holm_win=z[0],holm_loss=z[1])
    summaries=[]
    for name,d,criteria,fields in [('paid',paid,('vs_oracle','vs_matched','best_hard','best_all','joint_vs_is'),('cost','n0')),
                                  ('wait',wait,('bound',),('cost','n0','method'))]:
        for group in sorted(set(tuple(r[x] for x in fields) for r in d)):
            part=[r for r in d if group==tuple(r[x] for x in fields)]
            for target in criteria:
                lo,hi=('low','high') if target=='bound' else (target+'_lo',target+'_hi')
                val=[r[target] if target!='bound' else .5*(r['lower']+r['upper']) for r in part]
                mid=np.quantile(val,[.05,.5,.95])
                summaries.append(dict(protocol=name,cost=group[0],n0=group[1],method=group[2] if len(group)>2 else 'nested',
                       comparison=target,cases=len(part),positive=sum(r[lo]>0 for r in part),
                       negative=sum(r[hi]<0 for r in part),p05=mid[0],median=mid[1],p95=mid[2]))
    write_table(DIR/'calibration_intervals.csv',paid)
    write_table(DIR/'unknown_intervals.csv',wait)
    write_table(DIR/'summaries.csv',summaries)
    write_json(DIR/'input_audit.json',dict(z=CRIT,mean_intervals=NTEST,sign_tests=int(p.size),
        signal_order=list(PROFILES),noise_order=list(PROFILES),delta=DELTA,
        inputs='Use np.unpackbits(array,axis=-1). paid axes: innovation, replication, group, draw, dimension. wait axes: innovation, replication, draw, dimension. ix: group index.'))
    print('audit',len(paid),len(wait),CRIT)
if __name__=='__main__':main()
