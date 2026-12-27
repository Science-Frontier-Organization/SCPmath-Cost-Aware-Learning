"""Compute the missing complete proposal and integer batch options for the same AdamW draws."""
from adam_batch import (Map,HERE as FIRST,COUNT,STEP,NREP,SEED,one,torch,cache,Segments,UNIT,laws,interp,DEST,
                       serialize,TOP)
from adam_marginal import HERE as SECOND
from utils import table,read_json,hash_of,write_table,write_json
from pair_front import methods,point
import numpy as np,argparse,time
HERE=FIRST.parent/'full'
SPEC=TOP/'docs'/'补齐完整批量约定.md'
RULES=('uniform','length05','length085','effects_full_512','effects_full_1024')
def key(r):return r['family'],r['method'],int(r['n'])
def raw(d,u):
    old=table(SECOND/'estimates.csv')
    known={key(v):j for j,v in enumerate(old)}
    with np.load(FIRST/'draws.npz') as f:
        oo={k:f[k] for k in ('coefs','ids','keys','shifts','price')}
    for name,w,pi,c in laws(d):
        if name not in RULES:continue
        assert np.all(pi[np.arange(len(pi)),d.K-1]>.999999)
        pmf=d.targ*w
        cdf=np.cumsum(pmf);cdf[-1]=1.
        ids=np.searchsorted(cdf,u[:,:,0],side='right')
        fee=pmf@d.actual/UNIT
        mass=1./w[ids]
        if name!='uniform':
            with np.load(DEST/'pairs'/f'test_{name}.npz') as z:knots,R=z['z'],z['r']
            j,t=interp(mass.ravel(),knots)
            P=np.zeros((len(j),len(knots)))
            P[np.arange(len(j))[:,None],j]=t
            P=P.reshape(len(u),16,-1)
            pre=P@R
        algo=[];weights=[];shifts=[];bills=[]
        for n in range(1,17):
            m=mass[:,:n]
            def register(method,coeff,shift=0.):
                meta=dict(family=name,method=method,n=n,expected=fee*n)
                H=np.broadcast_to(shift,(len(u),))
                W=np.zeros_like(mass);W[:,:n]=coeff
                if method!='raw' or name=='uniform':assert np.max(abs(W.sum(1)+H-1.))<1.e-10
                cost=d.actual[ids[:,:n]].sum(1)/UNIT
                if key(meta) in known:
                    i=known[key(meta)]
                    assert np.array_equal(ids,oo['ids'][list(oo['keys']).index(name)])
                    assert np.max(abs(oo['coefs'][:,i]-W))<1.e-10
                    assert np.max(abs(oo['shifts'][:,i]-H))<1.e-10
                    assert np.max(abs(oo['price'][:,i]-cost))<1.e-10
                    return
                algo.append(meta);weights.append(W);shifts.append(H);bills.append(cost)
            register('raw',m/n)
            if name=='uniform':continue
            register('momentum',m/n,1.-m.mean(1))
            if n==1:continue
            phi=(1.+(pre[:,:n]@P[:,:n].sum(1)[:,:,None])[:,:,0]/(n-1))/n
            assert phi.min()>-1.e-11 and phi.max()<2./n+1.e-11
            register('positive',phi)
            register('signed',(1.+(n*m-m.sum(1,keepdims=True))/(n-1))/n)
        yield dict(name=name,ids=ids,algo=algo,weights=np.stack(weights,1),shifts=np.stack(shifts,1),price=np.stack(bills,1))
def exact_book():
    x={}
    for st,m,cand,full in methods():
        if (st,m)!=('causal','identity'):continue
        for arm in cand+full:
            for n in range(arm.start,17):
                k=(arm.name,'raw' if arm.method=='zero' else arm.method,n)
                h=point(arm,n)
                x[k]=h.p,h.y
    for r in table(TOP/'results'/'causal'/'effects'/'real_marginal'/'prices.csv'):
        if r['metric']=='identity':x[(r['family'],r['lam'],int(r['n']))]=float(r['price']),float(r['mse'])
    return x
def design():
    d=Segments('test')
    u=np.random.default_rng(SEED).random((NREP,16,2))
    with np.load(FIRST/'draws.npz') as f:assert np.array_equal(u,f['u'])
    trials=list(raw(d,u));meta=[w for r in trials for w in r['algo']]
    book=exact_book()
    assert len(meta)==140 and set(h['name'] for h in trials)==set(RULES)
    for a in meta:
        cost,val=book[key(a)]
        assert abs(cost-a['expected'])<1.e-10
        a['truth']=val
    return d,trials,meta
def plan():
    d,trials,meta=design()
    data=dict(ids=np.stack([a['ids'] for a in trials]),names=[a['name'] for a in trials])
    for label in ['weights','shifts','price']:data[label]=np.concatenate([a[label] for a in trials],1)
    serialize(HERE/'draws.npz',**data)
    write_table(HERE/'arms.csv',meta)
    files=[SPEC,TOP/'adam_full.py',TOP/'adam_batch.py',FIRST/'draws.npz',SECOND/'estimates.csv',
        HERE/'draws.npz',HERE/'arms.csv',TOP/'results'/'causal'/'effects'/'real_marginal'/'prices.csv']
    write_json(HERE/'protocol.json',dict(files={p.relative_to(TOP).as_posix():hash_of(p) for p in files},
             n=NREP,seed=SEED,added=len(meta),rows=[len(h['algo']) for h in trials]))
    print('verified overlaps',124,'added',len(meta),[len(a['algo']) for a in trials])
def verify():
    d=read_json(HERE/'protocol.json')
    assert all(hash_of(TOP/p)==s for p,s in d['files'].items())
def run():
    verify()
    d,trials,meta=design()
    for h in trials:
        h.update(indices=torch.tensor(h['ids'],dtype=torch.int64),w=torch.tensor(h['weights'],dtype=torch.float32),
                 shift=torch.tensor(h['shifts'],dtype=torch.float32))
    f=Map()
    live=torch.tensor(d.valid>0);G=cache()
    (HERE/'tiles').mkdir(exist_ok=True)
    for a in range(0,COUNT,STEP):
        path=HERE/'tiles'/f'{a:06d}.npz'
        if path.exists():continue
        now=time.perf_counter()
        sl=slice(a,min(a+STEP,COUNT))
        v=torch.zeros((len(live),8,sl.stop-a))
        v[live]=torch.from_numpy(G[:,sl].copy())
        mat=v.sum(1);del v
        rr=[one(h,f.H[sl],mat,f,sl,sample=20) for h in trials]
        vals=np.concatenate([x[0] for x in rr],1)
        assert np.isfinite(vals).all()
        dt=time.perf_counter()-now
        serialize(path,offset=a,end=sl.stop,vals=vals,bias=np.concatenate([x[1] for x in rr]),
             gb=np.concatenate([x[2] for x in rr]),sec=dt,
             fields=['gradient_squared_error','update_squared_error','projection','update_energy'])
        print(a,sl.stop,round(dt,3),flush=True)
if __name__=='__main__':
    HERE.mkdir(exist_ok=True,parents=True)
    p=argparse.ArgumentParser()
    p.add_argument('stage',choices=['plan','run'])
    globals()[p.parse_args().stage]()
