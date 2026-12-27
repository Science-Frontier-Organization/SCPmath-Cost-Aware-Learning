"""Marginal calibration through one real AdamW step. Only frozen non-test2 corpus."""
from adam_batch import HERE as PREV,Map,torch,cache,Segments,UNIT,COUNT,serialize,STEP,NREP,SEED
from marginal_policy import Calibrated,ARMS,LAM,M
from utils import write_table,write_json,read_json,hash_of,ROOT as TOP
import numpy as np,time,argparse
HERE=PREV.parent/'marginal'
SPEC=TOP/'docs'/'边际单步约定.md'
def programs(d,u):
    cnt=np.bincount(d.L,d.targ);L=np.flatnonzero(cnt);p=cnt[L];p=p/p.sum()
    out=[]
    for key in ARMS:
        for lam in LAM:
            for n in ((2,3,4,8,16) if key=='marginal' else range(2,17)):
                book=Calibrated(d,key,n,lam,L,p,check=True)
                ids=np.searchsorted(book.cdf,u[:,:n,0],side='right')
                lengths=d.L[ids]
                h=(u[:,:n,1,None]<book.surv[lengths]).sum(-1)
                x=book.keys[lengths,h-1]
                assert (x>=0).all() and (h>=1).all() and (h<=d.K[ids]).all()
                r=book.r[x]
                s=(n-(r*book.v[x]).sum(1))/r.sum(1)
                co=book.base[x]+s[:,None,None]*book.scale[x]
                err=np.max(abs((co*d.valid[ids]).sum((1,2))-1))
                assert err<1.e-10
                assert np.max(abs(co*(np.arange(M)>=h[...,None])))<1.e-12
                if key=='marginal_full':assert np.array_equal(h,d.K[ids])
                from chain import flops
                paid=flops(np.minimum(h*64,lengths)).sum(1)
                for k in (0,len(u)-1):
                    ix,_,check,_,bill,_,_,c=book.draw(d,u[k,:n])
                    assert np.array_equal(ix,ids[k]) and np.array_equal(check,h[k])
                    assert paid[k]==sum(bill) and np.max(abs(c-co[k]))<1.e-10
                meta=dict(family=key,method=str(lam),n=n,expected=book.cost*n,model=book.expected_risk/n,
                   mean_price=paid.mean()/UNIT,price_se=paid.std(ddof=1)/UNIT/np.sqrt(len(paid)),min_q=book.minimum,
                   err=err,check=book.error,min_per_token=co.min(),max_per_token=co.max())
                out.append((meta,ids,h,co*lengths[:,:,None],paid))
    return out
def matrix(d,item):
    a,ids,h,co,_=item
    n=len(h)
    if a['family']=='marginal_full':
        assert np.max(abs(co-co[:,:,:1]*(d.valid[ids]>0)))<1.e-10
        data=co[:,:,0]
        idx=ids
        count=d.n
    else:
        index=np.r_[0,np.cumsum(d.K)]
        idx=index[ids][:,:,None]+np.arange(M)
        data=co
        count=index[-1]
        idx=idx.reshape(n,-1);data=data.reshape(n,-1)
    row,col=np.nonzero(data)
    raw=torch.tensor(np.array([row,idx[row,col]]),dtype=torch.int64)
    values=torch.tensor(data[row,col],dtype=torch.float32)
    return torch.sparse_coo_tensor(raw,values,(n,int(count)),check_invariants=True).coalesce()
def chunk(G,Xs,mask,f,sl):
    full=torch.zeros((*mask.shape,G.shape[1]))
    full[mask]=G
    full=full.sum(1)
    ans=[];gb=[];ab=[]
    for X in Xs:
        mat=G if X.shape[1]==len(G) else full
        v=torch.sparse.mm(X,mat)
        z=f.apply(v,sl)
        g=f.g[sl]
        t=f.ref[sl]
        a=torch.stack([(v-g).square().sum(-1),(z-t).square().sum(-1),z@g,z.square().sum(-1)],1)
        ans.append(a.numpy().copy())
        gb.append(float((v.mean(0,dtype=torch.float64)-g).square().sum()))
        ab.append(float((z.mean(0,dtype=torch.float64)-t).square().sum()))
    return np.stack(ans,1),np.array(gb),np.array(ab)
def smoke():
    d=Segments('test')
    rng=np.random.default_rng(81435)
    items=programs(d,rng.random((101,16,2)))
    Xs=[matrix(d,it) for it in items]
    f=Map()
    G=rng.normal(size=(int(d.K.sum()),77))*.00013
    mask=torch.tensor(d.valid>0)
    sl=slice(111,188)
    vals,gb,ab=chunk(torch.tensor(G,dtype=torch.float32),Xs,mask,f,sl)
    start=np.r_[0,d.K.cumsum()]
    errs=[]
    for k,(a,ids,h,co,_) in enumerate(items):
        for j in [0,29,100]:
            trial=np.zeros(77)
            for i,hi,row in zip(ids[j],h[j],co[j]):
                trial+=row[:hi]@G[start[i]:start[i]+hi]
            g=f.g[sl];v=torch.tensor(trial,dtype=torch.float32);z=f.apply(v,sl)
            check=torch.stack([(v-g).square().sum(),(z-f.ref[sl]).square().sum(),z@g,z.square().sum()]).numpy()
            errs.extend(abs(vals[j,k]-check)/np.maximum(1.,abs(check)))
    assert max(errs)<1.e-5 and np.min(gb)>0. and np.min(ab)>0.
    print('tested',len(items),len(errs),'worst',max(errs),'total',max(a[0]['err'] for a in items),
          'marginal',max(a[0]['check'] for a in items),flush=True)
def realize():
    d=Segments('test')
    path=PREV/'draws.npz'
    with np.load(path) as z:u=z['u']
    assert np.array_equal(u,np.random.default_rng(SEED).random((NREP,16,2)))
    items=programs(d,u)
    out=HERE/'draws.npz'
    if not out.exists():
        info={}
        for j,(a,ids,h,co,paid) in enumerate(items):
            for name,v in zip(['id','h','coef','paid'],[ids,h,co,paid]):info[f'{name}_{j}']=v
        serialize(out,**info)
        write_table(HERE/'arms.csv',[a[0] for a in items])
        write_json(HERE/'protocol.json',dict(n=NREP,seed=SEED,arms=len(items),source=hash_of(__file__),draws=hash_of(out),
            previous=hash_of(path),step=STEP,count=COUNT,spec=hash_of(SPEC),program=hash_of(TOP/'marginal_policy.py')))
    else:
        doc=read_json(HERE/'protocol.json')
        assert doc['source']==hash_of(__file__) and doc['program']==hash_of(TOP/'marginal_policy.py')
        assert doc['spec']==hash_of(SPEC) and doc['previous']==hash_of(path) and doc['draws']==hash_of(out)
        with np.load(out) as z:
            for j,item in enumerate(items):
                for name,v in zip(['id','h','coef','paid'],item[1:]):assert np.array_equal(z[f'{name}_{j}'],v)
    return d,items
def collect():
    d,items=realize()
    Xs=[matrix(d,it) for it in items]
    f=Map();G=cache()
    mask=torch.tensor(d.valid>0)
    (HERE/'tiles').mkdir(exist_ok=True)
    for a in range(0,COUNT,STEP):
        path=HERE/'tiles'/f'{a:06d}.npz'
        if path.exists():continue
        t=time.perf_counter()
        sl=slice(a,min(a+STEP,COUNT))
        sub=torch.from_numpy(G[:,sl].copy())
        vals,gb,ab=chunk(sub,Xs,mask,f,sl)
        assert np.isfinite(vals).all() and np.isfinite(gb+ab).all()
        elapsed=time.perf_counter()-t
        serialize(path,offset=a,end=sl.stop,vals=vals,bias=ab,gb=gb,sec=elapsed,
              fields=['gradient_squared_error','update_squared_error','projection','update_energy'])
        print(a,sl.stop,round(elapsed,3),flush=True)
if __name__=='__main__':
    HERE.mkdir(exist_ok=True,parents=True)
    a=argparse.ArgumentParser()
    a.add_argument('mode',choices=['smoke','collect'])
    globals()[a.parse_args().mode]()
