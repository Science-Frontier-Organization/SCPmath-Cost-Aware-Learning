"""Exact finite head objectives and evaluation tables generated from frozen sufficient statistics."""
from cal_common import *
import sys,time
FEATURES=HOME/'features'
def model(loss,g,reg):
    # loss [...,8,41] contains changes in mean training CE. Solve each of g tied blocks globally.
    order=np.argsort(abs(np.arange(H)-ZERO),kind='stable')
    y=loss.reshape(*loss.shape[:-2],g,G//g,H).sum(-2)+reg*GRID**2/(2*g)
    best=order[np.argmin(y[...,order],axis=-1)]
    return np.repeat(best,G//g,axis=-1).astype(np.uint8)
def predict(idx,table):
    # Contribution tables indexed by calibration bin and discrete logit change.
    return np.sum(table[np.arange(G),idx],axis=-1)
def average(a):
    # Return sufficient statistics for average NLL, accuracy, tail, long and difficult CE.
    base=a['base']
    loss=a['ce']
    masks=(a['long'],a['hard'])
    assert all(np.any(x) for x in masks)
    const=np.array([*base.mean(0),*[base[z,0].mean() for z in masks]])
    T=np.stack([loss.mean(0),a['accuracy'].mean(0),a['tail'].mean(0),*[loss[z].mean(0) for z in masks]])
    return const,T
def scores(idx,a):
    base,T=average(a)
    return base+np.stack([predict(idx,z) for z in T],-1)
def create(split):
    if split=='test2':can_open()
    d=Segments(split)
    raw=data(split)
    i,loc=ids(d)
    q=raw['q'].astype(float)
    ok=raw['hit']
    y=bins(q)
    assert len(q)==len(i)
    start=time.perf_counter()
    if split=='train':
        block=(np.r_[0,np.cumsum(d.K)][i]+loc//W).astype(np.int32)
        n=d.K.sum()
        assert block[-1]==n-1
        tag=block*G+y
        obj=np.empty((n*G,H),float)
        for k,h in enumerate(GRID):
            obj[:,k]=np.bincount(tag,losses(q,ok,h)/d.L[i],minlength=n*G)
        P=np.bincount(tag,(q-ok)/d.L[i],minlength=n*G).reshape(n,G)
        obj=obj.reshape(n,G,H)
        assert not np.any(obj[:,:,ZERO])
        owner=np.repeat(np.arange(d.n),d.K)
        target=d.targ[owner]
        truth=(target@obj.reshape(n,-1)).reshape(G,H)
        grad=target@P
        assert np.max(abs(np.bincount(y,(q-ok)/d.story_lengths[d.owner[i]]/d.N,minlength=G)-grad))<1.e-11
        best=model(truth,G,0.)
        # Objective and first derivative are sufficient separately. The sampler can only use
        # metadata, except the explicit known-moment references discussed in the protocol.
        path=FEATURES/'objectives.npy'
        path.parent.mkdir(exist_ok=True,parents=True)
        with path.open('xb') as f:np.save(f,obj)
        save(FEATURES/'grad.npz',blocks=P,target=grad)
        save(FEATURES/'train.npz',truth=truth,opt=best,owner=owner,positions=np.bincount(y,minlength=G),
             calibration=np.bincount(y,ok,minlength=G)/np.bincount(y,minlength=G),
             conf=np.bincount(y,q,minlength=G)/np.bincount(y,minlength=G))
        print(split,obj.shape,'cost change',predict(best,truth),'time',time.perf_counter()-start)
        return
    owner=d.owner[i]
    tag=owner*G+y
    n=d.N
    tail=loc+d.offset[i]>=2*d.story_lengths[owner]//3
    L=np.bincount(owner)
    tailL=np.bincount(owner,tail)
    assert np.array_equal(L,d.story_lengths) and np.all(tailL>0)
    base=np.column_stack([np.bincount(owner,raw['nll'])/L,np.bincount(owner,ok)/L,np.bincount(owner,raw['nll']*tail)/tailL])
    def score(v):return np.bincount(tag,v,minlength=n*G)
    ce=np.empty((n*G,H),float);hit=np.empty_like(ce);end=np.empty_like(ce)
    for k,h in enumerate(GRID):
        delta=losses(q,ok,h)
        ce[:,k]=score(delta)
        end[:,k]=score(tail*delta)
        hit[:,k]=score(correct(raw['gap'],ok,raw['alt'],raw['prior'],h).astype(float)-ok)
    assert not ce[:,ZERO].any() and not hit[:,ZERO].any() and not end[:,ZERO].any()
    ce=ce.reshape(n,G,H)/L[:,None,None]
    end=end.reshape(n,G,H)/tailL[:,None,None]
    hit=hit.reshape(n,G,H)/L[:,None,None]
    if split=='test2':
        with np.load(FEATURES/'test.npz') as z:threshold=z['threshold'].item()
    else:threshold=np.quantile(base[:,0],.75)
    long=L>=512;hard=base[:,0]>=threshold
    # Cross-check policy scoring against a direct position-level calculation at 12 random heads.
    rng=np.random.default_rng([SEED,12])
    for j in range(12):
        idx=rng.integers(H,size=G);eta=GRID[idx[y]]
        error=losses(q,ok,eta)
        ll=np.bincount(owner,raw['nll']+error)/L
        last=np.bincount(owner,(raw['nll']+error)*tail)/tailL
        ac=np.bincount(owner,correct(raw['gap'],ok,raw['alt'],raw['prior'],eta))/L
        for mat,cur,z in [(ce,ll,0),(hit,ac,1),(end,last,2)]:
            assert np.max(abs(base[:,z]+mat[:,np.arange(G),idx].sum(1)-cur))<1.e-11
    save(FEATURES/(split+'.npz'),base=base,ce=ce,tail=end,accuracy=hit,long=long,hard=hard,threshold=threshold)
    print(split,'shape',ce.shape,'long/hard',long.sum(),hard.sum(),'time',time.perf_counter()-start)
def read(split):
    if split=='test2':can_open()
    with np.load(FEATURES/(split+'.npz')) as a:return dict(a)
if __name__=='__main__':
    for name in sys.argv[1:]:create(name)
