"""External, single-update counterfactuals. No model, optimizer or training output is edited.
No test2 access. Fresh training draws, disjoint scoring directory. Orders frozen before scoring.
"""
from adam_marginal import programs,HERE as MARG
from adam_batch import config,CAND
from adam_exact import ROOT as ADAM,Map,cache,Segments,torch,COUNT,UNIT,serialize,SEED as REFSEED
from catalog_replicate import get_model,flatten,F
from utils import ROOT,write_table,read_json,hash_of,write_json,table
import numpy as np, time,argparse
HERE=ADAM/'external'
N=626;REPEATS=3
SEED=911209;PERM=911210
BATCH=(1,2,3,4,6,8,12)
CUT=(2,4,8)
CHUNK=10
SPEC=ROOT/'docs'/'单步外部损失约定.md'
def menu(d,u):
    original=config(d,u)
    extra=programs(d,u)
    rows=[];picks=[];coefs=[];prices=[]
    def store(f,m,n,c,i,b,paid,cut):
        ids=np.zeros((len(u),12),dtype=np.int32)
        z=np.zeros((len(u),12,8))
        ids[:,:n]=i;z[:,:n]=b
        if not cut:assert np.max(abs(b-b[:,:,:1]*(d.valid[i]>0)))<1.e-10
        if m in ('positive','512'):assert np.max(abs((b*(d.valid[i]/d.L[i][:,:,None])).sum((1,2))-1))<1.e-8
        rows.append(dict(index=len(rows),family=f,method=m,n=n,cut=int(cut),expected=c))
        picks.append(ids);coefs.append(z);prices.append(paid)
    for block in original:
        f=block['f']
        if f not in ('uniform','length085','effects_full_512',CAND):continue
        for j,a in enumerate(block['names']):
            m=a['method'];n=a['n']
            if f==CAND:
                if n not in CUT or m not in ('raw','positive'):continue
            elif n not in BATCH or m!='raw':continue
            i=block['i'][:,:n]
            h=block['h'][:,:n]
            if f==CAND:y=block['y'][i,h]
            else:y=d.valid[i]>0
            b=block['weights'][:,j,:n,None]*y
            store(f,m,n,a['expected'],i,b,block['prices'][:,j],f==CAND)
        if f=='uniform':
            idx=block['i'][:,:12]
            store('uniform','raw',12,12*d.targ@(d.actual/UNIT),idx,(d.valid[idx]>0)/12.,
                  d.actual[idx].sum(1)/UNIT,False)
    for a,i,h,co,paid in extra:
        n=a['n'];f=a['family'];m=a['method']
        if m!='512':continue
        if n not in (CUT if f=='marginal' else BATCH):continue
        store(f,m,n,a['expected'],i,co,paid/UNIT,f=='marginal')
    assert len(rows)==36 and sum(t['cut'] for t in rows)==9
    assert len({(r['family'],r['method'],r['n']) for r in rows})==36
    for k in ('no_step','momentum_only','ideal_gradient'):
        rows.append(dict(index=len(rows),family=k,method='diagnostic',n=0,cut=0,expected=0. if k!='ideal_gradient' else None))
    return rows,np.stack(picks,1),np.stack(coefs,1),np.stack(prices,1)
def plan():
    rng=np.random.default_rng(PERM)
    story=np.concatenate([rng.permutation(N) for _ in range(REPEATS)])
    u=np.random.default_rng(SEED).random((len(story),16,2))
    assert np.array_equal(np.bincount(story),np.full(N,REPEATS))
    spec=read_json(ROOT/'audit'/'splits.json')
    assert set(spec['indices']['test']).isdisjoint(spec['indices']['extra'])
    assert len(spec['indices']['extra'])==N
    rows,ids,coef,work=menu(Segments('test'),u)
    write_table(HERE/'arms.csv',rows)
    serialize(HERE/'draws.npz',u=u,story=story,ids=ids,coef=coef,work=work)
    files=[SPEC,ROOT/'audit'/'splits.json',HERE/'arms.csv',HERE/'draws.npz',ADAM/'state.npz',
           *[ROOT/(s+'.py') for s in ['shadow','shadow_report','adam_marginal','adam_batch','adam_exact','marginal_policy']]]
    f=Map()
    doc=dict(files={v.relative_to(ROOT).as_posix():hash_of(v) for v in files},
             seed=SEED,permutation=PERM,ref=REFSEED,rates=[f.lr,.0025],items=len(story),story_count=N,repeat=REPEATS)
    write_json(HERE/'protocol.json',doc)
    print('locked',len(story),len(rows),'prices',work.mean(0))
def verify():
    doc=read_json(HERE/'protocol.json')
    for name,digest in doc['files'].items():assert hash_of(ROOT/name)==digest
    return doc

class Scores:
    def __init__(self,f,d):
        self.net=get_model('causal')
        self.d=d
        self.f=f
        self.keys=list(self.net.named_parameters())
        self.start=np.r_[0,np.cumsum([p.numel() for k,p in self.keys])]
        assert torch.equal(torch.cat([v.detach().flatten() for k,v in self.keys]),f.weights)
        self.lrs=[f.lr,.0025]
        self.ranges=np.r_[0,np.cumsum(np.bincount(d.owner))]
        self.tails=d.story_lengths-2*d.story_lengths//3
    def scores(self,story,theta=None,grad=False):
        # Each true position once. No padding and no cache across 512-position segments.
        d=self.d
        a,b=self.ranges[story:story+2]
        if theta is not None:
            assert not grad
            par={name:theta[self.start[j]:self.start[j+1]].view_as(p) for j,(name,p) in enumerate(self.keys)}
        ll=[];hits=[];ends=[]
        for j in range(a,b):
            t=int(d.L[j]);x=d.x[j:j+1,:t];y=d.y[j,:t]
            v=(torch.func.functional_call(self.net,par,(x,)) if theta is not None else self.net(x))[0]
            ll.append(F.cross_entropy(v,y,reduction='none'))
            hits.append(v.argmax(-1)==y);ends.append(d.tail[j,:t])
        hit=torch.cat(hits);loss=torch.cat(ll);end=torch.cat(ends)
        assert len(loss)==d.story_lengths[story] and int(end.sum())==self.tails[story]
        raw=np.array([float(loss.detach().double().mean()),float(hit.double().mean()),
                      float(loss.detach()[end].double().mean()),float(hit[end].double().mean())])
        if grad:return raw,flatten(loss.mean(),self.net)
        return raw
    def weights(self,z,lr):
        return self.f.weights*(1.-.01*lr)-lr*z
    @torch.inference_mode()
    def forward(self,story,z,grad,means):
        val=np.empty((len(z),2,6))
        for l,lr in enumerate(self.lrs):
            par=self.weights(z,lr)
            delta=par-self.f.weights
            val[:,l,4]=torch.mv(delta,grad).double().numpy()
            val[:,l,5]=torch.mv(delta,means).double().numpy()
            for j,v in enumerate(par):val[j,l,:4]=self.scores(story,v)
        return val
def external():
    verify()
    f=Map();d=Segments('extra').attach()
    obj=Scores(f,d)
    assert d.N==N
    grad=torch.empty((N,COUNT));raw=np.empty((N,4));t0=time.perf_counter()
    for i in range(N):
        raw[i],grad[i]=obj.scores(i,grad=True)
        if i%100==99:print(i+1,round(time.perf_counter()-t0,2),flush=True)
    mean=grad.mean(0,dtype=torch.float64).float()
    reference=torch.stack([f.zero,f.ref])
    exact=np.empty((N,2,2,6))
    for i in range(N):
        exact[i]=obj.forward(i,reference,grad[i],mean)
        if i%100==99:print('refs',i+1,round(time.perf_counter()-t0,2),flush=True)
    assert np.max(abs(exact[:,:,:,4:6].mean(0)[:,:,0]-exact[:,:,:,4:6].mean(0)[:,:,1]))<1.e-7
    # Gradient array is a reproducible intermediate; retained locally.
    path=HERE/'control.npy'
    with path.open('xb') as h:np.save(h,grad.numpy())
    serialize(HERE/'reference.npz',raw=raw,exact=exact,mean=mean.numpy(),lengths=d.story_lengths,
           sha=hash_of(path),sec=time.perf_counter()-t0)
    print('reference ready',raw.mean(0),exact.mean(0),flush=True)
class Gradient:
    def __init__(self,d,blocks):
        self.G=blocks
        self.start=np.r_[0,np.cumsum(d.K)]
        self.k=d.K
        assert self.start[-1]==len(blocks)
        self.full=torch.empty((d.n,blocks.shape[1]),dtype=blocks.dtype)
        for i in range(d.n):
            self.full[i]=blocks[self.start[i]:self.start[i+1]].sum(0)
    def combine(self,ids,co,cut):
        def matrix(i,b,g):
            z=np.nonzero(b)
            vals=torch.tensor(b[z],dtype=g.dtype)
            idx=torch.tensor(np.stack([z[0],i[z]]),dtype=torch.int64)
            x=torch.sparse_coo_tensor(idx,vals,(len(ids),len(g)),check_invariants=True).coalesce()
            return torch.sparse.mm(x,g)
        w=co[:,:,0]*(~cut[:,None])
        out=matrix(ids,w,self.full)
        obs=co*cut[:,None,None]
        assert np.all(obs[np.arange(8)>=self.k[ids,None]]==0)
        off=self.start[ids,None]+np.arange(8)
        return out+matrix(off,obs,self.G)
def smoke():
    seed=128110
    u=np.random.default_rng(seed).random((8,16,2))
    d=Segments('test')
    rows,ids,co,prices=menu(d,u)
    rng=np.random.default_rng(8748)
    G=torch.tensor(rng.normal(size=(int(d.K.sum()),77)),dtype=torch.float32)
    obj=Gradient(d,G);cut=np.array([r['cut'] for r in rows[:36]],dtype=bool)
    worst=0.
    for j in range(len(u)):
        z=obj.combine(ids[j],co[j],cut)
        for k in range(z.shape[0]):
            g=torch.zeros(G.shape[1])
            for y,b in zip(ids[j,k],co[j,k]):
                if not (b!=0).any():continue
                g+=torch.tensor(b[:d.K[y]],dtype=G.dtype)@G[obj.start[y]:obj.start[y+1]]
            worst=max(worst,float(torch.max(abs(z[k]-g))))
    assert worst<1.e-5
    f=Map();x=Segments('probe').attach();m=Scores(f,x)
    for i in [0,1,int(np.argmax(x.story_lengths))]:
        r,g=m.scores(i,grad=True)
        with torch.inference_mode():
            check=m.scores(i,f.weights)
            assert np.array_equal(r,check)
            z=m.forward(i,f.zero.reshape(1,-1),g,g)
            assert abs(z[0,0,4]-z[0,0,5])<1.e-8
    assert torch.equal(torch.cat([v.detach().flatten() for k,v in m.keys]),f.weights)
    print('valid',len(rows),len(u),worst,'params',len(f.g),'scores',z.shape)
def run():
    doc=verify()
    f=Map();x=Segments('extra').attach();scoring=Scores(f,x)
    cache_data=cache()
    data=np.memmap(cache_data.filename,dtype='<f4',mode='c',shape=cache_data.shape)
    combine=Gradient(Segments('test'),torch.from_numpy(data))
    with np.load(HERE/'draws.npz') as d:
        story,ids,co,paid=(d[k] for k in ('story','ids','coef','work'))
    path=HERE/'control.npy'
    with np.load(HERE/'reference.npz') as d:
        assert str(d['sha'])==hash_of(path)
        mean=torch.tensor(d['mean']);raw=d['raw'];ref=d['exact']
    grad=np.load(path,mmap_mode='r')
    arms=table(HERE/'arms.csv')
    cut=np.array([int(r['cut']) for r in arms[:36]],bool)
    assert len(story)==doc['items'] and len(arms)==39
    start=time.perf_counter();duration=0.;seen=0
    (HERE/'splits').mkdir(exist_ok=True)
    for a in range(0,len(story),CHUNK):
        file=HERE/'splits'/f'{a:04d}.npz'
        if file.exists():continue
        now=time.perf_counter()
        b=min(len(story),a+CHUNK)
        values=np.empty((b-a,39,2,6));measures=np.empty((b-a,36,5))
        for k in range(a,b):
            i=story[k]
            t=time.perf_counter()
            z=combine.combine(ids[k],co[k],cut)
            A=f.apply(z)
            err=(A-f.ref).square().sum(1)
            measures[k-a]=np.column_stack([paid[k],(z-f.g).square().sum(1).numpy(),err.numpy(),
                                             (A@f.g).numpy(),A.square().sum(1).numpy()])
            duration+=time.perf_counter()-t
            values[k-a,:36]=scoring.forward(i,A,torch.from_numpy(grad[i].copy()),mean)
            values[k-a,36,:,:4]=raw[i]
            values[k-a,36,:,4:]=0.
            values[k-a,37:]=ref[i]
        assert np.isfinite(values).all() and np.isfinite(measures).all()
        assert torch.equal(torch.cat([v.detach().flatten() for key,v in scoring.keys]),f.weights)
        serialize(file,start=a,stop=b,story=story[a:b],results=values,estimation=measures,
            fields=['nll','acc','tail_nll','tail_acc','first_story','first_average'],
            estimands=['work','gradient_MSE','adam_MSE','projection','energy'],sec=time.perf_counter()-now)
        seen+=b-a
        print(a,b,round(time.perf_counter()-now,2),round((time.perf_counter()-start)/seen,4),
                 round(duration/seen,4),flush=True)
if __name__=='__main__':
    HERE.mkdir(exist_ok=True,parents=True)
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=['plan','external','run','smoke'])
    globals()[p.parse_args().mode]()
