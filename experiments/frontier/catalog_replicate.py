"""Independent finite-directory replication. Predeclared decisions and partitions. CPU only."""
from engine import torch,F,model,save_state,load_state,serialize,RUN,COUNT,optimizer
from causal_train import update,P,STEP,EP
from causal_grad import flatten,norm_ref
from catalog_extract import grouping,SCHEMES
from causal_data import Segments,M,W,SEQ
from chain import UNIT
from utils import write_json,hash_of,read_json
import numpy as np,time,copy
BASE=SEQ/'replication'
STATES=('causal','initial','reset64')
GROUPS=('all','d1','d2','d3')
SEED,CELL=2301,35

def checkpoint(tr):
    target=BASE/'causal-4096.npz'
    if target.exists():return
    _,net=model.models()
    plan=P.Plan(tr,'uniform',CELL,SEED)
    assert P.config('uniform',CELL)==(4,.0025,'cosine',0.)
    opt=optimizer(net,plan.lr)
    bill=0;log=[];eps=[];start=time.perf_counter()
    for cap in P.GRID:
        if cap>P.MAIN:break
        while cap*UNIT-bill>=plan.maxcost:
            info,row=update(net,opt,tr,plan,bill,cap*UNIT-bill)
            bill+=int(row[0])
            log.append([cap,bill,plan.used,*row,time.perf_counter()-start])
            eps.append(np.column_stack(info))
    assert 0<=P.MAIN*UNIT-bill<plan.maxcost
    print('new reference',SEED,CELL,bill/UNIT,plan.steps,plan.used,time.perf_counter()-start,flush=True)
    serialize(BASE/'training.npz',seed=SEED,cell=CELL,episodes=np.concatenate(eps),updates=log,
              step_cols=STEP,episode_cols=EP)
    save_state(net,target)
def get_model(label):
    _,net=model.models()
    if label=='causal':load_state(net,BASE/'causal-4096.npz')
    if label=='reset64':load_state(net,RUN/'snapshots'/'full-04-800-4096.npz')
    assert label in STATES
    net.eval()
    return net
def dirs(d):
    yield 'all',d,np.arange(d.n)
    assert d.N==1536
    for j in range(3):
        s=copy.copy(d)
        take=np.flatnonzero(d.owner//512==j)
        s.N=512
        s.n=len(take)
        s.story_lengths=d.story_lengths[j*512:(j+1)*512]
        for k in ['K','L','actual','valid','owner','cost','offset','padded']:
            setattr(s,k,getattr(d,k)[take])
        s.owner=s.owner-j*512
        s.targ=s.L/s.story_lengths[s.owner]/512
        assert np.allclose(s.targ,d.targ[take]*3)
        yield f'd{j+1}',s,take
def metric_gram(a,f,axis,scale):
    u=[a,a*scale,(a@axis).reshape(-1,1),f]
    return np.array([(v@v.T).numpy() for v in u])
def collect(net,d,tr,label):
    path=BASE/f'scatter_{label}.npz'
    if path.exists():return
    axis,scale,j=norm_ref(net,tr)
    n=d.n
    G0=np.zeros((4,n,M,M))
    cross=np.zeros((4,n,n))
    signed=np.zeros((n,M))
    nll=np.zeros((n,M))
    subsets=list(dirs(d))
    sums={}
    meta={}
    for name,s,ids in subsets:
        for scheme in SCHEMES:
            g=grouping(s,scheme)
            z=np.full(n,-1,int);z[ids]=g
            meta[name,scheme]=z
            sums[name,scheme]=np.zeros((4,max(g)+1,M,M))
    t0=time.perf_counter()
    out={};err=0.
    for k in range(1,9):
        ix=np.flatnonzero(d.K==k)
        count=len(ix)
        bucket=meta['all','fine'][ix]*3+d.owner[ix]//512
        labels,inv=np.unique(bucket,return_inverse=True)
        total=torch.zeros((len(labels),k,COUNT),dtype=torch.float64)
        off=torch.zeros((len(labels),k,512),dtype=torch.float64)
        # Cross products for all complete-segment auxiliary regressions, within K only.
        gfull=torch.zeros((count,COUNT))
        ffull=torch.zeros((count,512))
        for pos,i in enumerate(ix):
            t=int(d.L[i])
            y=d.y[i,:t]
            logits=net(d.x[i:i+1,:t])[0]
            loss=F.cross_entropy(logits,y,reduction='none')/t
            s=F.pad(loss,(0,k*W-t)).reshape(k,W).sum(1)
            b=logits.detach().softmax(-1)
            b[torch.arange(t),y]-=1
            f=F.pad(b,(0,0,0,k*W-t)).reshape(k,W,512).sum(1).double()/t
            g=torch.stack([flatten(s[h],net,h+1<k) for h in range(k)]).double()
            nll[i,:k]=s.detach().numpy()
            signed[i,:k]=(g@axis).numpy()
            G0[:,i,:k,:k]=metric_gram(g,f,axis,scale)
            gfull[pos]=g.sum(0)
            ffull[pos]=f.sum(0)
            rho=d.targ[i]*d.N
            total[inv[pos]]+=g*rho
            off[inv[pos]]+=f*rho
            if i%73==0:
                h=max(1,k//2)
                z=net(d.x[i:i+1,:h*W])[0]
                hgrad=flatten(F.cross_entropy(z,d.y[i,:h*W],reduction='sum')/t,net).double()
                err=max(err,float((g[:h].sum(0)-hgrad).norm()/hgrad.norm()))
                assert err<1.e-4
        A=torch.zeros((count,count),dtype=torch.float64)
        D=torch.zeros_like(A)
        for a in range(0,COUNT,2048):
            x=gfull[:,a:a+2048].double()
            u=x*scale[None,a:a+2048]
            A+=x@x.T
            D+=u@u.T
        sq=np.ix_(ix,ix)
        cross[0][sq]=A.numpy()
        cross[1][sq]=D.numpy()
        cross[2][sq]=np.outer(signed[ix].sum(1),signed[ix].sum(1))
        cross[3][sq]=(ffull.double()@ffull.double().T).numpy()
        assert np.allclose(np.diagonal(cross,axis1=1,axis2=2)[:,ix],G0[:,ix].sum((2,3)),
                           rtol=5.e-6,atol=1.e-9)
        for key,v in meta.items():
            for idx in np.unique(v[ix]):
                if idx<0:continue
                chosen=v[ix]==idx
                u=np.unique(inv[chosen])
                assert np.array_equal(np.isin(inv,u),chosen)
                g=total[u].sum(0)
                f=off[u].sum(0)
                sums[key][:,idx,:k,:k]=metric_gram(g,f,axis,scale)
        del total,off,gfull,ffull
        print(label,k,count,round(time.perf_counter()-t0,2),flush=True)
    for name,s,ids in subsets:
        rho=s.targ*s.N
        for scheme in SCHEMES:
            v=meta[name,scheme][ids]
            N=np.bincount(v)
            raw=np.zeros_like(sums[name,scheme])
            for i in range(4):
                np.add.at(raw[i],v,G0[i,ids]*rho[:,None,None]**2)
            scat=raw-sums[name,scheme]/N[None,:,None,None]
            scat[:,N==1]=0.
            assert np.min(np.linalg.eigvalsh(scat))>-1.e-8
            for t in range(len(N)):
                I=(v==t)
                qr=ids[I]
                r=rho[I]
                calc=cross[:,qr[:,None],qr[None,:]]
                pred=r@(np.diagonal(calc,axis1=1,axis2=2)*r).T-(r@calc@r)/N[t]
                assert np.allclose(scat[:,t].sum((1,2)),pred,rtol=2.e-5,atol=5.e-8)
            out[f'{name}_{scheme}_centered']=scat
            out[f'{name}_{scheme}_group']=v
    serialize(path,dot=G0,cross_within_K=cross,axis=axis,scale=scale,signed=signed,nll=nll,
              train_ref=j,L=d.L,K=d.K,owner=d.owner,p=d.targ,timing=time.perf_counter()-t0,maxerr=err,**out)
def main():
    BASE.mkdir(exist_ok=True,parents=True)
    lock=read_json(BASE/'protocol.json')
    for f,v in lock['files'].items():assert hash_of(f)==v
    tr=Segments('train').attach()
    d=Segments('test').attach()
    checkpoint(tr)
    for name in STATES:
        collect(get_model(name),d,tr,name)
if __name__=='__main__':main()
