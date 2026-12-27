"""Read-only scatter diagnostics. The old 1,536-story worker generalized to four 512-story groups.
The fresh split cannot be loaded here before all independent development selections are locked.
"""
import numpy as np
import time,copy,argparse
from catalog_replicate import torch,F,COUNT,serialize,norm_ref,flatten,SCHEMES,grouping,Segments,get_model,M,W
from quota_model import BASE,ROOT_RUN,ROOT,SEQ,STATES
from utils import write_json,read_json,hash_of
FRESH=BASE/'fresh'
SELECTION=BASE/'selection.json'
LOCK=BASE/'guard.json'

def guard(mode):
    selected=read_json(SELECTION)
    assert all(hash_of(ROOT/k)==v for k,v in selected['inputs'].items())
    deps=[SELECTION,ROOT/'quota_collect.py',ROOT/'quota_report.py',ROOT/'causal_grad.py',
          ROOT/'audit'/'splits.json',ROOT_RUN/'causal-4096.npz',ROOT/'results'/'lm'/'snapshots'/'full-04-800-4096.npz']
    record={p.relative_to(ROOT).as_posix():hash_of(p) for p in deps}
    if mode=='freeze':
        assert not (SEQ/'initial_test2.npy').exists()
        write_json(LOCK,dict(dependencies=record,primary=selected['picks']['prefix'],states=STATES,split='test2'))
        return
    saved=read_json(LOCK)
    assert record==saved['dependencies']
    if mode=='old':return
    from causal_audit import locked as first
    from effects_audit import locked as second
    from marginal_audit import locked as third
    for lock in (first,second,third):assert lock()['choices']
    assert (SEQ/'initial_test2.npy').exists()

def dirs(d):
    yield 'all',d,np.arange(d.n)
    assert d.N in (1536,2048)
    for j in range(d.N//512):
        s=copy.copy(d)
        take=np.flatnonzero(d.owner//512==j)
        s.N=512
        s.n=len(take)
        s.story_lengths=d.story_lengths[j*512:(j+1)*512]
        for k in ['K','L','actual','valid','owner','cost','offset','padded']:
            setattr(s,k,getattr(d,k)[take])
        s.owner=s.owner-j*512
        s.targ=s.L/s.story_lengths[s.owner]/512
        assert np.allclose(s.targ,d.targ[take]*(d.N//512))
        yield f'd{j+1}',s,take
def metric_gram(a,f,axis,scale):
    u=[a,a*scale,(a@axis).reshape(-1,1),f]
    return np.array([(v@v.T).numpy() for v in u])
def collect(net,d,tr,label):
    path=FRESH/f'scatter_{label}.npz'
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
        bucket=meta['all','fine'][ix]*(d.N//512)+d.owner[ix]//512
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
    a=argparse.ArgumentParser()
    a.add_argument('stage',choices=['freeze','collect','check'])
    opt=a.parse_args()
    guard(opt.stage)
    if opt.stage!='collect':return
    FRESH.mkdir(exist_ok=True)
    d=Segments('test2').attach()
    assert d.N==2048
    tr=Segments('train').attach()
    for name in STATES:
        collect(get_model(name),d,tr,name)
        print(name,hash_of(FRESH/f'scatter_{name}.npz'),flush=True)
    files=[SEQ/'locked.json',SEQ/'effects'/'locked.json',SEQ/'marginal'/'locked.json',SEQ/'initial_test2.npy',LOCK]
    files.extend(FRESH/f'scatter_{s}.npz' for s in STATES)
    write_json(FRESH/'source.json',dict(files={p.relative_to(ROOT).as_posix():hash_of(p) for p in files}))
if __name__=='__main__':main()
