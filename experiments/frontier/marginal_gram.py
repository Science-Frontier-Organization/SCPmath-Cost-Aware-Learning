"""Compress real block gradients to second moments by actual segment length.
The full 169,152-dimensional representation is not randomized or projected. Fixed-state diagnostics only.
"""
from adam_exact import cache,BASE,CENTER,torch,Segments,COUNT,serialize,ROOT as ADAM
from utils import hash_of,write_json
import numpy as np,time
OUT=ADAM.parent/'real_marginal'
def run():
    OUT.mkdir(exist_ok=True,parents=True)
    d=Segments('test');x=cache()
    L,g=np.unique(d.L,return_inverse=True)
    mu=np.bincount(g,d.targ)
    widths=(L[:,None]-np.arange(8)*64).clip(0,64)
    live=widths>0
    row=np.full(live.shape,-1,int);row[live]=np.arange(live.sum())
    i,k=np.where(d.valid>0)
    dst=row[g[i],k]
    assert len(dst)==len(x) and np.min(dst)==0
    weight=d.targ/mu[g]
    ix=torch.tensor(dst,dtype=torch.long)
    w=torch.tensor(weight[i],dtype=torch.float64)
    with np.load(BASE/'scatter_causal.npz') as z:
        within=z['dot'][:3]
        h=z['signed']
        scale=torch.tensor(z['scale'])
        assert np.array_equal(d.targ,z['p'])
    raw=np.stack([np.add.reduceat(a[np.argsort(g)]*weight[np.argsort(g),None,None],
            np.r_[0,np.bincount(g).cumsum()[:-1]],axis=0) for a in within])
    mean_dir=np.bincount(dst,weights=h[i,k]*weight[i])
    direct=np.outer(mean_dir,mean_dir)
    I=torch.zeros((len(mean_dir),len(mean_dir)),dtype=torch.float64)
    J=I.clone()
    check=0.;start=time.perf_counter()
    for a in range(0,COUNT,1536):
        b=min(a+1536,COUNT)
        sub=torch.from_numpy(x[:,a:b].copy()).double()
        sub.mul_(w[:,None])
        primal=torch.zeros((len(mean_dir),b-a),dtype=torch.float64)
        primal.index_add_(0,ix,sub)
        del sub
        I.addmm_(primal,primal.T)
        primal.mul_(scale[a:b])
        J.addmm_(primal,primal.T)
        if not a or b==COUNT or b%(1536*12)==0:
            print(b,round(time.perf_counter()-start,3),flush=True)
    gram=np.stack([I.numpy(),J.numpy(),direct])
    mean=np.broadcast_to(mu[:,None],live.shape)[live]
    norm=mean@gram@mean
    group=np.zeros_like(raw)
    for j in range(len(L)):
        z=row[j][live[j]]
        group[:,j,:len(z),:len(z)]=gram[:,z[:,None],z]
    eig=np.linalg.eigvalsh(raw-group)
    assert eig.min()>-1.e-8
    with np.load(CENTER/'moments_causal.npz') as z:truth=z['vectors2'][:3,0]
    error=float(np.max(abs(norm-truth)))
    assert error<1.e-8
    path=OUT/'gram.npz'
    serialize(path,gram=gram,second=raw,means=group,widths=widths,L=L,mu=mu,norm=norm,
              names=['identity','diagonal','direction'],min_eig=np.min(eig),maxerr=error,time=time.perf_counter()-start)
    print(len(L),len(mean_dir),np.min(eig),norm,truth,error,flush=True)
    write_json(OUT/'source.json',dict(gram=hash_of(path),program=hash_of(__file__),cache=hash_of(x.filename),
               catalog=hash_of(BASE/'scatter_causal.npz'),reference=hash_of(CENTER/'moments_causal.npz')))
if __name__=='__main__':run()
