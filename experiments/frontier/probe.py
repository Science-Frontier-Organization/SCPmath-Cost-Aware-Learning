"""Sufficient statistics of actual per-block, full-parameter gradients.
Stores exact (up to FP) within-story and group-mean Gram matrices, no dense gradient dumps.
"""
import time, json, sys, argparse
import torch
import torch.nn.functional as F
import numpy as np
from engine import tensors,model,RUN,load_state,Stories,COUNT,serialize,W,OUT
from corpus import ROOT
TARGET=OUT/'grad'
TARGET.mkdir(exist_ok=True,parents=True)

def block(net,d,i):
    """Sum of token gradients divided by true story size. No dropout or sampled labels."""
    y=d.y[i:i+1]
    a=net(d.x[i:i+1])
    ce=F.cross_entropy(a[0],y[0],reduction='sum')/int(d.lengths[d.owner[i]])
    g=torch.autograd.grad(ce,tuple(net.parameters()))
    grad=torch.cat([v.flatten() for v in g])
    o=a.detach()[0,:d.valid[i]].softmax(-1)
    o[torch.arange(d.valid[i]),y[0,:d.valid[i]]]-=1.
    proxy=o.sum(0)/int(d.lengths[d.owner[i]])
    return grad,proxy,ce.item()

def same(net,d,r,expected):
    idx=slice(d.starts[r],d.starts[r]+d.counts[r])
    out=net(d.x[idx])
    ce=F.cross_entropy(out.flatten(0,1),d.y[idx].flatten(),reduction='sum')/d.lengths[r]
    g=torch.cat([v.flatten() for v in torch.autograd.grad(ce,tuple(net.parameters()))])
    err=float((g-expected).norm()/g.norm())
    assert err<4e-5,err
    return err

def reference(net,d):
    # Frozen orientation and a diagonal second-moment metric based on train stories only.
    obs=np.random.default_rng(73177).choice(d.N,128,replace=False)
    m=torch.zeros(COUNT,dtype=torch.float64)
    ss=m.clone()
    for r in obs:
        sl=slice(d.starts[r],d.starts[r]+d.counts[r])
        y=net(d.x[sl])
        ce=F.cross_entropy(y.flatten(0,1),d.y[sl].flatten(),reduction='sum')/int(d.lengths[r])
        g=torch.cat([v.flatten() for v in torch.autograd.grad(ce,tuple(net.parameters()))]).double()
        m+=g
        ss+=g*g
    m/=len(obs)
    rms=(ss/len(obs)).sqrt()
    scale=1/(rms+.05*rms.median())
    scale/=scale.square().mean().sqrt()
    return m/m.norm(),scale,obs

def diagnostics(step,d,tr):
    p=TARGET/f'probe_{step}.npz'
    if p.exists():return
    _,net=model.models()
    if step:load_state(net,RUN/'snapshots'/f'full-04-800-{step}.npz')
    t0=time.perf_counter()
    axis,scale,cal=reference(net,tr)
    n=d.N
    h=d.max_cost
    keys=sorted(set((k,j) for k in d.counts for j in range(k)))
    pos={e:i for i,e in enumerate(keys)}
    ids=np.array([pos[k,j] for k,j in zip(d.counts[d.owner],d.j)])
    m=len(keys)
    # Sum vectors for every length/position cell. This supports exact bias of linear policies.
    sums=torch.zeros((m,COUNT),dtype=torch.float32)
    logit_sum=torch.zeros((m,512),dtype=torch.float64)
    dot=np.zeros((4,n,h,h),float)
    direction=np.zeros((n,h),float)
    losses=np.zeros(n,float)
    checks=[]
    for r,(k,i) in enumerate(zip(d.counts,d.starts)):
        g,proxy,ce=zip(*(block(net,d,y) for y in range(i,i+k)))
        g=torch.stack(g)
        if r%50==0:checks.append(same(net,d,r,g.sum(0)))
        proxy=torch.stack(proxy).double()
        loc=pos[k,0]
        sums[loc:loc+k]+=g
        logit_sum[loc:loc+k]+=proxy
        gd=g.double()
        signed=(gd@axis).view(-1,1)
        direction[r,:k]=signed[:,0].numpy()
        losses[r]=sum(ce)
        for t,b in enumerate([gd,gd*scale,signed,proxy]):
            dot[t,r,:k,:k]=(b@b.T).numpy()
    H=np.zeros((4,m,m),float)
    # Reduce group products by columns to stay within a modest working set.
    for i in range(0,COUNT,2048):
        v=sums[:,i:i+2048].double()
        s=v*scale[i:i+2048]
        H[0]+=(v@v.T).numpy()
        H[1]+=(s@s.T).numpy()
    projected=(sums.double()@axis).view(-1,1)
    H[2]=(projected@projected.T).numpy()
    H[3]=(logit_sum@logit_sum.T).numpy()
    for j in range(4):
        assert -1e-6< H[j].sum()/n**2 < dot[j].sum()/n+1.e-5
    duration=time.perf_counter()-t0
    serialize(p,metrics=np.array(['identity','diagonal','direction','offset']),dot=dot,mean_sum=H,
              direction=direction,nll=losses,counts=d.counts,lengths=d.lengths,keys=np.array(keys),
              ids=ids,check=np.array(checks),calibration=cal,axis=axis.numpy(),scale=scale.numpy(),sec=duration)
    print('snap',step,'s',round(duration,3),'relative error',max(checks),'var',
          dot.sum((1,2,3))/n-H.sum((1,2))/n**2,flush=True)
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--steps',type=int,nargs='+',default=[0,1024,2048,4096])
    d=tensors(Stories('probe'))
    tr=tensors(Stories('train'))
    for step in a.parse_args().steps: diagnostics(step,d,tr)
