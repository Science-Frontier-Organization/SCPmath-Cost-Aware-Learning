"""Observed gradients of a true causal model, no prefix reset inside 512 tokens."""
import argparse,time
import numpy as np
from engine import torch,F,model,load_state,COUNT,RUN,serialize,W
from causal_data import SEQ,Segments,M

def flatten(obj,net,retain_graph=False):
    return torch.cat([a.flatten() for a in torch.autograd.grad(obj,tuple(net.parameters()),retain_graph=retain_graph)])

def norm_ref(net,train):
    j=np.random.default_rng(55361).choice(train.n,192,p=train.targ)
    mean=torch.zeros(COUNT,dtype=torch.float64)
    sq=mean.clone()
    for i in j:
        s=int(train.L[i])
        a=net(train.x[i:i+1,:s])
        loss=F.cross_entropy(a[0],train.y[i,:s])
        g=flatten(loss,net).double()
        mean+=g
        sq+=g*g
    rms=(sq/len(j)).sqrt()
    scale=1/(rms+.05*rms.median())
    scale/=scale.square().mean().sqrt()
    return mean/mean.norm(),scale,j

def measure(net,d,train,name,custom=None):
    target=SEQ/'grad'/f'{d.name}_{name}.npz'
    if target.exists():return
    axis,scale,j=norm_ref(net,train)
    start=time.perf_counter()
    dot=np.zeros((4,d.n,M,M))
    nll=np.zeros((d.n,M))
    gfull=torch.zeros((d.n,COUNT))
    offset=torch.zeros((d.n,512))
    signed=np.zeros((d.n,M))
    # Store exact aggregate means for the fixed prefix counterfactuals.
    fixed=torch.zeros((4,COUNT),dtype=torch.float64)
    fp=torch.zeros((4,512),dtype=torch.float64)
    tests=[]
    for i,(t,k) in enumerate(zip(d.L,d.K)):
        t=int(t)
        k=int(k)
        word=d.x[i:i+1,:t]
        y=d.y[i,:t]
        logits=net(word)[0]
        loss=F.cross_entropy(logits,y,reduction='none')/t
        s=F.pad(loss,(0,k*W-t)).reshape(k,W).sum(1)
        nll[i,:k]=s.detach().numpy()
        b=logits.detach().softmax(-1)
        b[torch.arange(t),y]-=1.
        f=F.pad(b,(0,0,0,k*W-t)).reshape(k,W,512).sum(1).double()/t
        g=torch.stack([flatten(s[a],net,a+1<k) for a in range(k)]).double()
        if i%37==0:
            # Causal equivalence of loss on padded, shorter, and full forward graphs.
            for h in sorted(set([1,min(3,k),k])):
                v=net(d.x[i:i+1,:h*W])
                ce=F.cross_entropy(v[0],d.y[i,:h*W],reduction='sum')/t
                hgrad=flatten(ce,net).double()
                rel=float((hgrad-g[:h].sum(0)).norm()/hgrad.norm())
                assert rel<8.e-5,(rel,i,h)
                tests.append(rel)
        for ell,h in enumerate((8,1,2,4)):
            factor=d.targ[i]*t/min(t,h*W)
            fixed[ell]+=g[:h].sum(0)*factor
            fp[ell]+=f[:h].sum(0)*factor
        gfull[i]=g.sum(0)
        offset[i]=f.sum(0)
        o=(g@axis).view(-1,1)
        signed[i,:k]=o[:,0].numpy()
        for m,a in enumerate((g,g*scale,o,f)):
            dot[m,i,:k,:k]=(a@a.T).numpy()
        if i%100==0:print('causal gradients',name,i,round(time.perf_counter()-start,2),flush=True)
    grams=np.zeros((4,d.n,d.n))
    for a in range(0,COUNT,2048):
        x=gfull[:,a:a+2048].double()
        w=x*scale[None,a:a+2048]
        grams[0]+=(x@x.T).numpy()
        grams[1]+=(w@w.T).numpy()
    grams[2]=np.outer(signed.sum(1),signed.sum(1))
    grams[3]=(offset.double()@offset.double().T).numpy()
    fixed_gram=np.stack([(u@u.T).numpy() for u in (fixed,fixed*scale,(fixed@axis).view(-1,1),fp)])
    mean=(grams@d.targ)@d.targ
    diff=max(abs(mean/fixed_gram[:,0,0]-1))
    assert diff<1.e-4
    print('causal gradients done',name,d.n,float(max(tests)),diff,round(time.perf_counter()-start,2),flush=True)
    serialize(target,metrics=np.array(['identity','diagonal','direction','offset']),dot=dot,
        cross=grams,fixed_gram=fixed_gram,nll=nll,p=d.targ,axis=axis,scale=scale,calibration=j,
        K=d.K,L=d.L,owner=d.owner,offset=d.offset,signed=signed,checks=tests,mean_check=diff,sec=time.perf_counter()-start)
def main():
    a=argparse.ArgumentParser()
    a.add_argument('--states',type=int,nargs='+',default=[0,4096])
    a.add_argument('--split',choices=['probe','pilot2'],default='probe')
    arg=a.parse_args()
    tr=Segments('train').attach()
    d=Segments(arg.split).attach()
    for st in arg.states:
        _,net=model.models()
        if st:load_state(net,RUN/'snapshots'/f'full-04-800-{st}.npz')
        measure(net,d,tr,st)
if __name__=='__main__':main()
