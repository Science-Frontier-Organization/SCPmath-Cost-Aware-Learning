"""Predict the frozen teacher's final state from intermediate blocks.
Only selected rows run its remaining blocks. No teacher gradient is required.
"""
import sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
import torch
from torch.nn import functional as F
import numpy as np
from model import models,examples,rms,rotate
from experiment import P,L,kl,rollout,counts
RUN=HERE/'results'


def stack(t,x,start,end):
    b,n=x.shape[:2]
    c,s=t.cos[:n],t.sin[:n]
    for i in range(start,end):
        a=rms(x,t.an[i])
        q=rotate(F.linear(a,t.wq[i]).view(b,n,8,8),c,s)
        k=rotate(F.linear(a,t.wk[i]).view(b,n,4,8),c,s).repeat_interleave(2,dim=2)
        v=F.linear(a,t.wv[i]).view(b,n,4,8).repeat_interleave(2,dim=2)
        u=F.scaled_dot_product_attention(q.transpose(1,2),k.transpose(1,2),v.transpose(1,2),is_causal=True)
        x=x+F.linear(u.transpose(1,2).reshape(b,n,64),t.wo[i])
        h=rms(x,t.fn[i])
        x=x+F.linear(F.silu(F.linear(h,t.w1[i]))*F.linear(h,t.w3[i]),t.w2[i])
    return x


@torch.no_grad()
def fit(t,x,depths):
    # Fit on real training prefixes only. An intercept is added by centering.
    f=F.embedding(x,t.emb)
    features={}
    for i in range(t.n):
        f=stack(t,f,i,i+1)
        if i+1 in depths:
            features[i+1]=rms(f,t.norm).flatten(0,1).double()
    y=rms(f,t.norm).flatten(0,1).double()
    out={}
    for d,a in features.items():
        am=a.mean(0)
        ym=y.mean(0)
        v=a-am
        mat=v.T@v
        mat.diagonal().add_(mat.trace()*.001/mat.shape[0])
        w=torch.linalg.solve(mat,v.T@(y-ym))
        out[d]=(w.float(),(ym-am@w).float())
    return out


@torch.no_grad()
def target(t,x,d,bridge,subset,scale=1.0):
    n=x.shape[0]
    h=stack(t,F.embedding(x,t.emb),0,d)
    w,b=bridge
    g=torch.addmm(b,rms(h,t.norm).flatten(0,1),w).view_as(h)
    if len(subset):
        exact=rms(stack(t,h[subset],d,t.n),t.norm)
        g[subset]+=scale*n/len(subset)*(exact-g[subset])
    return F.linear(g,t.emb)


def work(n,d=5,m=0,gen=True):
    # Dominant matmul FLOPs: attention causal pairs, 4 projections, 3 FFN,
    # token head, teacher bridge, student sampling + fwd + backward.
    t=P-1+L
    layer=2*t*(64*192+3*64*172)+2*64*t*(t+1)
    head=2*t*64*512
    student=n*(3*(3*layer+head)+(3*layer+head-2*(P-1)*64*512 if gen else 0))
    teacher=0 if d==0 else (n*d+(5-d)*m)*layer+n*head+n*(2*t*64**2 if d<5 else 0)
    return student, teacher


def fit_ops(n=64):
    length=P-1+L
    # No vocabulary head in ridge calibration.
    return work(n)[1]-2*length*n*64*512+4*length*n*64**2+2*64**3


def valid(seq):
    y=seq[:,P:]
    stops=(y==1)|(y==2)
    return (stops.long().cumsum(1)-stops.long()==0)


def grad(s,logits,z,mask):
    loss=(kl(logits[:,P-1:],z[:,P-1:])*mask).sum()/(len(mask)*L)
    return torch.cat([g.flatten() for g in torch.autograd.grad(loss,tuple(s.parameters()),retain_graph=True)])


def pilot():
    import csv
    data,_=examples()
    t,s=models()
    ds=[1,2,3,4]
    w=fit(t,data[:64,:P-1+L],ds)
    assert sum(work(24))==counts('full')[2]
    rows=[]
    for step,source in [(0,None),(48,'full_301_mid'),(96,'full_301_weights')]:
        if source:
            with np.load(HERE.parent/'results/runs'/(source+'.npz')) as f:
                s.load_state_dict({k:torch.tensor(f[k]) for k in f.files})
        x=data[11000:11128,:P]
        seq=rollout(s,x,torch.rand(len(x),L,generator=torch.Generator().manual_seed(9126)),len(x),L,L)
        u=seq[:10,:-1]
        out=s(u)
        baseline=grad(s,out,t(u),valid(seq[:10]))
        assert torch.equal(t(u),F.linear(rms(stack(t,F.embedding(u,t.emb),0,5),t.norm),t.emb))
        err={}
        for d in ds:
            g=[grad(s,out,target(t,u,d,w[d],j),valid(seq[:10])) for j in (torch.arange(5),torch.arange(5,10))]
            err[d]=float((.5*(g[0]+g[1])-baseline).norm()/baseline.norm())
            assert err[d]<2e-5
        total=0.
        norms=0.
        for v in seq:
            u=v[None,:-1]
            mask=valid(v[None,:])
            logits=s(u)
            exact=grad(s,logits,t(u),mask)
            e=[grad(s,logits,target(t,u,d,w[d],[]),mask) for d in ds]
            A=torch.stack([exact]+[exact-z for z in e]).double()
            total=total+A
            norms=norms+A.square().sum(1)
        tr=norms-(total.square().sum(1)/len(seq))
        for i,d in enumerate(ds):
            r=float(tr[i+1]/tr[0])
            c=sum(work(24,d,12))/sum(work(24))
            row=dict(snapshot=step,depth=d,residual_ratio=r,step_saved=1-c,threshold=1/c-1,
                     equal_mse_cost=c*(1+r),relative_gradient_error=err[d])
            rows.append(row)
            print(step,d,*[round(row[k],5) for k in ('residual_ratio','step_saved','equal_mse_cost')],flush=True)
    RUN.mkdir(exist_ok=True,parents=True)
    with (RUN/'pilot.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__=='__main__':
    pilot()
