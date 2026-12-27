"""Device operations for the frozen project. Imported only after the workspace is selected.
No experimental policy, optimizer, bill, seed, split, padding size or scoring rule is selected here.
"""
import time
import numpy as np
import causal_train as ct
import effects_train as et
import marginal_train as mt
from causal_train import torch,F,M,W,UNIT
from common import require
from torch.nn.attention import sdpa_kernel,SDPBackend
cpu_models=ct.model.models
cpu_update=ct.update
cpu_score=ct.score
MODULE={'causal':ct,'effects':et,'marginal':mt}

def configure(index):
    torch.cuda.set_device(index)
    device=torch.device('cuda',index)
    require(torch.get_default_dtype()==torch.float32 and not torch.is_autocast_enabled('cuda'),'no autocast')
    torch.backends.fp32_precision='ieee'
    torch.backends.cuda.matmul.fp32_precision='ieee'
    torch.backends.cudnn.fp32_precision='ieee'
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.use_deterministic_algorithms(True,warn_only=False)
    require(torch.backends.cuda.matmul.fp32_precision=='ieee','TF32 must be disabled')
    torch.cuda.reset_peak_memory_stats(device)
    return device
def arithmetic():
    return dict(default_dtype=str(torch.get_default_dtype()),cudnn=torch.backends.cudnn.fp32_precision,
      matmul=torch.backends.cuda.matmul.fp32_precision,deterministic=torch.are_deterministic_algorithms_enabled(),
      sdpa='MATH only on CUDA',autocast=torch.is_autocast_enabled('cuda'),cpu_threads=torch.get_num_threads())
def math_only():
    return sdpa_kernel([SDPBackend.MATH])
def sync(device):
    if device.type=='cuda':torch.cuda.synchronize(device)
def dev(net):return next(net.parameters()).device
def neglog(lp,y):
    # A single target per row. This avoids a CUDA NLLLoss reduction under strict determinism.
    # -100 is the only ignored label in evaluation. The training path has no padding.
    return (-lp.gather(-1,y.clamp_min(0).unsqueeze(-1)).squeeze(-1)).masked_fill(y==-100,0.)
def evaluate_batch(net,x,y,end):
    device=dev(net)
    y=y.to(device);end=end.to(device)
    v=net(x.to(device))
    require(v.dtype==torch.float32,'unexpected logits dtype')
    loss=neglog(F.log_softmax(v,dim=-1),y)
    hit=v.argmax(-1)==y
    return torch.stack([loss.sum(1),hit.sum(1),(loss*end).sum(1),(hit&end).sum(1)],1).cpu()
@torch.inference_mode()
def score(net,d):
    out=np.zeros((d.N,4),float)
    for k in range(1,M+1):
        j=np.where(d.K==k)[0]
        t=k*W
        block=16 if k<=5 else 10
        for a in range(0,len(j),block):
            ix=j[a:a+block]
            v=evaluate_batch(net,d.x[ix,:t],d.y[ix,:t],d.tail[ix,:t])
            np.add.at(out,d.owner[ix],v.numpy().astype(float))
    L=d.story_lengths
    tail=L-2*L//3
    out/=np.stack([L,L,tail,tail],1)
    require(np.isfinite(out).all(),'invalid score')
    return out.astype('f')
def update(net,opt,d,plan,bill,rest):
    device=dev(net)
    sync(device)
    start=time.perf_counter()
    info=plan.sample(rest)
    lr=ct.P.rate(plan.lr,plan.schedule,bill/UNIT)
    opt.param_groups[0]['lr']=lr
    i,k,h,t,c,w,qend,coef=info
    tproxy=0.
    tplan=time.perf_counter()-start
    if plan.adaptive:
        st=time.perf_counter()
        proxy=np.zeros((len(i),M,512),float)
        tproxy+=time.perf_counter()-st
    obj=0.
    nproxy=0
    opt.zero_grad(set_to_none=True)
    batches=0
    for L in np.unique(t):
        st=time.perf_counter()
        select=np.where(t==L)[0]
        ids=torch.from_numpy(i[select])
        x=d.x[ids,:L].to(device)
        y=d.y[ids,:L].to(device)
        f=torch.from_numpy(coef[select].astype('f')).repeat_interleave(W,1)[:,:L].to(device)
        tplan+=time.perf_counter()-st
        batches+=1
        pred=net(x)
        require(pred.dtype==f.dtype==torch.float32,'precision drift')
        lp=F.log_softmax(pred,dim=-1)
        loss=neglog(lp,y)
        objective=(loss*f).sum()
        if plan.adaptive:
            st=time.perf_counter()
            with torch.no_grad():
                mask=h[select]==k[select]
                if mask.any():
                    sel=torch.as_tensor(np.flatnonzero(mask),device=device)
                    a=lp.detach().index_select(0,sel).exp()
                    labels=y.index_select(0,sel)
                    a.scatter_add_(2,labels.unsqueeze(-1),-torch.ones_like(labels,dtype=a.dtype).unsqueeze(-1))
                    chunk=F.pad(a,(0,0,0,int(-L%W))).reshape(len(a),-1,W,512).sum(2)/int(L)
                    proxy[select[mask],:chunk.shape[1]]=chunk.cpu().numpy()
                    nproxy+=int(L*len(a))
            tproxy+=time.perf_counter()-st
        obj+=float(objective.detach())
        objective.backward()
    opt.step()
    if plan.adaptive:
        st=time.perf_counter()
        plan.observe(info,proxy)
        tproxy+=time.perf_counter()-st
    sync(device)
    total=time.perf_counter()-start
    return info,(np.sum(c),len(i),np.sum(t),batches,lr,obj,tplan,tproxy,total,nproxy)
def install(device):
    # Only this worker's module references change. No frozen files are edited.
    def models():
        teacher,student=cpu_models()
        return teacher,student.to(device)
    ct.model.models=models
    ct.update=update
    ct.score=score
    return MODULE

def plans(tr,row,device):
    u=MODULE[row['kind']]
    net=cpu_models()[1].to(device)
    plan_type=ct.P.Plan if u is ct else u.Plan
    plan=plan_type(tr,row['family'],row['cell'],row['seed'])
    opt=et.Correction(net,plan) if u is et else ct.optimizer(net,plan.lr)
    return net,plan,opt

class CpuOutput(torch.nn.Module):
    """Keep original CPU summary, autograd traversal and float64 accumulations."""
    def __init__(self,net,device):
        super().__init__()
        self.device=device
        self.net=net.to(device)
        self.train(net.training)
    def forward(self,x):
        return self.net(x.to(self.device)).cpu()

def bridge(device):
    import catalog_replicate as source,cal_forward as cal,causal_grad as grad,quota_collect as quota
    original=grad.flatten
    def load(label):return CpuOutput(source.get_model(label),device)
    def flatten(*a,**kw):return original(*a,**kw).cpu()
    cal.get_model=quota.get_model=load
    grad.flatten=quota.flatten=flatten
    return cal,quota
