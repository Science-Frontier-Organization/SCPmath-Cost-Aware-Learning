"""FP32 dense causal decoder. One price per actual length. No padding, no packed stories."""
import os,time,math,sys,platform
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[name]='1'
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from design import WIDTH as W,HEADS as H,LAYERS,VOCAB,BINS,G,Plan,build,flop,thresholds
from functools import lru_cache
timer=time.perf_counter
def setup():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)
    if hasattr(torch.backends.cuda,'enable_cudnn_sdp'):torch.backends.cuda.enable_cudnn_sdp(False)
    torch.use_deterministic_algorithms(True)
    assert torch.get_default_dtype()==torch.float32
def env():
    assert torch.cuda.is_available()
    return dict(python=sys.version,system=platform.platform(),host=platform.node(),torch=str(torch.__version__),
        numpy=np.__version__,cuda=torch.version.cuda,device=torch.cuda.get_device_name(),
        capacity=torch.cuda.get_device_properties(0).total_memory,
        threads=torch.get_num_threads(),interop=torch.get_num_interop_threads(),mask=sorted(os.sched_getaffinity(0)),
        cublas=os.environ.get('CUBLAS_WORKSPACE_CONFIG'),tf32=torch.backends.cuda.matmul.allow_tf32,
        fp=torch.get_float32_matmul_precision(),deterministic=torch.are_deterministic_algorithms_enabled(),
        math_sdp=torch.backends.cuda.math_sdp_enabled(),flash_sdp=torch.backends.cuda.flash_sdp_enabled(),
        efficient_sdp=torch.backends.cuda.mem_efficient_sdp_enabled())
def sync(dev):
    if dev!='cpu':torch.cuda.synchronize()
def rotate(q,cs,sn):
    a,b=q.chunk(2,-1)
    return torch.cat([cs*a-sn*b,sn*a+cs*b],-1)
class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.an=nn.LayerNorm(W)
        self.att=nn.Linear(W,3*W,bias=False)
        self.finish=nn.Linear(W,W,bias=False)
        self.ff=nn.Sequential(nn.LayerNorm(W),nn.Linear(W,W*2,bias=False),nn.GELU(),nn.Linear(W*2,W,bias=False))
    def forward(self,x,cs,sn):
        B,T=x.shape[:2]
        q,k,v=self.att(self.an(x)).view(B,T,3,H,W//H).permute(2,0,3,1,4).unbind(0)
        a=F.scaled_dot_product_attention(rotate(q,cs,sn),rotate(k,cs,sn),v,is_causal=True,dropout_p=0.)
        y=x+self.finish(a.transpose(1,2).reshape(B,T,W))
        return y+self.ff(y)
class Net(nn.Module):
    def __init__(self,L):
        super().__init__()
        self.embed=nn.Embedding(VOCAB,W)
        self.layers=nn.ModuleList([Block() for _ in range(LAYERS)])
        self.out=nn.Sequential(nn.LayerNorm(W),nn.Linear(W,VOCAB,bias=False))
        a=torch.arange(L)[:,None]*10000.**(-torch.arange(0,W//H,2).float()/(W//H))
        self.register_buffer('cs',a.cos(),persistent=False);self.register_buffer('sn',a.sin(),persistent=False)
    def forward(self,x):
        h=self.embed(x);t=x.shape[-1]
        for block in self.layers:h=block(h,self.cs[:t],self.sn[:t])
        return self.out(h)
def model(L,seed,dev):
    torch.manual_seed(seed)
    return Net(L).to(dev)
def optimizer(net,plan):
    return torch.optim.AdamW(net.parameters(),lr=plan.lr,betas=(.9,.95),eps=1.e-8,
                              weight_decay=.01,foreach=False,fused=False)
@lru_cache(maxsize=5)
def data(domain,L,which):
    arrays,meta=build(domain,L,which)
    return [torch.from_numpy(x) for x in arrays],meta
def loss(net,b):
    v=net(b[:,:-1])
    lp=F.log_softmax(v,dim=-1)
    return -lp.gather(2,b[:,1:,None]).squeeze(-1),lp
def grads(net):
    return torch.cat([p.grad.detach().reshape(-1) for p in net.parameters()])
def vector(net):
    return torch.cat([p.detach().reshape(-1) for p in net.parameters()])
def proxy(lp,labels,k,s):
    a=lp.detach().exp()
    a.scatter_add_(2,labels.unsqueeze(-1),-torch.ones_like(labels,dtype=a.dtype).unsqueeze(-1))
    blocks=a.view(k,s,VOCAB).sum(1)/(k*s)
    return F.pad(blocks,(0,0,0,8-k)).cpu().numpy()
def update(net,opt,bank,plan,rows,dev,events=None):
    # The selected batch is immutable. The suffix of an unpaid row is never forwarded.
    groups={}
    for g,h,i,z in rows:groups.setdefault(h,[]).append((g,i,z))
    proxy_sec=input_sec=0.;observed=0
    if events:events[0].record()
    opt.zero_grad(set_to_none=True)
    for h,pool in groups.items():
      limit=4 if plan.L<=4096 else 1
      for a in range(0,len(pool),limit):
        items=pool[a:a+limit]
        tick=timer()
        t=h*plan.s
        inp=torch.stack([bank[g][i,:t+1] for g,i,z in items]).to(device=dev,dtype=torch.long)
        coeff=torch.from_numpy(np.array([z[:h] for g,i,z in items],dtype='f4')).to(dev)
        input_sec+=timer()-tick
        ce,lp=loss(net,inp)
        obj=(ce.view(len(items),h,plan.s).sum(-1)*coeff).sum()
        if plan.adapt:
            for j,(g,i,z) in enumerate(items):
                if h==G[g]:
                    sync(dev);tick=timer()
                    plan.observe(g,proxy(lp[j:j+1],inp[j:j+1,1:],h,plan.s))
                    proxy_sec+=timer()-tick;observed+=t
        obj.backward()
    opt.step()
    plan.n+=len(rows)
    if events:events[1].record()
    sync(dev)
    return dict(input_cpu_submit=input_sec,proxy_seconds=proxy_sec,proxy_tokens=observed,
       cuda_span=events[0].elapsed_time(events[1])*.001 if events else 0.)
def init_state(net):
    return {k:v.detach().clone() for k,v in net.named_parameters()}
def restore(net,weights):
    with torch.no_grad():
        for k,v in net.named_parameters():v.copy_(weights[k])
def groupsize(L):
    return max(1,min(16,2*(4096**2)//(L*L)))
@torch.no_grad()
def score(net,bank,domain,dev,ablate=False):
    out=[]
    for g,a in enumerate(bank):
        t=a.size(1)-1
        rows=[]
        for block in a.split(groupsize(t)):
            b=block.to(device=dev,dtype=torch.long)
            ce,lp=loss(net,b)
            hit=(lp.argmax(-1)==b[:,1:]).float()
            tail=t*3//4
            cols=[ce.mean(1),hit.mean(1),ce[:,tail:].mean(1),hit[:,tail:].mean(1)]
            if domain=='keys':
                cols.extend([ce[:,tail+3::4].mean(1),hit[:,tail+3::4].mean(1)])
            if ablate:
                local,p=loss(net,b[:,tail:])
                cols.extend([local.mean(1),(p.argmax(-1)==b[:,tail+1:]).float().mean(1)])
                if domain=='keys':
                    cols.extend([local[:,3::4].mean(1),(p[:,3::4].argmax(-1)==b[:,tail+4::4]).float().mean(1)])
            rows.append(torch.stack(cols,1).cpu().numpy())
        out.append(np.concatenate(rows))
    return np.stack(out)
def summary(arr):
    z=arr.astype(float).mean(axis=(0,1))
    a=dict(ce=z[0],accuracy=z[1],tail_ce=z[2],tail_acc=z[3],long_ce=arr[1,:,0].astype(float).mean(),
           long_acc=arr[1,:,1].astype(float).mean())
    return a
def pair_events(dev):
    if dev=='cpu':return None
    pair=[torch.cuda.Event(enable_timing=True) for _ in range(2)]
    for v in pair:v.record()
    sync(dev)
    return pair
def train(job,K,dev='cuda',on_mark=None):
    stage,domain,L,arm,cell,seed=job
    assert stage in ('dev','test','probe')
    tick=timer()
    trainbank,traindata=data(domain,L,'train')
    data_sec=timer()-tick
    events=pair_events(dev)
    if dev!='cpu':torch.cuda.reset_peak_memory_stats()
    sync(dev);tick=timer()
    plan=Plan(arm,L,cell,seed)
    net=model(L,seed,dev);opt=optimizer(net,plan)
    sync(dev);startup=timer()-tick
    remaining=thresholds(L,K)
    if stage!='test':remaining={'F100':remaining['F100']}
    snapshots={};marks={};trace=[];rule={}
    counted=dict(steps=0,flops=0,causal_flops=0,tokens=0,sequences=0,seconds=0.,cuda_span=0.,
        proxy_tokens=0,proxy_seconds=0.,input_cpu_submit=0.,sampling=0.,calibration=0.)
    while remaining:
        tic=timer()
        plan.refresh()
        reftime=timer()-tic
        rows=plan.draw()
        sec=timer()-tic
        plus=dict(flops=sum(flop(h*plan.s) for g,h,i,z in rows),tokens=sum(h*plan.s for g,h,i,z in rows))
        crossed=[tag for tag,(m,b) in remaining.items() if counted[m]+plus[m]>b]
        sel=timer()-tic
        if crossed:
            assert counted['steps']>0 or set(crossed)=={'Tshared'}
            step=counted['steps']
            if step not in snapshots:
                snapshots[step]=init_state(net)
                sync(dev)
            for tag in crossed:
                unit,cap=remaining.pop(tag)
                marks[tag]=dict(**counted,unit=unit,cap=cap,next_charge=plus[unit],terminal_plan=sel,
                    train_total=startup+counted['seconds']+sel,under=cap-counted[unit])
                if tag=='F100':
                    rule=dict(w=plan.w.copy(),q=plan.q.copy(),beta=plan.beta.copy(),completed=plan.complete,n=plan.n)
            if on_mark:on_mark(crossed,counted)
            if not remaining:break
        before=timer()
        extra=update(net,opt,trainbank,plan,rows,dev,events)
        seconds=sel+timer()-before
        for k,v in extra.items():counted[k]+=v
        counted['seconds']+=seconds;counted['sampling']+=sec-reftime;counted['calibration']+=reftime
        counted['steps']+=1;counted['sequences']+=len(rows)
        counted['flops']+=plus['flops'];counted['tokens']+=plus['tokens']
        counted['causal_flops']+=sum(flop(h*plan.s,False) for g,h,i,z in rows)
        trace.append([seconds,sec-reftime,reftime,extra['proxy_seconds'],extra['input_cpu_submit'],extra['cuda_span'],
                      [[g,h,i] for g,h,i,z in rows]])
    training_peak=torch.cuda.max_memory_allocated() if dev!='cpu' else 0
    sync(dev);tick=timer()
    if stage=='probe':
        # Dry throughput only, using training rows even in scoring.
        held=[t[:8] for t in trainbank];holdmeta=[]
    else:held,holdmeta=data(domain,L,stage)
    arrays={}
    main_step=marks['F100']['steps']
    for step,st in sorted(snapshots.items()):
        restore(net,st)
        ab=(step==main_step and stage=='test')
        metrics=score(net,held,domain,dev,ab)
        arrays['rows_'+str(step)]=metrics
        for key,m in marks.items():
            if m['steps']==step:m.update(summary(metrics))
    arrays['params']=torch.cat([a.flatten() for a in snapshots[main_step].values()]).cpu().numpy()
    sync(dev)
    result=dict(job=job,K=K,setup=startup,data=data_sec,eval_seconds=timer()-tick,marks=marks,
        rule=rule,history=plan.hist,trace=trace,train_meta=traindata,eval_meta=holdmeta,train_peak=training_peak,
        peak=torch.cuda.max_memory_allocated() if dev!='cpu' else 0,
        reserved=torch.cuda.max_memory_reserved() if dev!='cpu' else 0)
    if not np.isfinite(arrays['params']).all():raise FloatingPointError('model')
    assert all(np.isfinite(x).all() for x in arrays.values())
    return result,arrays
