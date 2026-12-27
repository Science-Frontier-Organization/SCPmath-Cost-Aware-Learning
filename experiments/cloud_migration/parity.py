"""Fixed TRAIN-only arithmetic probes for a future explicitly authorized migration.
These are three updates per frozen anchor, not a development or confirmation run.
"""
from contextlib import nullcontext
from copy import copy
from time import perf_counter
import numpy as np
import cuda_adapter as ad
from cuda_adapter import torch,ct,F
from common import require,read,BASE

# Chosen before any cloud run. These are numerical checks, never quality tolerances.
# Each tensor must satisfy both a maximum absolute test and an L2 relative test.
LIMITS={'inputs':(0.,0.),'design':(1.e-10,1.e-9),'saved_loss':(1.e-4,5.e-5),
        'loss':(5.e-4,2.e-4),'gradient':(7.e-4,1.e-3),'weights':(2.e-3,1.e-4),
        'logits':(4.e-4,5.e-5),'summary':(4.e-4,1.e-4),'gram':(5.e-4,2.e-4),
        'adam_m':(1.e-4,1.e-3),'adam_v':(1.e-5,2.e-3),'evaluation':(2.e-4,5.e-5),
        'adaptive_proxy':(5.e-5,5.e-5)}
def compare(traces,kind,label,x,y):
    def arr(v):
        return np.asarray(v.detach().cpu() if isinstance(v,torch.Tensor) else v,dtype='f8')
    x,y=arr(x),arr(y)
    require(x.shape==y.shape and np.isfinite(x).all() and np.isfinite(y).all(),label+' nonfinite or shape drift')
    err=(x-y).ravel()
    delta=float(np.max(np.abs(err),initial=0.))
    rel=float(np.linalg.norm(err)/max(np.linalg.norm(x.ravel()),1.e-12))
    high,ratio=LIMITS[kind]
    traces.append(dict(test=label,metric=kind,max_abs=delta,l2_relative=rel,
                     count=x.size,unequal=int(np.count_nonzero(err)),passed=bool(delta<=high and rel<=ratio)))
def subset(d,n=64):
    """Evaluation shapes, using train stories only, never reading from test or test2."""
    small=copy(d)
    small.N=n
    small.n=int(np.sum(d.owner<n))
    small.story_lengths=d.story_lengths[:n]
    for name in ('x','y','tail','owner','K','L'):
        setattr(small,name,getattr(d,name)[:small.n])
    require(np.all(small.owner<n) and small.L.sum()==small.story_lengths.sum(),'train prefix mismatch')
    return small
def vec(net,opt):
    raw=opt.opt if hasattr(opt,'opt') else opt
    w=list(net.parameters())
    def cat(v):return torch.cat([a.detach().flatten() for a in v]).cpu()
    return {'gradient':cat(p.grad for p in w),'weights':cat(w),
       'adam_m':cat(raw.state[p]['exp_avg'] for p in w),'adam_v':cat(raw.state[p]['exp_avg_sq'] for p in w)}
def capture(plan):
    record=[]
    if plan.adaptive:
        observe=plan.observe
        def wrapper(info,proxy):
            record.append(proxy.copy());observe(info,proxy)
        plan.observe=wrapper
    return record
def checks(tr,device,traces):
    import cal_forward as cf,cal_common as cc,catalog_replicate as cr
    isgpu=device.type=='cuda'
    def mode():return ad.math_only() if isgpu else nullcontext()
    source=read(BASE/'local_audit/cpu_first_steps.json')
    for fam,row in source.items():
        torch.manual_seed(row['seed'])
        a,pa,oa=ad.plans(tr,row,torch.device('cpu'))
        proxy_a=capture(pa)
        if isgpu:
            b,pb,ob=ad.plans(tr,row,device)
            proxy_b=capture(pb)
        bill=0
        for j in range(3):
            tag=f'{fam}:{row["seed"]}:{j}'
            remain=ct.P.GRID[0]*ct.UNIT-bill
            ai,sa=ad.cpu_update(a,oa,tr,pa,bill,remain)
            av=np.column_stack(ai)
            if j==0:
                old=np.column_stack([row['selection'],row['coefficients']])
                compare(traces,'inputs',tag+'/stored_billing',old[:,:5],av[:,:5])
                compare(traces,'design',tag+'/stored_policy',old[:,5:],av[:,5:])
                compare(traces,'inputs',tag+'/lr',row['lr'],sa[4])
                compare(traces,'saved_loss',tag+'/Windows-CPU',row['loss'],sa[5])
            if isgpu:
                with mode():bi,sb=ad.update(b,ob,tr,pb,bill,remain)
                bv=np.column_stack(bi)
                compare(traces,'inputs',tag+'/items',av[:,:5],bv[:,:5])
                compare(traces,'design',tag+'/policy',av[:,5:],bv[:,5:])
                compare(traces,'inputs',tag+'/work',[*sa[:5],sa[-1]],[*sb[:5],sb[-1]])
                compare(traces,'loss',tag,sa[5],sb[5])
                if pa.adaptive:compare(traces,'adaptive_proxy',tag,proxy_a[-1],proxy_b[-1])
                wa,wb=vec(a,oa),vec(b,ob)
                for metric in wa:compare(traces,metric,tag,wa[metric],wb[metric])
            bill+=int(sa[0])
        del a,pa,oa
        if isgpu:del b,pb,ob
    if not isgpu:return
    # Frozen checkpoints used by the gradient extraction and the calibration study.
    for label in ('causal','initial','reset64'):
        a=cr.get_model(label)
        b=ad.CpuOutput(cr.get_model(label),device)
        for k in (1,4,8):
            ids=np.flatnonzero(tr.K==k)[:2]
            require(len(ids)>0,'missing train probe length')
            t=k*ct.W
            x=tr.x[ids,:t];y=tr.y[ids,:t];tag=f'{label}/group{k}'
            left=a(x)
            with mode():right=b(x)
            compare(traces,'logits',tag,left,right)
            with torch.no_grad():
                ok=y!=-100
                compare(traces,'inputs',tag+'/top1',left.argmax(-1)[ok],right.argmax(-1)[ok])
                first=cf.summarize(left.detach().clone(),y)
                second=cf.summarize(right.detach().clone(),y)
                for name,v,w in zip(('q','hit','alt','gap','prior','nll'),first,second):
                    if name!='prior':compare(traces,'inputs' if name in ('hit','alt') else 'summary',tag+'/'+name,v[ok.numpy()],w[ok.numpy()])
                compare(traces,'inputs',tag+'/bin',cc.bins(first[0])[ok.numpy()],cc.bins(second[0])[ok.numpy()])
                for eta in cc.GRID:
                    pred=[cc.correct(z[3],z[1],z[2],z[4],eta)[ok.numpy()] for z in (first,second)]
                    compare(traces,'inputs',tag+'/cal_'+str(eta),*pred)
            def blocks(net,v):
                losses=F.cross_entropy(v.flatten(0,1),y.reshape(-1),reduction='none').view(len(ids),k,ct.W)
                s=losses.sum((0,2))/ok.sum()
                return torch.stack([cr.flatten(s[h],net,h+1<k).cpu().double() for h in range(k)])
            u=blocks(a,left)
            with mode():v=blocks(b,right)
            compare(traces,'gradient',tag+'/blocks',u,v)
            compare(traces,'gram',tag,u@u.T,v@v.T)
        small=subset(tr,32)
        left=ad.cpu_score(a,small)
        with mode():right=ad.score(b.net,small)
        compare(traces,'evaluation',label+'/nll',left[:,::2],right[:,::2])
        compare(traces,'inputs',label+'/acc',left[:,1::2],right[:,1::2])
def throughput(tr,device,wait):
    """Short train-only timing blocks. No optimization decisions are made from measured quality."""
    from contextlib import nullcontext
    use_gpu=device.type=='cuda'
    rows=read(BASE/'local_audit/cpu_first_steps.json')
    small=subset(tr,64)
    items=[]
    with ad.math_only() if use_gpu else nullcontext():
        update=ad.update if use_gpu else ad.cpu_update
        score=ad.score if use_gpu else ad.cpu_score
        for fam in ('uniform','residual','marginal','effects'):
            net,p,opt=ad.plans(tr,rows[fam],device)
            _,s=update(net,opt,tr,p,0,ct.P.GRID[0]*ct.UNIT)
            items.append((net,p,opt,int(s[0])))
        with torch.inference_mode():score(net,subset(tr,8))
        ad.sync(device)
        wait()
        t0=perf_counter()
        tokens=bill=steps=0
        for net,p,opt,prior in items:
            for _ in range(12):
                _,s=update(net,opt,tr,p,prior,ct.P.GRID[0]*ct.UNIT-prior)
                prior+=int(s[0]);bill+=int(s[0]);tokens+=int(s[2]);steps+=1
        ad.sync(device)
        t1=perf_counter()
        for _ in range(3):score(net,small)
        ad.sync(device)
        t2=perf_counter()
    return dict(begin=t0,end=t2,steps=steps,train_seconds=t1-t0,eval_seconds=t2-t1,tokens=tokens,
                main_units=bill/ct.UNIT,steps_sec=steps/(t1-t0),tokens_sec=tokens/(t1-t0),
                units_sec=bill/ct.UNIT/(t1-t0),stories_sec=3*small.N/(t2-t1),
                peak_allocated_MiB=torch.cuda.max_memory_allocated(device)/2**20 if use_gpu else None,
                peak_reserved_MiB=torch.cuda.max_memory_reserved(device)/2**20 if use_gpu else None)
