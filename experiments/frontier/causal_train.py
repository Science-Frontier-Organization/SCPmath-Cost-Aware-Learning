"""Exact-length causal training, CPU. Includes all proposals, calibration and training work.
Stages and filenames are write-once. Cross-check the raw choices with causal_audit.py.
"""
import numpy as np
from pathlib import Path
import argparse,time,traceback,json
from engine import torch,F,model,optimizer,serialize,overview,criterion,COUNT
from causal_data import SEQ,Segments,M,W
from chain import UNIT,flops
from utils import read_json
import causal_policy as P

@torch.inference_mode()
def score(net,d):
    # Pad only in evaluation. Mask entirely by length, never drop a partial or difficult story.
    out=np.zeros((d.N,4),float)
    for k in range(1,M+1):
        j=np.where(d.K==k)[0]
        t=k*W
        block=16 if k<=5 else 10
        for a in range(0,len(j),block):
            ix=j[a:a+block]
            y=d.y[ix,:t]
            v=net(d.x[ix,:t])
            loss=F.cross_entropy(v.flatten(0,1),y.reshape(-1),reduction='none').reshape(-1,t)
            hit=v.argmax(-1)==y
            end=d.tail[ix,:t]
            vals=torch.stack([loss.sum(1),hit.sum(1),(loss*end).sum(1),(hit&end).sum(1)],1)
            np.add.at(out,d.owner[ix],vals.numpy().astype(float))
    L=d.story_lengths
    tail=L-2*L//3
    out/=np.stack([L,L,tail,tail],1)
    assert np.isfinite(out).all()
    return out.astype('f')
def setup(d):
    path=SEQ/f'initial_{d.name}.npy'
    if not path.exists():
        init=score(model.models()[1],d)
        with path.open('xb') as f:np.save(f,init)
    inp=np.load(path)
    th=np.quantile(np.load(SEQ/'initial_pilot2.npy')[:,0],.75)
    return d.story_lengths>=512,inp[:,0]>=th

def update(net,opt,d,plan,bill,rest):
    start=time.perf_counter()
    info=plan.sample(rest)
    lr=P.rate(plan.lr,plan.schedule,bill/UNIT)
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
    # Coalesce equal lengths. Different lengths are always billed and computed exactly.
    batches=0
    for L in np.unique(t):
        st=time.perf_counter()
        select=np.where(t==L)[0]
        ids=torch.from_numpy(i[select])
        x=d.x[ids,:L]
        y=d.y[ids,:L]
        f=torch.from_numpy(coef[select].astype('f')).repeat_interleave(W,1)[:,:L]
        tplan+=time.perf_counter()-st
        batches+=1
        pred=net(x)
        lp=F.log_softmax(pred,dim=-1)
        loss=F.nll_loss(lp.flatten(0,1),y.reshape(-1),reduction='none').reshape(-1,L)
        objective=(loss*f).sum()
        if plan.adaptive:
            st=time.perf_counter()
            with torch.no_grad():
                mask=h[select]==k[select]
                if mask.any():
                    a=lp.detach()[mask].exp()
                    labels=y[mask]
                    a.scatter_add_(2,labels.unsqueeze(-1),-torch.ones_like(labels,dtype=a.dtype).unsqueeze(-1))
                    chunk=F.pad(a,(0,0,0,int(-L%W))).reshape(len(a),-1,W,512).sum(2)/int(L)
                    proxy[select[mask],:chunk.shape[1]]=chunk.numpy()
                    nproxy+=int(L*len(a))
            tproxy+=time.perf_counter()-st
        obj+=float(objective.detach())
        objective.backward()
    opt.step()
    if plan.adaptive:
        st=time.perf_counter()
        plan.observe(info,proxy)
        tproxy+=time.perf_counter()-st
    total=time.perf_counter()-start
    return info,(np.sum(c),len(i),np.sum(t),batches,lr,obj,tplan,tproxy,total,nproxy)
MARK='cap paid_flops segments steps main_GF train_sec process_sec setup_sec evaluation_sec criterion ce acc tail_ce long_ce hard_ce'.split()
STEP='cap paid_flops segments bill batch valid_positions groups lr loss plan_sec proxy_sec step_sec proxy_tokens cumulative_sec'.split()
EP='segment k retained_groups actual_tokens flops proposal_w prob_complete'.split()+[f'g{j+1}' for j in range(M)]
def run(stage,tr,d,masks,name,cell,seed,grid):
    p=SEQ/stage/f'{name}-{cell:02d}-{seed}.npz'
    if p.exists():return
    _,net=model.models()
    assert sum(w.numel() for w in net.parameters())==COUNT
    tick=time.perf_counter()
    plan=P.Plan(tr,name,cell,seed)
    opt=optimizer(net,plan.lr)
    init=time.perf_counter()-tick
    elapsed=init
    proc=0.
    bill=0
    log=[]
    marks=[]
    episodes=[]
    evals=[]
    for cap in grid:
        while cap*UNIT-bill>=plan.maxcost:
            t0=time.process_time()
            info,step=update(net,opt,tr,plan,bill,cap*UNIT-bill)
            proc+=time.process_time()-t0
            bill+=int(step[0])
            elapsed+=step[8]
            log.append([cap,bill,plan.used,*step,elapsed])
            episodes.append(np.column_stack(info))
        assert 0<=cap*UNIT-bill<plan.maxcost
        if stage=='tune' and cap!=P.MAIN:continue
        if d is None:
            ev=0.
            val=np.zeros(5)
            crit=0.
        else:
            t0=time.perf_counter()
            raw=score(net,d)
            ev=time.perf_counter()-t0
            val=overview(raw,*masks)
            crit=criterion(val)
            evals.append(raw)
        marks.append([cap,bill,plan.used,plan.steps,bill*1.e-9,elapsed,proc,init,ev,crit,*val])
    for v in (log,marks,plan.hist,np.concatenate(episodes)):
        if not np.isfinite(v).all():raise ValueError((name,cell,seed))
    serialize(p,marks=np.array(marks),updates=np.array(log),scores=np.array(evals),
            episodes=np.concatenate(episodes),history=np.array(plan.hist),settings=np.array(
            [stage,name,str(cell),str(seed),*map(str,P.config(name,cell))]),
            mark_cols=MARK,step_cols=STEP,episode_cols=EP)
    print(stage,name,cell,seed,plan.steps,plan.used,round(bill/UNIT,4),round(elapsed,3),round(crit,6),flush=True)
def jobs(stage):
    if stage=='tune':
        triples=[(f,c,s) for s in P.SEED_DEV for c in range(P.CELLS) for f in P.FAMILIES]
    else:
        lock=read_json(SEQ/'locked.json')
        seeds=P.SEED_TEST if stage=='confirm' else P.SEED_TIME
        triples=[(f,c,s) for s in seeds for f,c in lock['choices'].items()]
    rng=np.random.default_rng(588841)
    if stage=='time':
        # Interleave all methods within each seed to limit drift.
        return [u for s in seeds for u in sorted([j for j in triples if j[2]==s],key=lambda x:rng.random())]
    return [triples[j] for j in rng.permutation(len(triples))]
def main():
    a=argparse.ArgumentParser()
    a.add_argument('stage',choices=['setup','smoke','tune','testinit','confirm','time'])
    a.add_argument('--shard',nargs=2,type=int,default=[0,1])
    args=a.parse_args()
    stage=args.stage
    (SEQ/stage).mkdir(exist_ok=True,parents=True)
    if stage in ['testinit','confirm','time']:
        assert (SEQ/'locked.json').is_file()
    tr=Segments('train').attach()
    if stage in ('setup','testinit'):
        d=Segments('pilot2' if stage=='setup' else 'test2').attach()
        masks=setup(d)
        print(d.name,d.N,d.n,[m.sum() for m in masks])
        return
    if stage in ('confirm','tune'):
        d=Segments('pilot2' if stage=='tune' else 'test2').attach()
        assert (SEQ/f'initial_{d.name}.npy').is_file()
        masks=setup(d)
    else:d=masks=None
    for f in ('uniform','joint'):
        _,net=model.models()
        opt=optimizer(net,.001)
        plan=P.Plan(tr,f,2,1777)
        update(net,opt,tr,plan,0,256*UNIT)
    if stage=='smoke':
        todo=[(f,35,1779) for f in P.FAMILIES]
        grid=(512,1024)
    else:
        todo=jobs(stage)
        grid=tuple(x for x in P.GRID if stage!='tune' or x<=P.MAIN)
    i,n=args.shard
    for f,c,s in todo[i::n]:
        try:
            run(stage,tr,d,masks,f,c,s,grid)
        except Exception:
            with (SEQ/stage/f'failed-{f}-{c:02d}-{s}.txt').open('a') as err:traceback.print_exc(file=err)
            raise
if __name__=='__main__':main()
