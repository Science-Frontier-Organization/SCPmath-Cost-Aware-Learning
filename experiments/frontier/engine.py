"""Single-thread CPU Transformer engine. New artifacts only. No network or external API."""
import sys, time, os, json, csv, hashlib, traceback, argparse
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
import policy as P
from corpus import ROOT,OUT,W,Stories,import_original

torch.set_num_threads(1)
torch.set_num_interop_threads(1)
model=import_original()
RUN=OUT/'lm'
FWD=3*(2*W*(64*192+3*64*172)+2*64*W*(W+1))+2*W*64*512
BLOCK_FLOPS=3*FWD
COUNT=169152
def tensors(d):
    d.x=torch.from_numpy(d.blocks[:,:-1].astype(np.int64))
    d.y=torch.from_numpy(d.blocks[:,1:].astype(np.int64))
    d.ok=torch.arange(W)[None,:]<torch.from_numpy(d.valid)[:,None]
    d.tail=d.ok & (torch.from_numpy(W*d.j)[:,None]+torch.arange(W)[None,:] >=
                     torch.from_numpy((2*d.lengths[d.owner])//3)[:,None])
    d.tail_counts=d.lengths-(2*d.lengths)//3
    d.y[~d.ok]=-100
    return d

@torch.inference_mode()
def score(net,d):
    """Per story: average NLL, average accuracy, NLL of final third, final-third accuracy."""
    rows=[]
    for i in range(0,len(d.x),40):
        sl=slice(i,i+40)
        out=net(d.x[sl])
        ce=F.cross_entropy(out.flatten(0,1),d.y[sl].reshape(-1),reduction='none').reshape(-1,W)
        hit=out.argmax(-1)==d.y[sl]
        rows.append(torch.stack([ce.sum(1),hit.sum(1),(ce*d.tail[sl]).sum(1),(hit&d.tail[sl]).sum(1)],1))
    vals=torch.cat(rows).numpy().astype(float)
    assert np.isfinite(vals).all()
    a=np.add.reduceat(vals,d.starts,axis=0)
    return (a/np.stack([d.lengths,d.lengths,d.tail_counts,d.tail_counts],1)).astype('f')

def overview(a,long,hard):
    return np.array([a[:,0].mean(), a[:,1].mean(),a[:,2].mean(),a[long,0].mean(),a[hard,0].mean()],float)
def criterion(v):
    # Monotone aggregator for tuning. All individual endpoints must still pass in the final test.
    return np.dot(v[[0,2,3,4]],[.40,.15,.15,.15])-.15*np.log(v[1])
def setup(net,d,force=False):
    path=RUN/f'initial_{d.name}.npy'
    if not path.exists():
        v=score(net,d)
        with path.open('xb') as f:np.save(f,v)
    init=np.load(path)
    threshold=np.quantile(np.load(RUN/'initial_dev.npy')[:,0],.75)
    long,hard=d.lengths>=512,init[:,0]>=threshold
    assert long.sum()>5 and hard.sum()>5
    return long,hard
def optimizer(net,lr):
    return torch.optim.AdamW(net.parameters(),lr=lr,betas=(.9,.99),weight_decay=.01,foreach=True)

def update(net,opt,train,planner,bill,remaining):
    ts=time.perf_counter()
    rows,weights,info=planner.sample(remaining)
    lr=P.rate(planner.lr,planner.schedule,bill)
    opt.param_groups[0]['lr']=lr
    ix=torch.from_numpy(rows)
    x=train.x[ix]
    y=train.y[ix]
    alpha=torch.tensor(weights,dtype=torch.float32)
    tplan=time.perf_counter()-ts
    opt.zero_grad(set_to_none=True)
    logits=net(x)
    lp=F.log_softmax(logits,dim=-1)
    loss=F.nll_loss(lp.flatten(0,1),y.reshape(-1),reduction='none').view(-1,W)
    obj=loss.sum(1)@alpha
    tproxy=0.
    if planner.adapt:
        st=time.perf_counter()
        with torch.no_grad():
            # Prefix proxy: gradient of a hypothetical additive logit offset, summed per block.
            offsets=lp.detach().exp()
            offsets.scatter_add_(2,y.clamp_min(0).unsqueeze(-1),-torch.ones_like(y,dtype=lp.dtype).unsqueeze(-1))
            offsets.masked_fill_((y<0).unsqueeze(-1),0.)
            planner.observe(offsets.sum(1).numpy(),info)
        tproxy=time.perf_counter()-st
    obj.backward()
    opt.step()
    ttot=time.perf_counter()-ts
    return rows,weights,info,float(obj.detach()),lr,tplan,tproxy,ttot

def warmup(training):
    for fam in ('full','resid'):
        _,net=model.models()
        opt=optimizer(net,.001)
        planner=P.Plan(training,fam,0,11)
        update(net,opt,training,planner,0,192)

def save_state(net,path):
    path.parent.mkdir(exist_ok=True,parents=True)
    with path.open('xb') as f:
        np.savez(f,**{k:v.detach().numpy() for k,v in net.state_dict().items()})
def load_state(net,path):
    with np.load(path) as f:
        net.load_state_dict({k:torch.tensor(f[k]) for k in f.files})
def serialize(file,**items):
    part=file.with_suffix('.part')
    file.parent.mkdir(exist_ok=True,parents=True)
    assert not file.exists() and not part.exists(),file
    with part.open('xb') as h:np.savez_compressed(h,**items)
    part.rename(file)

def execute(train,d,masks,fam,cell,seed,stage,grid=None,save=(),save_dir=None):
    file=RUN/stage/f'{fam}-{cell:02d}-{seed}.npz'
    if file.exists():
        return
    _,net=model.models()
    assert sum(p.numel() for p in net.parameters())==COUNT
    tick=time.perf_counter()
    planner=P.Plan(train,fam,cell,seed)
    opt=optimizer(net,planner.lr)
    init=time.perf_counter()-tick
    elapsed=init
    proc=0.
    bill=0
    updates,marks,evals,blocks,episodes=[],[],[],[],[]
    if grid is None:grid=P.MILESTONES
    for cap in grid:
        while cap-bill>=planner.maxcost:
            t0=time.process_time()
            rows,w,info,loss,lr,plan,proxy,dt=update(net,opt,train,planner,bill,cap-bill)
            proc+=time.process_time()-t0
            ix,k,cost,q,b,who,j,first=info
            elapsed+=dt
            bill+=len(rows)
            updates.append((cap,bill,planner.uses,len(rows),len(ix),loss,lr,plan,proxy,dt,elapsed))
            blocks.append(np.column_stack([rows,w]))
            episodes.append(np.column_stack([ix,k,cost,q,b]))
        if cap in save:
            save_state(net,(save_dir or RUN/'snapshots')/f'{fam}-{cell:02d}-{seed}-{cap}.npz')
        if stage=='tune' and cap not in P.DEV:continue
        if d is None:
            ev=0.
            val=np.zeros(5)
            crit=0.
        else:
            t0=time.perf_counter()
            raw=score(net,d)
            ev=time.perf_counter()-t0
            val=overview(raw,*masks)
            evals.append(raw)
            crit=criterion(val)
        marks.append([cap,bill,planner.uses,planner.steps,bill*BLOCK_FLOPS,elapsed,proc,init,ev,crit,*val])
    assert np.isfinite(updates).all() and np.isfinite(marks).all()
    assert bill<=grid[-1] and bill>grid[-1]-planner.maxcost
    serialize(file,marks=np.array(marks),updates=np.array(updates),scores=np.array(evals),
              blocks=np.concatenate(blocks),episodes=np.concatenate(episodes),history=np.array(planner.hist),
              settings=np.array([stage,fam,str(cell),str(seed),str(planner.choice),str(planner.lr),planner.schedule]),
              mark_cols=np.array('cap paid episodes updates flops train_sec process_sec setup_sec eval_sec tune_score ce acc tail_ce long_ce hard_ce'.split()),
              step_cols=np.array('cap paid episodes blocks draws objective lr plan_sec proxy_sec step_sec cumulative_sec'.split()))
    print(stage,fam,cell,seed,bill,planner.steps,round(elapsed,3),round(crit,5),flush=True)
    return file

def jobs(stage):
    if stage=='tune':
        todo=[(fam,cell,seed) for seed in P.TUNE_SEEDS for cell in range(18) for fam in P.FAMILIES]
    elif stage in ('confirm','time'):
        choices=json.loads((RUN/'locked.json').read_text(encoding='utf8'))['choices']
        seeds=P.CONFIRM_SEEDS if stage=='confirm' else range(1301,1305)
        todo=[(fam,choices[fam],i) for i in seeds for fam in P.FAMILIES]
    else:raise ValueError(stage)
    return [todo[i] for i in np.random.default_rng(863027).permutation(len(todo))]

def main():
    a=argparse.ArgumentParser()
    a.add_argument('stage',choices=['setup','smoke','tune','confirm','time','snap'])
    a.add_argument('--shard',nargs=2,type=int,default=[0,1])
    args=a.parse_args()
    stage=args.stage
    RUN.mkdir(exist_ok=True,parents=True)
    (RUN/stage).mkdir(exist_ok=True,parents=True)
    tr=tensors(Stories('train'))
    _,net=model.models()
    if stage=='setup':
        d=tensors(Stories('dev'))
        masks=setup(net,d)
        print('dev baseline',overview(np.load(RUN/'initial_dev.npy'),*masks))
        print('block FLOPs',BLOCK_FLOPS,'num Params',sum(p.numel() for p in net.parameters()))
        return
    if stage=='confirm' and not (RUN/'locked.json').exists():
        raise ValueError('Select hyperparameters from development records first.')
    if stage=='time':d,masks=None,None
    else:
        d=tensors(Stories('test' if stage=='confirm' else 'dev'))
        p=RUN/f'initial_{d.name}.npy'
        if not p.exists() and args.shard[1]>1: raise ValueError('Run initial score in serial first.')
        masks=setup(net,d)
    warmup(tr)
    if stage=='smoke':
        for fam in P.FAMILIES:
            execute(tr,d if fam=='full' else None,masks,fam,4,799,stage,grid=(512,1024))
    elif stage=='snap':
        execute(tr,d,masks,'full',4,800,stage,grid=(1024,2048,4096),save=(1024,2048,4096))
    else:
        i,n=args.shard
        for fam,cell,seed in jobs(stage)[i::n]:
            try:
                execute(tr,d,masks,fam,cell,seed,stage)
            except Exception:
                with (RUN/stage/f'failed-{fam}-{cell:02d}-{seed}.txt').open('a') as f:traceback.print_exc(file=f)
                raise
if __name__=='__main__':main()
