"""Additional 512 study. All original optimization, scoring and timing functions stay locked."""
from utils import ROOT,hash_of,read_json,table
import effects_train as previous
from marginal_policy import OUT,P,ARMS,Plan,config,UNIT,SEQ
import causal_train as ct
from causal_train import Segments,COUNT,model,torch,serialize,overview,criterion
import numpy as np
import time,traceback,argparse

def run(stage,tr,d,masks,name,cell,seed,grid):
    p=OUT/stage/f'{name}-{cell:02d}-{seed}.npz'
    if p.exists():return
    _,net=model.models()
    assert sum(w.numel() for w in net.parameters())==COUNT
    tick=time.perf_counter()
    plan=Plan(tr,name,cell,seed)
    opt=ct.optimizer(net,plan.lr)
    init=time.perf_counter()-tick
    elapsed=init
    proc=0.
    bill=0
    log=[];marks=[];episodes=[];evals=[]
    for cap in grid:
        while cap*UNIT-bill>=plan.maxcost:
            t0=time.process_time()
            info,step=ct.update(net,opt,tr,plan,bill,cap*UNIT-bill)
            proc+=time.process_time()-t0
            bill+=int(step[0])
            elapsed+=step[8]
            log.append([cap,bill,plan.used,*step,elapsed])
            
            episodes.append(np.column_stack(info))
        assert 0<=cap*UNIT-bill<plan.maxcost
        if stage=='tune' and cap!=P.MAIN:continue
        if d is None:
            ev=crit=0.
            val=np.zeros(5)
        else:
            t0=time.perf_counter()
            raw=ct.score(net,d)
            ev=time.perf_counter()-t0
            val=overview(raw,*masks)
            crit=criterion(val)
            evals.append(raw)
        marks.append([cap,bill,plan.used,plan.steps,bill*1.e-9,elapsed,proc,init,ev,crit,*val])
    for v in (log,marks,np.concatenate(episodes)):
        if not np.isfinite(v).all():raise ValueError((name,cell,seed))
    serialize(p,marks=np.array(marks),updates=np.array(log),scores=np.array(evals),
            episodes=np.concatenate(episodes),history=np.empty(0),
            settings=np.array([stage,name,str(cell),str(seed),*map(str,config(name,cell))]),
            mark_cols=ct.MARK,step_cols=ct.STEP,episode_cols=ct.EP)
    print(stage,name,cell,seed,plan.steps,plan.used,round(bill/UNIT,4),round(elapsed,3),round(crit,6),flush=True)

def jobs(stage):
    rng=np.random.default_rng(5509178)
    if stage=='tune':
        triples=[(f,c,s) for s in P.SEED_DEV for c in range(P.CELLS) for f in ARMS]
    else:
        lock=read_json(OUT/'locked.json')
        seeds=P.SEED_TEST if stage=='confirm' else P.SEED_TIME
        triples=[(f,c,s) for s in seeds for f,c in lock['choices'].items()]
    if stage=='time':
        original=previous.jobs('time')
        result=[]
        for s in seeds:
            old=[v for v in original if v[2]==s]
            for idx in rng.permutation(len(ARMS)):
                old.insert(int(rng.integers(len(old)+1)),(ARMS[idx],lock['choices'][ARMS[idx]],s))
            result+=old
        assert [v for v in result if v[0] not in ARMS]==original
        return result
    return [triples[j] for j in rng.permutation(len(triples))]
def warm(tr):
    for f in ARMS:
        _,net=model.models()
        plan=Plan(tr,f,30,2309)
        opt=ct.optimizer(net,plan.lr)
        info,_=ct.update(net,opt,tr,plan,0,1024*UNIT)
        assert abs((info[-1]*tr.valid[info[0]]).sum()-1)<1.e-10
def main():
    a=argparse.ArgumentParser()
    a.add_argument('stage',choices=['smoke','tune','confirm','time'])
    a.add_argument('--shard',nargs=2,type=int,default=[0,1])
    args=a.parse_args()
    stage=args.stage
    if stage!='smoke':
        from marginal_audit import protocol
        protocol()
    (OUT/stage).mkdir(exist_ok=True,parents=True)
    if stage in ('confirm','time'):
        assert (SEQ/'locked.json').is_file() and (OUT/'locked.json').is_file()
    tr=Segments('train').attach()
    if stage in ('confirm','tune'):
        d=Segments('pilot2' if stage=='tune' else 'test2').attach()
        assert (SEQ/f'initial_{d.name}.npy').is_file()
        masks=ct.setup(d)
    else:d=masks=None
    warm(tr)
    if stage=='time':
        assert args.shard==[0,1]
        (SEQ/stage).mkdir(exist_ok=True,parents=True)
        (previous.OUT/stage).mkdir(exist_ok=True,parents=True)
        previous.warm(tr)
        # Warm up exactly the original arms too. Interleave the two new runs in each seed.
        for f in ('uniform','joint'):
            _,net=model.models()
            opt=ct.optimizer(net,.001)
            pl=P.Plan(tr,f,2,1777)
            ct.update(net,opt,tr,pl,0,256*UNIT)
    if stage=='smoke':
        todo=[(f,c,3323) for f in ARMS for c in (0,47)]
        grid=(64,192)
    else:
        todo=jobs(stage)
        grid=tuple(x for x in P.GRID if stage!='tune' or x<=P.MAIN)
    i,n=args.shard
    for f,c,s in todo[i::n]:
        try:
            if f in ARMS:run(stage,tr,d,masks,f,c,s,grid)
            elif f in previous.ARMS:
                assert stage=='time'
                previous.run(stage,tr,d,masks,f,c,s,grid)
            else:
                assert stage=='time'
                ct.run(stage,tr,d,masks,f,c,s,grid)
        except Exception:
            with (OUT/stage/f'failed-{f}-{c:02d}-{s}.txt').open('a') as err:traceback.print_exc(file=err)
            raise
if __name__=='__main__':main()
