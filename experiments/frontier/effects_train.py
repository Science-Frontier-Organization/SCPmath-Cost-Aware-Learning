"""Additional 512 study. All original optimization, scoring and timing functions stay locked."""
from utils import ROOT,hash_of,read_json,table
from effects_policy import OUT,P,ARMS,Plan,config,UNIT,SEQ
import causal_train as ct
from causal_train import Segments,COUNT,model,torch,serialize,overview,criterion
import numpy as np
import time,traceback,argparse

class Correction:
    # Correct the estimated total coefficient of a predictable vector control variate.
    def __init__(self,net,plan):
        self.opt=ct.optimizer(net,plan.lr)
        self.param_groups=self.opt.param_groups
        self.plan=plan
        self.w=list(net.parameters())
        self.zero_grad=self.opt.zero_grad
    def step(self):
        start=time.perf_counter()
        a=self.plan.correction
        if a:
            torch._foreach_add_([p.grad for p in self.w],[self.opt.state[p]['exp_avg'] for p in self.w],alpha=a)
        self.plan.adjust_sec=time.perf_counter()-start
        self.opt.step()

def run(stage,tr,d,masks,name,cell,seed,grid):
    p=OUT/stage/f'{name}-{cell:02d}-{seed}.npz'
    if p.exists():return
    _,net=model.models()
    assert sum(w.numel() for w in net.parameters())==COUNT
    tick=time.perf_counter()
    plan=Plan(tr,name,cell,seed)
    opt=Correction(net,plan)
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
            plan.hist.append((plan.mass0,plan.correction,plan.adjust_sec))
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
    for v in (log,marks,plan.hist,np.concatenate(episodes)):
        if not np.isfinite(v).all():raise ValueError((name,cell,seed))
    serialize(p,marks=np.array(marks),updates=np.array(log),scores=np.array(evals),
            episodes=np.concatenate(episodes),history=np.array(plan.hist),
            hist_cols=['total_weight','exp_avg_multiplier','correction_sec'],
            settings=np.array([stage,name,str(cell),str(seed),*map(str,config(name,cell))]),
            mark_cols=ct.MARK,step_cols=ct.STEP,episode_cols=ct.EP)
    print(stage,name,cell,seed,plan.steps,plan.used,round(bill/UNIT,4),round(elapsed,3),round(crit,6),flush=True)

def jobs(stage):
    rng=np.random.default_rng(3011472)
    if stage=='tune':
        triples=[(f,c,s) for s in P.SEED_DEV for c in range(P.CELLS) for f in ARMS]
    else:
        lock=read_json(OUT/'locked.json')
        seeds=P.SEED_TEST if stage=='confirm' else P.SEED_TIME
        triples=[(f,c,s) for s in seeds for f,c in lock['choices'].items()]
    if stage=='time':
        original=ct.jobs('time')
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
    # Gradient, optimizer first moment, and all chosen segments are checked on actual updates.
    for f in ARMS:
        _,net=model.models()
        plan=Plan(tr,f,30,2309)
        opt=Correction(net,plan)
        w=opt.w
        before=[torch.zeros_like(p) for p in w]
        paid=0
        for j in range(4):
            info,stat=ct.update(net,opt,tr,plan,paid,1024*UNIT-paid)
            paid+=int(stat[0])
            after=[opt.opt.state[p]['exp_avg'] for p in w]
            ce=0.
            for i,L,a in zip(info[0],info[3],info[7]):
                ce+=tr.valid[i]@a
            assert abs(ce-plan.mass0)<1.e-12
            for p,x,y in zip(w,before,after):
                assert torch.max(abs(x*.9+p.grad*.1-y))<1.e-6
            before=[p.clone() for p in after]

def main():
    a=argparse.ArgumentParser()
    a.add_argument('stage',choices=['smoke','tune','confirm','time'])
    a.add_argument('--shard',nargs=2,type=int,default=[0,1])
    args=a.parse_args()
    stage=args.stage
    if stage!='smoke':
        from effects_audit import protocol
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
        # Warm up exactly the original arms too. Interleave the two new runs in each seed.
        for f in ('uniform','joint'):
            _,net=model.models()
            opt=ct.optimizer(net,.001)
            pl=P.Plan(tr,f,2,1777)
            ct.update(net,opt,tr,pl,0,256*UNIT)
    if stage=='smoke':
        todo=[(f,c,2308) for f in ARMS for c in (0,47)]
        grid=(64,192)
    else:
        todo=jobs(stage)
        grid=tuple(x for x in P.GRID if stage!='tune' or x<=P.MAIN)
    i,n=args.shard
    for f,c,s in todo[i::n]:
        try:
            if f in ARMS:run(stage,tr,d,masks,f,c,s,grid)
            else:
                assert stage=='time'
                ct.run(stage,tr,d,masks,f,c,s,grid)
        except Exception:
            with (OUT/stage/f'failed-{f}-{c:02d}-{s}.txt').open('a') as err:traceback.print_exc(file=err)
            raise
if __name__=='__main__':main()
