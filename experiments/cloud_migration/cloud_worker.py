"""Single worker in an explicitly authorized cloud run. Only the driver issues leases."""
import argparse,contextlib,os,runpy,sys,traceback,time,importlib
from pathlib import Path
from common import (BASE,read,safe,atomic,append,stamp,checked_run,set_env,require,now,verify_versions,
    project_path,project_lockcheck,digest,manifest,check_one)
from pipeline import BATCH,PHASES,TIMED,ACCEL,SEALED
from benchmark_gpu import validate_gate
from verify import locked,sealed_sequence

def boundary(run):
    if (run/'STOP').exists():raise SystemExit(75)
def receipt(run,row):
    return safe(run/'fits',row['path']+'.json')
def validate_receipt(run,row):
    r=read(receipt(run,row))
    require(r['job']==row and r['parity']==digest(run/'parity.json'),'job or parity mismatch')
    check_one(safe(run/'workspace/frontier',row['path']),[r['bytes'],r['sha256']])
    return r
def preserve_part(run,p):
    if p.exists():
        require(p.is_file() and not p.is_symlink(),'expected regular partial file')
        saved=run/'quarantine'/stamp()/p.relative_to(run/'workspace')
        saved.parent.mkdir(parents=True,exist_ok=True)
        p.rename(saved)
def validate_npz(row,path,tr,d,masks):
    import numpy as np
    import causal_audit as a,effects_audit as b,marginal_audit as c
    unit={'causal':a,'effects':b,'marginal':c}[row['kind']]
    with np.load(path,allow_pickle=False) as z:
        unit.validate(z,tr,row['stage'],row['family'],row['cell'],row['seed'],(d,*masks),True)
        m=z['marks'];s=z['updates']
        return dict(steps=len(s),segments=int(m[-1,2]),paid=int(m[-1,1]),train_s=float(m[-1,5]),
            evaluation_s=float(m[:,8].sum()),positions=int(s[:,5].sum()),marks=len(m))
def batch(run,identity,phase,rank,device):
    import cuda_adapter as ad
    ct=ad.ct
    root=run/'workspace'
    stage=PHASES[phase][1]
    jobs=(read(BASE/'pending_tasks.json')['tune_jobs'] if stage=='tune' else sealed_sequence(root))
    count=identity['slots']*identity['devices']
    require(len(jobs)==(1045 if stage=='tune' else 408),'frozen work count changed')
    original=manifest()
    mine=[]
    for row in jobs[rank::count]:
        require('frontier/'+row['path'] not in original,'overlap with immutable input')
        if receipt(run,row).exists():validate_receipt(run,row)
        else:mine.append(row)
    if not mine:return
    boundary(run)
    tr=ct.Segments('train').attach()
    d=ct.Segments('pilot2' if stage=='tune' else 'test2').attach()
    require((ct.SEQ/f'initial_{d.name}.npy').is_file(),'required initial masks absent')
    masks=ct.setup(d)
    grid=tuple(x for x in ct.P.GRID if stage!='tune' or x<=ct.P.MAIN)
    modules=ad.install(device) if device is not None else ad.MODULE
    for row in mine:
        boundary(run)
        path=safe(root/'frontier',row['path'])
        path.parent.mkdir(parents=True,exist_ok=True)
        mod=modules[row['kind']]
        f,c,s=row['family'],row['cell'],row['seed']
        parent=ct.SEQ if mod==ct else mod.OUT
        require(path==parent/stage/f'{f}-{c:02d}-{s}.npz','job path mismatch')
        require(not receipt(run,row).exists(),'duplicate lease')
        preserve_part(run,path.with_suffix('.part'))
        adopted=path.exists()
        start=time.monotonic()
        append(run/'events'/f'{phase}-{rank}.jsonl',dict(event='adopt' if adopted else 'begin',job=row['id'],utc=now()))
        if not adopted:
            mod.run(stage,tr,d,masks,f,c,s,grid)
        # A complete file left by a stopped worker is audited, never blindly retrained.
        summary=validate_npz(row,path,tr,d,masks)
        atomic(receipt(run,row),dict(job=row,rank=rank,backend=identity['backend'],
               device=str(device or 'cpu'),parity=digest(run/'parity.json'),utc=now(),
               bytes=path.stat().st_size,sha256=digest(path),stats=summary,recovered=adopted,
               worker_seconds=time.monotonic()-start))
        append(run/'events'/f'{phase}-{rank}.jsonl',dict(event='verified',job=row['id'],utc=now()))
def before_each(run,mod,name):
    # The timer lives inside the preserved function. No changes to draws, order or billing.
    origin=getattr(mod,name)
    def guarded(*a,**kw):
        boundary(run)
        return origin(*a,**kw)
    setattr(mod,name,guarded)
def serial(run,phase,device):
    root=run/'workspace'
    name,*args=PHASES[phase]
    sys.argv=[str(root/'frontier'/(name+'.py')),*args]
    if phase in SEALED:
        locked(root,phase!='testinit')
    boundary(run)
    if phase.startswith(('select_','audit_tune_')):
        from audit_rates import install as rates
        rates(root,run/'events'/'historical_libm.jsonl')
        mod=importlib.import_module(name)
        if name=='select_causal':mod.main()
        elif args==['select']:mod.select()
        elif name=='causal_audit':mod.main('tune')
        else:mod.audit('tune')
        return
    if phase=='cal_holdout':
        if device is not None:
            import cuda_adapter as ad
            cal,_=ad.bridge(device)
        else:import cal_forward as cal
        cal.scan('test2')
        return
    if phase=='scatter':
        if device is not None:
            import cuda_adapter as ad
            _,mod=ad.bridge(device)
        else:import quota_collect as mod
        before_each(run,mod,'collect')
        mod.main()
        return
    if phase in TIMED:
        mod=importlib.import_module(name)
        if phase=='time64':
            before_each(run,mod,'execute');mod.main()
        elif phase=='time512':
            for u in (mod,mod.previous,mod.ct):before_each(run,u,'run')
            mod.main()
        elif phase=='timecal':
            before_each(run,mod,'run');mod.execute(False)
        else:
            before_each(run,mod,'execute')
            mod.DEST.mkdir(parents=True,exist_ok=True)
            getattr(mod,args[0])()
        return
    # Keep original CLI, imports and path-dependent hash checks exactly as frozen.
    runpy.run_path(sys.argv[0],run_name='__main__')
def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('--tag',required=True)
    a.add_argument('--phase',choices=PHASES,required=True)
    a.add_argument('--rank',type=int,required=True)
    a.add_argument('--attempt',required=True)
    o=a.parse_args()
    set_env()
    run,identity=checked_run(o.tag)
    require(os.environ.get('CLOUD_DRIVER_LEASE')==o.attempt,'requires live driver')
    lease=read(run/'lease.json')
    require(lease==dict(attempt=o.attempt,phase=o.phase,driver=os.getppid()),'stale lease')
    need=identity['slots']*identity['devices'] if o.phase in BATCH else 1
    require(0<=o.rank<need,'invalid shard')
    root=run/'workspace'
    verify_versions(identity['backend'])
    validate_gate(run,identity,live=False)
    project_lockcheck(root)
    project_path(root)
    boundary(run)
    device=None
    with contextlib.ExitStack() as stack:
        if o.phase in ACCEL and identity['backend']=='cuda':
            import cuda_adapter as ad
            device=ad.configure(o.rank%identity['devices'])
            stack.enter_context(ad.math_only())
        if o.phase in BATCH:batch(run,identity,o.phase,o.rank,device)
        else:serial(run,o.phase,device)
    atomic(safe(run/'attempts',o.attempt+f'/{o.rank}.finished.json'),dict(utc=now(),rank=o.rank,phase=o.phase))
if __name__=='__main__':main()
