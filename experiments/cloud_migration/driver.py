"""Read-only plan by default. Work may only run on an authorized GCE guest after parity checks."""
from __future__ import annotations
import argparse,contextlib,os,signal,subprocess,sys,time,traceback,math,json
from pathlib import Path
from common import (BASE,read,require,checked_run,now,stamp,atomic,append,set_env,verify_versions,
                    clone,tagpath,digest,safe,check_map)
from pipeline import PHASES,BATCH,TIMED,ACCEL,steps,verify_pipeline
from benchmark_gpu import validate_gate
from ledger import marker,commit,recover,manifest_chain,finish,fileset
import hardware

def pause(run,reason):
    if not (run/'STOP').exists():atomic(run/'STOP',{'requested':now(),'reason':reason})
    print('DRAINING:',reason,flush=True)
def exclusive(run):
    import fcntl
    f=(run/'driver.lock').open('a')
    try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:raise RuntimeError('another driver or surviving worker holds the lease')
    return f
def bind_formal_tag(run):
    # Probe tags may differ. Only one may claim this fixed formal workload in a release.
    binding=run.parent/'formal-assignment.json'
    data=dict(tag=run.name,plan=digest(BASE/'pending_tasks.json'))
    if not binding.exists():
        try:atomic(binding,data)
        except FileExistsError:pass
    require(read(binding)==data,'a different tag already owns the formal workload. Resume that tag.')
class Meter:
    """An advisory budget for driver-active seconds, not an invoice or hard cloud spend cap."""
    def __init__(self,run,opts):
        self.run=run
        self.rate=opts.usd_hour
        self.cap=opts.max_usd
        self.prev=0.
        self.start=time.monotonic()
        self.last=-120.
        self.path=run/'meter.json'
        if self.path.exists():
            old=read(self.path)
            require(old['usd_hour']==self.rate,'keep the per-hour quote unchanged when resuming')
            self.prev=old['active_seconds']
    def tick(self,phase,force=False):
        span=time.monotonic()-self.start
        if not force and span-self.last<60:return
        self.last=span
        seconds=self.prev+span
        spend=seconds*self.rate/3600
        record=dict(utc=now(),active_seconds=seconds,usd_hour=self.rate,estimate_usd=spend,
                    soft_limit_usd=self.cap,phase=phase)
        if phase not in TIMED:append(self.run/'resources.jsonl',dict(**hardware.status(),**{'budget':record}))
        atomic(self.path,record,replace=True)
        if spend>=self.cap and not (self.run/'STOP').exists():pause(self.run,'advisory driver budget reached')
def success(run,attempt,n):
    return all((run/'attempts'/attempt/f'{i}.finished.json').is_file() for i in range(n))
def launch(run,ident,phase,attempt,n,meter,fd):
    folder=run/'attempts'/attempt
    folder.mkdir(parents=True,exist_ok=False)
    atomic(run/'lease.json',dict(attempt=attempt,phase=phase,driver=os.getpid()),replace=True)
    children=[]
    env=os.environ.copy()
    env['CLOUD_DRIVER_LEASE']=attempt
    try:
        for rank in range(n):
            if (run/'STOP').exists():break
            with (folder/f'{rank}.log').open('xb') as log:
                p=subprocess.Popen([sys.executable,'-B','-u',str(BASE/'cloud_worker.py'),'--tag',run.name,
                    '--phase',phase,'--rank',str(rank),'--attempt',attempt],
                    env=env,cwd=BASE,stdout=log,stderr=subprocess.STDOUT,pass_fds=(fd,),
                    start_new_session=True)
            children.append(p)
        while any(p.poll() is None for p in children):
            meter.tick(phase)
            time.sleep(1)
    finally:
        for p in children:p.wait()
    status=[p.returncode for p in children]
    append(run/'events'/'driver.jsonl',dict(utc=now(),phase=phase,attempt=attempt,codes=status))
    return len(status)==n and not any(status) and success(run,attempt,n)
def run_plan(o):
    run,ident=checked_run(o.tag)
    with exclusive(run) as lease:
        if (run/'STOP').exists():
            require(o.resume_stopped,'STOP is present. Inspect it before using --resume-stopped.')
            saved=run/'events'/('stopped-'+stamp()+'.json')
            saved.parent.mkdir(parents=True,exist_ok=True)
            (run/'STOP').rename(saved)
        verify_versions(ident['backend'])
        validate_gate(run,ident)
        meter=Meter(run,o)
        if not (run/'complete.json').exists():
            hardware.check_capacity(hardware.inventory(),ident['backend'],ident['slots'])
        bind_formal_tag(run)
        for s in (signal.SIGINT,signal.SIGTERM):
            signal.signal(s,lambda signum,frame:pause(run,f'received {signum}'))
        work=run/'workspace'
        if not (run/'cloned.json').exists():
            meter.tick('clone',True)
            from cloud_worker import preserve_part
            for p in work.rglob('.partial-*'):
                preserve_part(run,p)
            clone(work)
            atomic(run/'cloned.json',dict(utc=now(),manifest=digest(BASE/'project_manifest.json')))
        prior,missing=manifest_chain(run,True)
        if (run/'active.json').exists():
            old=read(run/'active.json')
            require(old['phase'] in PHASES,'unexpected active stage')
            if marker(run,old['phase']).exists():
                require(read(marker(run,old['phase']))['attempt']==old['attempt'],'active attempt changed')
                (run/'active.json').unlink()
        for phase in steps(o.until):
            if phase not in missing:continue
            require(phase==missing[0],'dependency missing')
            meter.tick(phase,True)
            if (run/'STOP').exists():break
            if phase=='testinit' and not o.allow_holdout:
                print('Selections sealed. test2 requires --allow-holdout.')
                break
            n=ident['slots']*ident['devices'] if phase in BATCH else 1
            active=run/'active.json'
            for trial in range(o.retries+1):
                if (run/'STOP').exists():break
                if active.exists():
                    last=read(active)
                    if marker(run,last['phase']).exists():
                        # A previous receipt was committed just before parent shutdown.
                        active.unlink()
                    else:
                        require(last['phase']==phase,'unexpected unfinished stage')
                        if success(run,last['attempt'],n):
                            changes=commit(run,phase,prior,last['attempt'])
                            active.unlink()
                            break
                        recover(run,phase,prior)
                else:require(not fileset(work,prior),'unclaimed files exist in the work tree')
                attempt=stamp()+'-'+phase
                atomic(active,dict(attempt=attempt,phase=phase),replace=True)
                print(now(),phase,'attempt',trial+1,'workers',n,flush=True)
                ok=launch(run,ident,phase,attempt,n,meter,lease.fileno())
                if ok:
                    changes=commit(run,phase,prior,attempt)
                    active.unlink()
                    break
                if (run/'STOP').exists():break
                if trial==o.retries:
                    raise RuntimeError(f'{phase} failed. Inspect attempts/{attempt}/. Verified jobs remain intact.')
                print('Retrying unfinished work only',phase,flush=True)
            if not marker(run,phase).exists():break
            prior.update(changes)
            missing.pop(0)
            meter.tick(phase,True)
            print(now(),phase,'committed',len(changes),'files',flush=True)
        if missing:
            print('PAUSED. Next uncommitted stage:',missing[0])
            if (run/'STOP').exists():return 75
            return 0
        if not (run/'complete.json').exists():
            meter.tick('final-check',True)
            finish(run)
        from archive import archive
        archive(run)
        print('COMPLETE & ARCHIVED. No automatic network activity unless separately authorized.')
        return 0
def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('--execute',action='store_true')
    a.add_argument('--tag')
    a.add_argument('--until',choices=PHASES,default=next(reversed(PHASES)))
    a.add_argument('--allow-holdout',action='store_true')
    a.add_argument('--retries',type=int,default=1)
    a.add_argument('--usd-hour',type=float)
    a.add_argument('--max-usd',type=float)
    a.add_argument('--resume-stopped',action='store_true')
    o=a.parse_args()
    verify_pipeline()
    if not o.execute:
        from verify import inventory
        print(json.dumps(inventory(full=False),ensure_ascii=False))
        pending=read(BASE/'pending_tasks.json')
        print('No new execution. Existing pre-migration ledger:',pending['units_min_max'],'work units')
        for i,phase in enumerate(steps(o.until),1):
            mode='GPU eligible' if phase in ACCEL else 'serial CPU timing' if phase in TIMED else 'CPU'
            print(f'{i:02d} {phase:24s} {mode:18s}',*PHASES[phase])
        if o.tag:
            p=tagpath(o.tag)
            if p.is_dir():
                known,missing=manifest_chain(p)
                print('First unfinished:',missing[0] if missing else 'none')
        print('DRY PLAN ONLY. No credentials, network, model computation, sync or stop.')
        return 0
    require(o.tag and 0<=o.retries<=3 and all(v and math.isfinite(v) and v>0 for v in (o.usd_hour,o.max_usd)),
            'execution needs --tag, --usd-hour and --max-usd. Retries must be 0..3')
    set_env()
    code=run_plan(o)
    run=tagpath(o.tag)
    if code==0 and (run/'complete.json').is_file() and os.environ.get('AUTO_SYNC_RESULTS')=='YES':
        subprocess.run(['bash',str(BASE/'sync.sh'),'push-results','--tag',o.tag,'--execute'],check=True)
        if os.environ.get('STOP_ON_SUCCESS')=='YES':
            subprocess.run(['bash',str(BASE/'stop_instance.sh'),'--tag',o.tag,'--execute'],check=True)
    return code
if __name__=='__main__':sys.exit(main())
