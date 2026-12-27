"""Continuation after every independent training result passes. Serial CPU timing stays isolated."""
import importlib,runpy,platform,os,sys,fcntl,time,subprocess,contextlib
from pathlib import Path
from frun import R,SCR,W,STORE,D,env,checked,proof,STOP,lease
from fnext import F,STAGES,obtain,restore,prepare,store,enough
from common import BASE,read,require,digest,atomic,check_one,project_path,project_lockcheck,manifest,append,stamp,now,safe
from verify import inventory,locked,sealed_sequence
from pipeline import PHASES,SEALED,TIMED,ACCEL,verify_pipeline
ORDER=list(PHASES)[list(PHASES).index('cal_holdout'):]
KNOWN=manifest()
def guard(sec):
    if not enough(sec):raise SystemExit(75)
def file_list():
    for parent in ['results','audit','docs']:
        for p in (F/parent).rglob('*'):
            if not p.is_file() or p.suffix in ('.part','.tmp','.pyc'):continue
            k=p.relative_to(F).as_posix()
            if 'frontier/'+k not in KNOWN:yield k
def environment():
    import torch,numpy
    return dict(host=platform.node(),platform=platform.platform(),cpu=next(x.split(':',1)[-1].strip()
       for x in Path('/proc/cpuinfo').read_text().splitlines() if x.startswith('model name')),
       python=sys.version,numpy=numpy.__version__,torch=str(torch.__version__),
       threads=torch.get_num_threads(),affinity=sorted(os.sched_getaffinity(0)))
def restore_stage(ph):
    p=R/'phases'/(ph+'.json')
    if not p.exists():return False
    x=read(p)
    require(x['phase']==ph and x['gate']==digest(D/'parity.json'),ph)
    for k,v in x['files'].items():restore(k,v)
    return True
def receipts():
    prepare()
    for ph in STAGES:require(obtain(ph),ph)
    rows=sealed_sequence(W)
    require(read(R/'confirm_jobs.json')==rows and read(R/'confirm.done')['count']==408,'confirm not complete')
    for row in rows:
        require(checked(row),row['id'])
        r=read(proof(row))
        restore(row['path'],[r['size'],r['sha']])
    locked(W,True)
    for log in (R/'units').glob('*.jsonl'):
        for s in log.read_text().splitlines():
            import json
            q=json.loads(s);restore(q['key'],q['value'])
def before(mod,name,seconds):
    old=getattr(mod,name)
    def wrapped(*args,**kwargs):
        guard(seconds)
        return old(*args,**kwargs)
    setattr(mod,name,wrapped)
def stage(ph):
    require(ph in ORDER and (R/'confirm.done').is_file(),'not ready')
    project_lockcheck(W)
    project_path(W)
    if restore_stage(ph):return
    if ph in SEALED:locked(W,True)
    t=time.monotonic()
    identity=environment()
    require(identity['threads']==1,'thread cap')
    if ph in TIMED:
        doc=R/'cpu_time_platform.json'
        if not doc.exists():atomic(doc,identity)
        require(read(doc)==identity,'CPU timer platform changed, cannot pool')
    if ph in ACCEL:require(env()==read(D/'parity.json')['env'],'GPU not validated')
    guard(150)
    module,*args=PHASES[ph]
    sys.argv=[str(F/(module+'.py')),*args]
    import utils,engine,cal_common
    previous=set(file_list())
    ledger=R/'units'/(ph+'.jsonl')
    published={}
    if ledger.is_file():
        import json
        for s in ledger.read_text().splitlines():
            q=json.loads(s);published[q['key']]=q['value']
    def publish(path):
        p=Path(path) if not isinstance(path,str) else utils.OUT/path
        k=p.resolve().relative_to(F).as_posix()
        v=store(k)
        if k in published:require(published[k]==v,'overwritten '+k)
        else:
            append(ledger,dict(key=k,value=v,utc=now(),phase=ph))
            published[k]=v
    def watch(mod,name):
        origin=getattr(mod,name)
        def on_close(p,*args,**kwargs):
            out=origin(p,*args,**kwargs)
            publish(p)
            return out
        setattr(mod,name,on_close)
    # Observe completed writes only. Timer start/end remain inside the original functions.
    for unit,name in [(engine,'serialize'),(cal_common,'save'),(utils,'write_json'),(utils,'write_table')]:watch(unit,name)
    cal_common.write_json=utils.write_json
    cal_common.write_table=utils.write_table
    print(now(),ph,identity,flush=True)
    if ph in ACCEL:
        import fdevice as ad
        dev=ad.configure(0)
        with ad.math_only():
            cal,quota=ad.bridge(dev)
            if ph=='cal_holdout':cal.scan('test2')
            elif ph=='scatter':
                before(quota,'collect',270)
                quota.main()
            else:raise ValueError(ph)
    elif ph in TIMED:
        u=importlib.import_module(module)
        if ph=='time64':
            before(u,'execute',230);u.main()
        elif ph=='time512':
            for link in (u,u.previous,u.ct):before(link,'run',270)
            u.main()
        elif ph=='timecal':
            before(u,'run',240);u.execute(False)
        else:
            before(u,'execute',270)
            u.DEST.mkdir(parents=True,exist_ok=True)
            getattr(u,args[0])()
    else:
        runpy.run_path(sys.argv[0],run_name='__main__')
    for k in sorted(set(file_list())-previous-set(published)):publish(F/k)
    require(published,'no output for '+ph)
    for k,v in published.items():check_one(F/k,v)
    atomic(R/'phases'/(ph+'.json'),dict(phase=ph,utc=now(),files=published,gate=digest(D/'parity.json'),
          seconds=time.monotonic()-t,hardware=identity,device='gpu+cpu' if ph in ACCEL else 'cpu'))
    print(now(),ph,'complete',len(published),flush=True)
def main():
    require((R/'confirm.done').is_file(),'wait for verification of all 408')
    locks=[]
    for key in ('post','next','train','staging'):
        fp=(SCR/(key+'.lock')).open('a');fcntl.flock(fp,fcntl.LOCK_EX|fcntl.LOCK_NB);locks.append(fp)
    guard(180)
    verify_pipeline();inventory(W,full=True);receipts()
    for ph in ORDER:
        if restore_stage(ph):continue
        guard(300 if ph in TIMED or ph=='scatter' or ph.endswith('_report') else 155)
        print(now(),'start',ph,round(lease()),flush=True)
        with (R/(ph+'.log')).open('ab') as log:
            rc=subprocess.call([sys.executable,'-B','-u',str(BASE/'fpost.py'),ph],cwd=BASE,
                pass_fds=tuple(f.fileno() for f in locks),stdout=log,stderr=subprocess.STDOUT)
        if rc==75:return
        require(rc==0 and restore_stage(ph),'failed '+ph)
    if not (R/'post.done').exists():atomic(R/'post.done',dict(utc=now(),phases=ORDER))
if __name__=='__main__':
    if len(sys.argv)==2:stage(sys.argv[1])
    else:main()
