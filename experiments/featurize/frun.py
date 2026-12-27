"""Short-lease Featurize runner. Consume only frozen incomplete jobs, atomic per-fit receipts."""
import os,sys,time,json,traceback,subprocess,datetime,zipfile,shutil,fcntl,contextlib,platform,signal
from pathlib import Path
from common import BASE,read,digest,require,manifest,atomic,check_one,now,stamp,append,project_path,set_env,PINS
set_env()
from fprobe import D,env
R=BASE/'record'
STORE=R/'new'
SCR=Path.home()/'mm26scratch'
W=SCR/'project'
SEQ='tune' if '--confirm' not in sys.argv else 'confirm'
STOP=R/'STOP'
def lease():
    return datetime.datetime.fromisoformat((BASE/'deadline').read_text().strip()).timestamp()-time.time()
def again():return not STOP.exists() and lease()>(150 if SEQ=='tune' else 240)
def plan():
    return read(BASE/'pending_tasks.json')['tune_jobs'] if SEQ=='tune' else read(R/'confirm_jobs.json')
def prep():
    require(sys.platform=='linux' and os.environ.get('ARCHIVAL_REMOTE_RUN')=='explicitly-authorised' and __debug__,'remote only')
    require(read(D/'parity.json')['passed'] and all(q['passed'] for q in read(D/'parity.json')['checks']),'parity')
    for k,h in (PINS|read(D/'parity.json')['sources']).items():require(digest(BASE/k)==h,'changed '+k)
    groups=['p00','p01'] if SEQ=='tune' else ['p00','p01','p02','p03','p04']
    while not all((BASE/'incoming'/(s+'.ok')).exists() for s in groups):
        if not again():sys.exit(75)
        time.sleep(2)
    SCR.mkdir(exist_ok=True)
    known=manifest()
    for k in groups:
        with zipfile.ZipFile(BASE/'incoming'/(k+'.zip')) as z:
            for m in z.namelist():
                if not m.startswith('project/'):continue
                expected=known[m[8:]]
                dst=SCR/m
                if not dst.is_file():
                    dst.parent.mkdir(exist_ok=True,parents=True)
                    atomic(dst,z.read(m))
                check_one(dst,expected)
    if SEQ=='tune':
        assert not (W/'frontier/results/causal/initial_test2.npy').exists()
    knownjobs=read(BASE/'completed_tasks.json')['tasks']
    for q in knownjobs:
        if q['kind'] in ('causal','effects','marginal'):check_one(W/'frontier'/q['path'],[q['bytes'],q['sha256']])
    tasks=plan()
    assert len(tasks)==len({q['path'] for q in tasks})==(1045 if SEQ=='tune' else 408)
    assert not {q['path'] for q in knownjobs}.intersection(q['path'] for q in tasks)
    return tasks
def dest(q):return STORE/'frontier'/q['path']
def proof(q):return R/'fits'/q['kind']/q['stage']/(Path(q['path']).stem+'.json')
def checked(q):
    p=proof(q)
    if not p.exists():return False
    r=read(p)
    require(r['row']==q and r['gate']==digest(D/'parity.json'),'receipt drift')
    check_one(dest(q),[r['size'],r['sha']])
    return True
def worker(rank,queue):
    path=project_path(W)
    import fdevice as ad,torch,numpy as np
    import causal_audit as ca,effects_audit as ea,marginal_audit as ma
    for mod in (ca,ea,ma):mod.protocol()
    assert env()==read(D/'parity.json')['env']
    ct=ad.ct
    device=ad.configure(0)
    mods=ad.install(device)
    tr=ct.Segments('train').attach()
    d=ct.Segments('pilot2' if SEQ=='tune' else 'test2').attach()
    require((ct.SEQ/f'initial_{d.name}.npy').is_file(),'mask missing')
    masks=ct.setup(d)
    grid=tuple(x for x in ct.P.GRID if SEQ!='tune' or x<=ct.P.MAIN)
    rows=plan()
    with ad.math_only():
        while again():
            with queue.open('r+') as f:
                fcntl.flock(f,fcntl.LOCK_EX)
                v=f.read().splitlines()
                if not v:return
                i=int(v[0]);f.seek(0);f.write('\n'.join(v[1:]));f.truncate();f.flush()
            q=rows[i]
            if checked(q):continue
            u=mods[q['kind']]
            fam,c,s=q['family'],q['cell'],q['seed']
            p=path/q['path'];p.parent.mkdir(exist_ok=True,parents=True)
            target=dest(q)
            assert (ct.SEQ if u==ct else u.OUT)/SEQ/f'{fam}-{c:02d}-{s}.npz'==p
            if SEQ=='tune':
                cfg=ct.P.config if u==ct else u.config
                assert list(cfg(fam,c))==q['config']
            t=time.monotonic()
            append(R/f'w{rank}.jsonl',dict(utc=now(),job=q['id'],event='claim'))
            if target.exists():
                if not p.exists():atomic(p,target.read_bytes())
                require(digest(target)==digest(p),'uncommitted file mismatch')
            elif not p.exists():
                part=p.with_suffix('.part')
                if part.exists():atomic(R/'incomplete'/(stamp()+p.name+'.partial'),part.read_bytes());part.rename(part.with_suffix('.'+stamp()+'.incomplete'))
                u.run(SEQ,tr,d,masks,fam,c,s,grid)
            if not target.exists():atomic(target,p.read_bytes())
            h=digest(p)
            assert h==digest(target)
            with np.load(p,allow_pickle=False) as z:
                audit={'causal':ca,'effects':ea,'marginal':ma}[q['kind']]
                audit.validate(z,tr,SEQ,fam,c,s,(d,*masks),True)
                m=z['marks'];a=z['updates']
                stats=dict(steps=len(a),segments=int(m[-1,2]),paid=int(m[-1,1]),train_s=float(m[-1,5]),evaluation_s=float(m[:,8].sum()),positions=int(a[:,5].sum()),marks=len(m))
            atomic(proof(q),dict(utc=now(),row=q,sha=h,size=p.stat().st_size,stats=stats,rank=rank,
                   platform='Featurize 4090 FP32',gate=digest(D/'parity.json'),worker_total_s=time.monotonic()-t))
            append(R/f'w{rank}.jsonl',dict(utc=now(),job=q['id'],event='verified'))
def busy():
    a=list(map(int,Path('/proc/stat').read_text().splitlines()[0].split()[1:9]))
    return sum(a),a[3]+a[4]
def monitor(procs):
    last=busy()
    while any(p.poll() is None for p in procs):
        time.sleep(4)
        nowcpu=busy()
        u=100*(1-(nowcpu[1]-last[1])/max(1,nowcpu[0]-last[0]))
        last=nowcpu
        gpu=subprocess.getoutput('nvidia-smi --query-gpu=utilization.gpu,memory.used,power.draw --format=csv,noheader,nounits')
        append(R/'resources.jsonl',dict(utc=now(),gpu=gpu,cpu_busy_pct=u,left_s=round(lease()),workers=sum(p.poll() is None for p in procs)))
def main():
    SCR.mkdir(exist_ok=True)
    lock=(SCR/'train.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    tasks=prep()
    slots=read(D/'picked.json')['for_tune' if SEQ=='tune' else 'for_whole']['slots']
    for retry in range(2):
        left=[i for i,r in enumerate(tasks) if not checked(r)]
        print(now(),'pending',len(left),'workers',slots,flush=True)
        if not left:
            if not (R/(SEQ+'.done')).exists():atomic(R/(SEQ+'.done'),dict(utc=now(),count=len(tasks)))
            return
        if not again():return
        queue=SCR/('queue-'+stamp())
        atomic(queue,'\n'.join(map(str,left)).encode())
        procs=[]
        for i in range(slots):
            with (R/f'worker-{i}.log').open('ab') as log:
                procs.append(subprocess.Popen([sys.executable,'-B','-u',str(BASE/'frun.py'),'worker',str(i),str(queue)]+(['--confirm'] if SEQ=='confirm' else []),cwd=BASE,stdout=log,stderr=subprocess.STDOUT,pass_fds=(lock.fileno(),)))
        monitor(procs)
        print(now(),'exits',[p.wait() for p in procs],flush=True)
        if not again():return
    if all(checked(q) for q in tasks):atomic(R/(SEQ+'.done'),dict(utc=now(),count=len(tasks)))
    else:raise RuntimeError('incomplete after retry')
if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='worker':worker(int(sys.argv[2]),Path(sys.argv[3]))
    else:main()
