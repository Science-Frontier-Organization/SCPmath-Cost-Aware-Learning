"""I/O isolation only. Drain the original queue naturally, then reuse exactly frun.worker."""
import os,sys,fcntl,threading,time,subprocess,shutil,datetime,traceback
from pathlib import Path
import frun
from frun import R,SCR,W,STORE,D,STOP,lease
from common import BASE,read,digest,require,atomic,now,stamp,check_one
Q=SCR/'io_stage'
RELAY=R/'fast'
def relay(done):
    copied=set()
    mutable={}
    while True:
        final=done.is_set()
        for prefix in ('new','fits','incomplete'):
            for p in (Q/prefix).rglob('*'):
                if p in copied or not p.is_file() or p.name.startswith('.'):continue
                dst=R/p.relative_to(Q)
                if not dst.is_file():atomic(dst,p.read_bytes())
                check_one(dst,[p.stat().st_size,digest(p)])
                copied.add(p)
        for p in list(Q.glob('w*.jsonl'))+list(Q.glob('worker-*.log')):
            sig=p.stat().st_size
            if mutable.get(p)==sig:continue
            data=p.read_bytes()
            if len(data)!=sig:continue
            atomic(RELAY/p.name,data,replace=True)
            mutable[p]=sig
        if final:return
        done.wait(1.2)
def worker(rank,queue):
    frun.R=Q
    frun.STORE=Q/'new'
    frun.D=Q/'check1'
    # The authorized deadline is immutable for this window. No implicit extension.
    stop_at=float((Q/'lease_end').read_text())
    frun.again=lambda:time.time()+105<stop_at and not (SCR/'STOP_FAST').exists() and not STOP.exists()
    frun.worker(rank,queue)
def main():
    require(sys.platform=='linux' and __debug__ and lease()>280,'no transition near deadline')
    require(not Q.exists() and not RELAY.exists() and not STOP.exists(),'one transition only')
    tasks=frun.prep()
    require(not (R/'tune.done').exists() and read(D/'picked.json')['for_tune']['slots']==8,'not a tuning run')
    cutoff=datetime.datetime.fromisoformat((BASE/'deadline').read_text().strip()).timestamp()
    Q.mkdir()
    atomic(Q/'lease_end',str(cutoff).encode('ascii'))
    atomic(Q/'check1/parity.json',(D/'parity.json').read_bytes())
    require(digest(Q/'check1/parity.json')==digest(D/'parity.json'),'gate')
    # Only the original runner consumes jobs until its current eight workers have all exited.
    notice=dict(utc=now(),reason='finish current jobs, isolate network storage from training')
    atomic(STOP,notice)
    print(now(),'requested graceful drain',flush=True)
    lock=(SCR/'train.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX)
    nxt=(SCR/'next.lock').open('a')
    fcntl.flock(nxt,fcntl.LOCK_EX)
    require(read(STOP)==notice,'separate stop request')
    RELAY.mkdir()
    STOP.rename(RELAY/'drain.json')
    print(now(),'exclusive lease, prior workers done',flush=True)
    slots=8
    for attempt in range(2):
        left=[i for i,q in enumerate(tasks) if not frun.checked(q)]
        print(now(),'open',len(left),'attempt',attempt,flush=True)
        if not left:break
        if STOP.exists() or lease()<=120 or (SCR/'STOP_FAST').exists():return
        queue=Q/('queue-'+stamp())
        atomic(queue,'\n'.join(map(str,left)).encode('ascii'))
        done=threading.Event()
        procs=[]
        for i in range(slots):
            with (Q/f'worker-{i}.log').open('ab') as log:
                procs.append(subprocess.Popen([sys.executable,'-B','-u',str(BASE/'fquick.py'),'worker',str(i),str(queue)],
                    cwd=BASE,stdout=log,stderr=subprocess.STDOUT,pass_fds=(lock.fileno(),nxt.fileno())))
        thread=threading.Thread(target=relay,args=(done,),daemon=True);thread.start()
        frun.monitor(procs)
        print(now(),'worker exits',[p.wait() for p in procs],flush=True)
        done.set();thread.join()
        # Retry the copy from local disk on any missed commit. Never issue a second run for it.
        for p in (Q/'fits').rglob('*.json'):
            q=read(p)['row']
            if not frun.checked(q):
                relay(done)
                require(frun.checked(q),'missing relay receipt')
        if STOP.exists() or (SCR/'STOP_FAST').exists():return
        if lease()<=120:break
    left=[q for q in tasks if not frun.checked(q)]
    print(now(),'remaining tune',len(left),flush=True)
    if left:
        if lease()>120:raise RuntimeError('check worker records before retry')
        return
    atomic(R/'tune.done',dict(utc=now(),count=len(tasks)))
    lock.close();nxt.close()
    if lease()>106:
        with (R/'next.log').open('ab') as log:
            subprocess.run([sys.executable,'-B','-u',str(BASE/'fnext.py')],cwd=BASE,stdout=log,stderr=subprocess.STDOUT,check=True)
if __name__=='__main__':
    if len(sys.argv)>1:worker(int(sys.argv[2]),Path(sys.argv[3]))
    else:main()
