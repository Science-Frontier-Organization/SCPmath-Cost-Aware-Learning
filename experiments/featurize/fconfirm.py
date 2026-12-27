"""Resume ONLY the locked confirmations, using the verified GPU worker and local disk relay."""
import sys,os,time,fcntl,threading,subprocess
from pathlib import Path
if '--confirm' not in sys.argv:sys.argv.append('--confirm')
import frun,fnext,fquick
from frun import R,SCR,STORE,W,D,STOP,lease
from common import BASE,require,read,check_one,digest,now,stamp,atomic,append
from verify import inventory,sealed_sequence
Q=SCR/'validation_io'
V=R/'validation'
fquick.Q=Q
fquick.RELAY=V
def ensure(src,dst):
    if not dst.exists():atomic(dst,src.read_bytes())
    check_one(dst,[src.stat().st_size,digest(src)])
def worker(rank,queue):
    frun.R=Q
    frun.D=Q/'check1'
    frun.STORE=Q/'new'
    frun.worker(rank,queue)
def drain():
    done=threading.Event();done.set();fquick.relay(done)
def preflight():
    seal=R/'seals'/'20261226T154155303799Z.json'
    require(digest(seal)=='82ea5e29046f323da1d7552747364d3331a2bb9deee3b1c4fc006c3d9de42ed4','previous window seal')
    hist=read(seal)
    for k,h in hist['sources'].items():require(digest(BASE/k)==h,k)
    for k,v in hist['files'].items():check_one(R/k,v)
    require(frun.SEQ=='confirm' and lease()>300 and not STOP.exists(),'wrong phase or paused')
    Q.mkdir(exist_ok=True);V.mkdir(exist_ok=True)
    ensure(D/'parity.json',Q/'check1/parity.json')
    ensure(R/'confirm_jobs.json',Q/'confirm_jobs.json')
    inventory(W,full=True)
    fnext.prepare()
    for ph in fnext.STAGES:require(fnext.obtain(ph),ph)
    tasks=sealed_sequence(W)
    require(tasks==frun.plan() and len(tasks)==408,'selection sequence changed')
    require(not {q['path'] for q in tasks}.intersection(q['path'] for q in read(BASE/'pending_tasks.json')['tune_jobs']+read(BASE/'completed_tasks.json')['tasks']),'overlap')
    require(frun.env()==read(D/'parity.json')['env'],'hardware or libraries changed')
    drain()
    info=dict(utc=now(),phase='confirm',count=len(tasks),seal=digest(seal),gate=digest(D/'parity.json'),queue=digest(R/'confirm_jobs.json'),env=read(D/'parity.json')['env'],deadline=(BASE/'deadline').read_text().strip())
    atomic(V/'starts'/(stamp()+'.json'),info)
    return tasks
def run():
    locks=[]
    for key in ('post','next','train','staging'):
        fp=(SCR/(key+'.lock')).open('a')
        fcntl.flock(fp,fcntl.LOCK_EX|fcntl.LOCK_NB);locks.append(fp)
    print(now(),'checking prior seal and all frozen locks',flush=True)
    tasks=preflight()
    slots=read(D/'picked.json')['for_whole']['slots']
    require(slots==8,'unapproved slot count')
    for attempt in range(2):
        left=[i for i,x in enumerate(tasks) if not frun.checked(x)]
        print(now(),'verified',408-len(left),'pending',len(left),'workers',slots,flush=True)
        if not left:break
        if not frun.again():return
        queue=Q/('queue-'+stamp())
        atomic(queue,'\n'.join(map(str,left)).encode('ascii'))
        done=threading.Event()
        procs=[]
        for rank in range(slots):
            with (Q/f'worker-{rank}.log').open('ab') as log:
                procs.append(subprocess.Popen([sys.executable,'-B','-u',str(BASE/'fconfirm.py'),'worker',str(rank),str(queue),'--confirm'],cwd=BASE,stdout=log,stderr=subprocess.STDOUT,pass_fds=tuple(fp.fileno() for fp in locks)))
        thread=threading.Thread(target=fquick.relay,args=(done,),daemon=True);thread.start()
        frun.R=V
        try:frun.monitor(procs)
        finally:frun.R=R
        codes=[p.wait() for p in procs]
        done.set();thread.join();drain()
        print(now(),'exits',codes,flush=True)
        for p in (Q/'fits').rglob('*.json'):require(frun.checked(read(p)['row']),'uncommitted local receipt')
        if not frun.again():break
    pending=[q['id'] for q in tasks if not frun.checked(q)]
    if pending:
        print(now(),'not committed',len(pending),pending[:4],flush=True)
        if frun.again():raise RuntimeError('review workers before any further attempts')
        return
    if not (R/'confirm.done').exists():atomic(R/'confirm.done',dict(utc=now(),count=408,source=digest(R/'confirm_jobs.json')))
    print(now(),'all 408 confirmations verified',flush=True)
if __name__=='__main__':
    if sys.argv[1]=='worker':worker(int(sys.argv[2]),Path(sys.argv[3]))
    else:run()
