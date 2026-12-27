"""Admission-only overlap. Never enters the test timer until the original study is sealed."""
import os,sys,time,threading,traceback,fcntl,subprocess
from pathlib import Path
source=Path(__file__).resolve().parent
if source.name=='ctxroute':source=source.parent/'ctx01'
sys.path.insert(0,str(source))
os.chdir(source)
os.environ.update(CTX_OUT=str(Path.home()/'mm26context/v1/results'),CTX_BACKUP=str(source/'stable'),
  CTX_LIMIT=(source.parent/'deadline').read_text().strip(),CTX_CORES='12,13,10,11,8,9,6,7',
  OMP_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
  PYTHONHASHSEED='0',CUBLAS_WORKSPACE_CONFIG=':4096:8')
from driver import plan,run_stage,choose,monitor
from guard import ready
from archive import *
def run(K,n):
    fd=(OUT/'.control.lock').open('a')
    fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
    restore_existing()
    protocol=check_code()
    gate=ready(False)
    assert gate['mem'][2]>30*1024**3 and len(gate['cpus'])>=14
    group='prep'+str(time.time_ns());session=OUT/'sessions'/group
    atom(session/'start.json',dict(utc=utc(),gate=gate,admission=hfile(__file__),protocol=protocol))
    stop=threading.Event()
    t=threading.Thread(target=mirror,args=(stop,))
    t.start()
    try:
        m=threading.Thread(target=monitor,args=(stop,group,False),daemon=True)
        m.start()
        s=plan(512,K,n,0)
        run_stage(s,'dev',None)
        choose(s)
        atom(session/'done.json',dict(utc=utc(),K=K,n=n))
    except BaseException:
        atom(session/'error.json',dict(utc=utc(),trace=traceback.format_exc()))
        raise
    finally:
        stop.set();t.join()
    assert inventory(BACK)==inventory()
    fd.close()
    prior=source.parent/'record'
    while True:
        check(1200)
        seals=sorted((prior/'seals').glob('*.json'))
        if (prior/'post.done').exists() and seals and 'post.done' in parse(seals[-1])['files']:break
        time.sleep(5)
    print(utc(),'strict release',flush=True)
    os.execv(sys.executable,[sys.executable,'-u','-B','driver.py','run','512','1024','2048','4096',
                                  '--K',str(K),'--n',str(n)])
if __name__=='__main__':run(int(sys.argv[1]),int(sys.argv[2]))
