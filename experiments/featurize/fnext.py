"""Featurize development locks and held-out gating. No change to original study code."""
import os,sys,time,runpy,subprocess,fcntl,importlib,traceback,hashlib
from common import BASE,read,require,digest,atomic,check_one,project_path,project_lockcheck,manifest,append,stamp,now,safe
import frun
from frun import R,SCR,W,STORE,D,lease,STOP
from verify import locked,sealed_sequence,inventory
F=W/'frontier'
SECTIONS={'base':('causal','select_causal','results/causal'),
          'effects':('effects','effects_audit','results/causal/effects'),
          'marginal':('marginal','marginal_audit','results/causal/marginal')}
STAGES={**{'select_'+s:[dest+'/'+k for k in ('tuning_by_seed.csv','tuning.csv','locked.json')] for s,(_,_,dest) in SECTIONS.items()},
        **{'audit_'+s:['audit/'+label+'_tune.csv'] for s,(label,_,_) in SECTIONS.items()},
        'testinit':['results/causal/initial_test2.npy'],
        'initial_exact':['results/causal/eval_bench/equivalence/initial_exact.json']}
def receipt(phase):return R/'phases'/(phase+'.json')
def restore(k,v):
    src=safe(STORE,'frontier/'+k)
    check_one(src,v)
    dst=safe(F,k)
    if not dst.exists():atomic(dst,src.read_bytes())
    check_one(dst,v)
def store(k):
    src=safe(F,k)
    dest=safe(STORE,'frontier/'+k)
    require('frontier/'+k not in manifest(),'collision with frozen artifact '+k)
    expected=[src.stat().st_size,digest(src)]
    if not dest.exists():atomic(dest,src.read_bytes())
    check_one(dest,expected)
    return expected
def obtain(phase):
    rec=receipt(phase)
    if not rec.exists():return False
    r=read(rec)
    require(r['phase']==phase and r['gate']==digest(D/'parity.json') and set(r['files'])==set(STAGES[phase]),phase+' receipt')
    for k,v in r['files'].items():restore(k,v)
    return True
def stage(phase):
    project_path(W)
    project_lockcheck(W)
    require(not STOP.exists() and phase in STAGES,'phase disabled')
    require((R/'tune.done').is_file(),'training prerequisites')
    if obtain(phase):return
    t=time.monotonic()
    print(now(),'begin',phase,round(lease()),flush=True)
    if phase.startswith(('select_','audit_')):
        from audit_rates import install
        install(W,R/('libm_'+phase+'.jsonl'))
        mode,key=phase.split('_')
        label,mod,dest=SECTIONS[key]
        u=importlib.import_module(label+'_audit')
        if mode=='select':
            if not (F/dest/'locked.json').exists():
                require(not (F/'results/causal/initial_test2.npy').exists(),'test2 already initialized')
                if key=='base':importlib.import_module(mod).main()
                else:u.select()
            lock=u.locked()
            require(len(lock['choices'])==(13 if key=='base' else 2),'choice count')
        else:
            require(obtain('select_'+key),'incomplete selection')
            u.locked()
            if not (F/STAGES[phase][0]).exists():
                if key=='base':u.main('tune')
                else:u.audit('tune')
            from utils import table
            rows=table(F/STAGES[phase][0])
            cert={a['file']:a['sha256'] for a in rows}
            files=list((F/dest/'tune').glob('*.npz'))
            require(len(files)==len(cert)==len(rows)==(1584 if key=='base' else 288),'incomplete audit')
            for p in files:require(cert[p.name]==digest(p),'wrong audit '+p.name)
    else:
        for ph in STAGES:
            if ph==phase:break
            require(obtain(ph),'prerequisite '+ph)
        locked(W,phase!='testinit')
        if not (F/STAGES[phase][0]).exists():
            name,arg=('causal_train','testinit') if phase=='testinit' else ('confirm_all','validate')
            sys.argv=[str(F/(name+'.py')),arg]
            runpy.run_path(sys.argv[0],run_name='__main__')
        if phase=='testinit':
            import causal_audit as ca
            import numpy as np
            d,_,_=ca.masks('test2')
            a=np.load(F/STAGES[phase][0],allow_pickle=False)
            require(a.shape==(d.N,4) and np.isfinite(a).all(),'initial array')
        else:require(len(sealed_sequence(W))==408,'held-out sequence')
    files={k:store(k) for k in STAGES[phase]}
    atomic(receipt(phase),dict(phase=phase,files=files,utc=now(),elapsed_s=time.monotonic()-t,gate=digest(D/'parity.json')))
    print(now(),'returned',phase,round(time.monotonic()-t,2),flush=True)
def enough(buffer):
    return not STOP.exists() and lease()>buffer
def group(jobs,buffer,fd):
    remaining=[i for i in jobs if not obtain(i)]
    if not remaining:return True
    if not enough(buffer):return False
    children={}
    for i in remaining:
        with (R/(i+'.log')).open('ab') as out:
            children[i]=subprocess.Popen([sys.executable,'-B','-u',str(BASE/'fnext.py'),i],cwd=BASE,stdout=out,stderr=subprocess.STDOUT,pass_fds=(fd,))
    codes={k:p.wait() for k,p in children.items()}
    print(now(),codes,flush=True)
    require(not any(codes.values()),codes)
    return all(obtain(i) for i in jobs)
def prepare():
    gate=read(D/'parity.json')
    require(gate['passed'] and all(q['passed'] for q in gate['checks']),'parity')
    for k,h in gate['sources'].items():require(digest(BASE/k)==h,'source drift '+k)
    require(read(R/'tune.done')['count']==1045,'incomplete tuning')
    inventory(W,full=False)
    for q in read(BASE/'completed_tasks.json')['tasks']:
        if q['kind'] in ('causal','effects','marginal'):check_one(F/q['path'],[q['bytes'],q['sha256']])
    for q in read(BASE/'pending_tasks.json')['tune_jobs']:
        require(frun.checked(q),'missing verified fit '+q['id'])
        r=read(frun.proof(q))
        restore(q['path'],[r['size'],r['sha']])
    print(now(),'verified development receipts',flush=True)
def main():
    SCR.mkdir(exist_ok=True)
    lock=(SCR/'next.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    while not (R/'tune.done').exists():
        if not enough(100):return
        time.sleep(2)
    train=(SCR/'train.lock').open('a')
    fcntl.flock(train,fcntl.LOCK_EX)
    prepare()
    fd=lock.fileno()
    if not group(['select_'+k for k in SECTIONS],105,fd):return
    if not group(['audit_'+k for k in SECTIONS],145,fd):return
    while not list((R/'staged').glob('*.json')):
        if not enough(150):return
        time.sleep(2)
    if not enough(140):return
    inventory(W,full=True)
    if not group(['testinit'],135,fd):return
    if not group(['initial_exact'],125,fd):return
    rows=sealed_sequence(W)
    out=R/'confirm_jobs.json'
    if not out.is_file():atomic(out,rows)
    require(read(out)==rows,'confirmation jobs drift')
    print(now(),'all gates passed',len(rows),round(lease()),flush=True)
    train.close()
    if enough(245) and not (R/'confirm.done').exists():
        with (R/'confirm.log').open('ab') as log:
            subprocess.run([sys.executable,'-B','-u',str(BASE/'frun.py'),'--confirm'],cwd=BASE,stdout=log,stderr=subprocess.STDOUT,check=True,pass_fds=(fd,))
if __name__=='__main__':
    if len(sys.argv)==2:stage(sys.argv[1])
    else:main()
