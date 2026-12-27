import sys,os,time,traceback,subprocess,json,datetime,platform,math
from pathlib import Path
from common import BASE,PROJECT,read,atomic,append,require,check_one,manifest,set_env,now,digest,stamp,project_path
set_env()
D=BASE/'record'/'check1'
D.mkdir(exist_ok=True,parents=True)
def env():
    import torch,numpy
    return dict(os=platform.platform(),python=sys.version,torch=str(torch.__version__),numpy=numpy.__version__,
         cuda=torch.version.cuda,driver=subprocess.check_output(['nvidia-smi','--query-gpu=driver_version','--format=csv,noheader'],text=True).strip(),
         gpu=torch.cuda.get_device_name(),memory=torch.cuda.get_device_properties(0).total_memory,cpus=len(os.sched_getaffinity(0)))
def attach():
    project_path(PROJECT)
    import fparity as p, fdevice as a
    dev=a.configure(0)
    require('4090' in a.torch.cuda.get_device_name(0),'wrong machine')
    return a,p,a.ct.Segments('train').attach(),dev
def gate():
    require(not (D/'parity.json').exists(),'gate previously evaluated')
    for k,v in manifest().items():
        if k.endswith('.py') or k.startswith(('frontier/tmp/blocks/train_','frontier/audit/splits.','frontier/results/causal/replication/causal-4096','frontier/results/lm/snapshots/full-04-800-4096','gradient_test/assets/stories260K/')):check_one(PROJECT/k,v)
    a,p,tr,dev=attach()
    state=dict(utc=now(),env=env(),flags=a.arithmetic(),limits=p.LIMITS,passed=False,checks=[],
              sources={k:digest(BASE/k) for k in ['fdevice.py','fparity.py','common.py','local_audit/cpu_first_steps.json','project_manifest.json']})
    try:
        p.checks(tr,dev,state['checks'])
        failed=[q for q in state['checks'] if not q['passed']]
        print('Failed checks',len(failed),'of',len(state['checks']),failed[:8],flush=True)
        state['passed']=bool(state['checks'] and not failed)
    except Exception:
        state['error']=traceback.format_exc()
        raise
    finally:
        state['end']=now()
        atomic(D/'parity.json',state)
    require(state['passed'],'numerical differences. do not combine results')
def short(n,i):
    a,p,tr,dev=attach()
    def wait():
        atomic(D/f'{n}-{i}.ready',dict(t=now()))
        end=time.monotonic()+180
        while not (D/f'{n}.go').exists():
            require(time.monotonic()<end,'barrier timeout');time.sleep(.04)
    results=p.throughput(tr,dev,wait)
    atomic(D/f'{n}-{i}.json',results)
def bench():
    require(read(D/'parity.json')['passed'],'parity first')
    estimates=[]
    for n in [1,2,4,8]:
        if (D/f'{n}.summary.json').exists():
            estimates.append(read(D/f'{n}.summary.json'));continue
        print('Begin slots',n,now(),flush=True)
        procs=[subprocess.Popen([sys.executable,'-B','-u',str(BASE/'fprobe.py'),str(n),str(i)],cwd=BASE) for i in range(n)]
        end=time.monotonic()+160
        while not all((D/f'{n}-{i}.ready').exists() for i in range(n)):
            require(all(p.poll() is None for p in procs) and time.monotonic()<end,'probe failure')
            time.sleep(.08)
        atomic(D/f'{n}.go',dict(utc=now()))
        require(not any([p.wait() for p in procs]),'benchmark worker failed')
        q=[read(D/f'{n}-{i}.json') for i in range(n)]
        wall=max(t['end'] for t in q)-min(t['begin'] for t in q)
        units=sum(t['main_units'] for t in q)/max(t['train_seconds'] for t in q)
        stories=n*192/max(t['eval_seconds'] for t in q)
        seconds=6369280/units+13068800/stories
        result=dict(utc=now(),slots=n,wall=wall,units_s=units,eval_s=stories,
             allocated_MiB=sum(t['peak_allocated_MiB'] for t in q),reserved_MiB=sum(t['peak_reserved_MiB'] for t in q),
             predicted_parallel_hours=seconds/3600,tune_jobs_per_h=3600/(4096/units+512/stories))
        print(result,flush=True);atomic(D/f'{n}.summary.json',result);estimates.append(result)
    atomic(D/'picked.json',dict(for_whole=min(estimates,key=lambda v:v['predicted_parallel_hours']),
         for_tune=max(estimates,key=lambda v:v['tune_jobs_per_h']),table=estimates))
if __name__=='__main__':
    if len(sys.argv)==3:short(int(sys.argv[1]),int(sys.argv[2]))
    else:
        if not (D/'parity.json').is_file():gate()
        bench()
