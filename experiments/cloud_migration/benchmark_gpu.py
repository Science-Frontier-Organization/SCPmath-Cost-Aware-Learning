"""Default: display hardware information only. Explicit GCE opt-in for fixed TRAIN arithmetic probes."""
import argparse, json, os, sys, time, traceback, subprocess
from pathlib import Path
from common import (BASE,PROJECT,require,read,atomic,gce,set_env,tagpath,source_lock,now,
                    checked_run,project_path,verify_versions,stamp)
import hardware
def worker(o):
    run,identity=checked_run(o.tag)
    require(o.backend==identity['backend'],'backend changed')
    folder=run/'probes'
    index,slot=o.worker
    require(0<=index<identity['devices'] and 0<=slot<identity['slots'],'worker mismatch')
    name=f'{index}-{slot}'
    path=folder/(name+'.json')
    require(not path.exists(),'existing probe record')
    traces=[]
    state={'device':index,'slot':slot,'utc':now(),'passed':False,'checks':traces}
    try:
        project_path(PROJECT)
        import parity,cuda_adapter as ad
        import torch
        tr=ad.ct.Segments('train').attach()
        device=ad.configure(index) if o.backend=='cuda' else torch.device('cpu')
        state['backend']=str(device)
        if o.backend=='cuda':state['arithmetic']=ad.arithmetic()
        state['limits']=parity.LIMITS
        if slot==0:
            parity.checks(tr,device,traces)
            failures=[v for v in traces if not v['passed']]
            require(traces and not failures,'parity check failed: '+str(failures[:4]))
            atomic(folder/f'card-{index}.ok',{'checks':len(traces),'utc':now()})
        def barrier():
            atomic(folder/(name+'.ready'),{'utc':now()})
            deadline=time.monotonic()+1800
            while not (folder/'start').is_file():
                require(not (folder/'cancel').exists() and time.monotonic()<deadline,'probe cancelled or timed out')
                time.sleep(.2)
        state['timing']=parity.throughput(tr,device,barrier)
        state['passed']=True
    except BaseException:
        state['error']=traceback.format_exc()
        raise
    finally:
        state['finished']=now()
        atomic(path,state)
def validate_gate(run,identity,live=True):
    ledger=read(run/'parity.json')
    require(ledger['passed'] and ledger['signature']==identity['signature'] and
            ledger['inputs']==identity['inputs'],'invalid parity gate')
    from common import digest
    require(len(ledger['records'])==identity['devices']*identity['slots'],'incomplete concurrency test')
    for i in range(identity['devices']):
        for j in range(identity['slots']):
            p=run/'probes'/f'{i}-{j}.json'
            require(ledger['records'][p.name]==digest(p),'probe changed')
            q=read(p)
            require(q['passed'] and q['device']==i and q['slot']==j and q['timing']['units_sec']>0,'unusable device')
            if j==0:require(len(q['checks'])>=60 and all(v['passed'] for v in q['checks']),'failed comparison')
    if live:require(hardware.signature(hardware.inventory())==identity['signature'],'hardware/software changed')
    return ledger
def benchmark(o):
    from verify import inventory,protocols
    from common import digest
    ident=gce()
    require(not os.environ.get('PYTHONOPTIMIZE'),'use nonoptimized interpreter')
    verify_versions(o.backend)
    run=tagpath(o.tag)
    require(not run.exists(),'choose a new probe tag. Existing logs are preserved.')
    inv=inventory()
    hw=hardware.inventory()
    hardware.check_capacity(hw,o.backend,o.slots)
    protocols()
    devices=len(hw['visible_devices']) if o.backend=='cuda' else 1
    identity=dict(started=now(),gce=ident,inputs=source_lock(),backend=o.backend,slots=o.slots,devices=devices,
        signature=hardware.signature(hw),inventory=inv)
    folder=run/'probes'
    folder.mkdir(parents=True,exist_ok=False)
    atomic(run/'identity.json',identity)
    atomic(run/'hardware.json',hw)
    processes=[]
    def launch(index,slot):
        with (folder/f'{index}-{slot}.log').open('xb') as f:
            processes.append(subprocess.Popen([sys.executable,'-B','-u',str(BASE/'benchmark_gpu.py'),
                '--execute','--backend',o.backend,'--tag',o.tag,'--worker',str(index),str(slot)],
                cwd=BASE,stdout=f,stderr=subprocess.STDOUT))
    deadline=time.monotonic()+1800
    def wait_ready(paths):
        while not all(p.exists() for p in paths):
            require(all(p.poll() is None for p in processes),'probe exited early, inspect per-device logs')
            require(time.monotonic()<deadline,'probe startup timeout')
            time.sleep(.3)
    pairs=[(i,j) for i in range(devices) for j in range(o.slots)]
    try:
        for i in range(devices):launch(i,0)
        wait_ready([folder/f'card-{i}.ok' for i in range(devices)])
        for i,j in pairs:
            if j>0:launch(i,j)
        wait_ready([folder/f'{i}-{j}.ready' for i,j in pairs])
        atomic(folder/'start',{'utc':now()})
        codes=[p.wait() for p in processes]
        require(not any(codes),'failed concurrent arithmetic benchmark')
        recs={};ts=[]
        for i,j in pairs:
            p=folder/f'{i}-{j}.json'
            q=read(p)
            require(q['passed'],'probe did not pass')
            ts.append(q['timing'])
            recs[p.name]=digest(p)
        elapsed=max(t['end'] for t in ts)-min(t['begin'] for t in ts)
        # A balanced aggregate for simultaneous equal micro-workloads, with straggler limits.
        units=sum(t['main_units'] for t in ts)/max(t['train_seconds'] for t in ts)
        stories=192*len(ts)/max(t['eval_seconds'] for t in ts)
        estimate=(1045*4096+408*5120)/units+(1045*512+408*15*2048)/stories
        stats=dict(combined_probe_seconds=elapsed,units_per_s=units,stories_per_s=stories,
                   projected_parallel_h=estimate/3600,
                   excludes='setup, high-variance path length, audit, CPU timing, calibration, retries, idle and cloud overhead')
        atomic(run/'parity.json',dict(passed=True,utc=now(),records=recs,signature=identity['signature'],
               inputs=identity['inputs'],estimate=stats))
        validate_gate(run,identity,live=False)
        print(json.dumps(stats,indent=2));print('Only probes completed. No formal jobs launched.')
    except BaseException:
        if not (folder/'cancel').exists():atomic(folder/'cancel',{'utc':now(),'reason':traceback.format_exc()})
        for p in processes:p.wait()
        raise
def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('--execute',action='store_true')
    a.add_argument('--tag')
    a.add_argument('--backend',choices=('cpu','cuda'),default='cuda')
    a.add_argument('--slots',type=int,default=1,help='concurrent workers per visible GPU, or per CPU backend')
    a.add_argument('--worker',nargs=2,type=int,help=argparse.SUPPRESS)
    o=a.parse_args()
    set_env()
    if not o.execute:
        print(json.dumps(hardware.inventory(),indent=2))
        print('READ ONLY. No training, probe, GCE metadata access or upload. No parity certificate.')
        return
    if o.worker is not None:worker(o)
    else:benchmark(o)
if __name__=='__main__':main()
