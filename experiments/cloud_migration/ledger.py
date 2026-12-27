"""Stage receipts, integrity and recovery. No algorithms or model evaluation."""
from pathlib import Path
import csv,hashlib,json,os,zipfile
from common import (BASE,manifest,check_map,require,read,safe,digest,stamp,now,atomic,visible_paths,encode)
from pipeline import PHASES,TIMED,BATCH,ACCEL
from cloud_worker import receipt,validate_receipt,preserve_part
from verify import sealed_sequence

LM='frontier/results/lm'
CT='frontier/results/causal'
CAL='frontier/results/calibration'
CAT=CT+'/replication/timing'
PRI=CT+'/replication/prior/cpu'
FRESH=CT+'/replication/prior/fresh'
REQ={
 'select_base':CT+'/locked.json','select_effects':CT+'/effects/locked.json',
 'select_marginal':CT+'/marginal/locked.json','testinit':CT+'/initial_test2.npy',
 'initial_exact':CT+'/eval_bench/equivalence/initial_exact.json',
 'cal_holdout':CAL+'/raw/test2.json','cal_features':CAL+'/features/test2.npz',
 'scatter':FRESH+'/source.json','catalog_tune':CAT+'/locked.json','catalog_pairs':CAT+'/paired.csv',
 'prior_tune':PRI+'/locked.json','prior_pairs':PRI+'/paired.csv',
 'cal_report':CAL+'/report/summary.json','quota_report':FRESH+'/evaluation/integrity.json',
 'catalog_report':CAT+'/stats.json','prior_report':PRI+'/stats.json',
 'cal_timing_report':CAL+'/cpu/summary.csv'}
for short,p in [('lm',LM),('base',CT),('effects',CT+'/effects'),('marginal',CT+'/marginal')]:
    REQ[short+'_report']=p+'/report/inference.json'
    REQ[short+'_net']=p+'/report/evidence/summary.json'
for phase,args in PHASES.items():
    if phase.startswith('audit_'):REQ[phase]='frontier/audit/'+args[0].split('_')[0]+'_'+args[1]+'.csv'
def marker(run,phase):return run/'stages'/(phase+'.json')
def manifest_chain(run,deep=False):
    known=manifest()
    missing=[]
    for phase in PHASES:
        p=marker(run,phase)
        if not p.exists():
            missing.append(phase)
            continue
        require(not missing,'out-of-order receipt '+phase)
        entry=read(p)
        require(entry['phase']==phase and entry['gate']==digest(run/'parity.json'),'invalid stage receipt '+phase)
        require(not set(entry['outputs']).intersection(known),'overwritten data')
        known.update(entry['outputs'])
    if deep:check_map(run/'workspace',known)
    return known,missing
def scan(root):
    return {p.relative_to(root).as_posix():p for p in visible_paths(root)}
def fileset(root,prior):
    fresh=scan(root)
    require(not set(prior).difference(fresh),'lost input')
    return {k:p for k,p in fresh.items() if k not in prior}
def fits(run,phase):
    return (read(BASE/'pending_tasks.json')['tune_jobs'] if phase=='tune512' else
            sealed_sequence(run/'workspace'))
def verify_stage(run,phase,delta):
    root=run/'workspace'
    if phase in REQ:require(REQ[phase] in delta,'missing output '+REQ[phase])
    require(delta and not any('failed-' in Path(k).name or k.endswith('.part') for k in delta),'partial stage')
    for k,p in delta.items():
        require(p.stat().st_size>0,'empty output '+k)
        if k.endswith('.json'):read(p)
        if k.endswith('.npz'):
            with zipfile.ZipFile(p) as z:require(z.testzip() is None,'CRC failure '+k)
    if phase in BATCH:
        jobs=fits(run,phase)
        expected={'frontier/'+q['path'] for q in jobs}
        require(set(delta)==expected,'unexpected output or missing fits')
        for r in jobs:validate_receipt(run,r)
    elif phase in TIMED:
        counts={'time64':52,'time512':204,'timecal':24,'catalog_tune':24,'prior_tune':24}
        if phase=='timecal':n=sum(k.endswith('.json') and '/runs/' in k for k in delta)
        else:n=sum(k.endswith('.npz') and not k.endswith('/census.npz') for k in delta)
        if phase in counts:require(n==counts[phase],(phase,n,'timing count'))
        else:
            require(n in (64,80,96),'timing layouts')
            with delta[REQ[phase]].open(encoding='utf8',newline='') as f:
                require(len(list(csv.DictReader(f)))==n,'missing timing records')
            if phase=='catalog_pairs':require(CAT+'/census.npz' in delta,'missing shared census')
    elif phase=='initial_exact':
        z=read(delta[REQ[phase]])
        require(z['unequal']==0 and z['jobs']==408,'initial validation failed')
    elif phase=='cal_holdout':
        require(read(delta[REQ[phase]])['file']==digest(root/CAL/'raw/test2.npz'),'raw holdout hash mismatch')
    elif phase=='scatter':
        for key,h in read(delta[REQ[phase]])['files'].items():
            require(digest(safe(root/'frontier',key))==h,'scatter mismatch')
def commit(run,phase,before,attempt):
    root=run/'workspace'
    changes=fileset(root,before)
    verify_stage(run,phase,changes)
    # Original scripts use exclusive creation. Recheck all relevant input bytes at stage boundaries.
    check_map(root,before)
    outputs={k:[p.stat().st_size,digest(p)] for k,p in changes.items()}
    record=dict(phase=phase,utc=now(),gate=digest(run/'parity.json'),attempt=attempt,outputs=outputs)
    atomic(marker(run,phase),record)
    return outputs
def resumable(phase,k):
    if phase in BATCH:return k.endswith('.npz')
    if phase=='scatter':return k.startswith(FRESH+'/scatter_') and k.endswith('.npz')
    if phase=='timecal':return k.startswith(CAL+'/cpu/runs/') and k.endswith('.json')
    if phase in TIMED:return k.endswith('.npz')
    return False
def recover(run,phase,before):
    # Recover verified individual runs, isolate only uncommitted aggregate files for this stage.
    root=run/'workspace'
    changes=fileset(root,before)
    dirs=set()
    for key,p in changes.items():
        if resumable(phase,key):
            if key.endswith('.npz'):
                with zipfile.ZipFile(p) as z:require(z.testzip() is None,'damaged completed result, review required')
            else:read(p)
            continue
        if phase in ('testinit','cal_holdout','cal_features','initial_exact') and not key.endswith('.part'):
            raise RuntimeError('inspect interrupted holdout stage before any further access: '+key)
        dirs.add(p.parent)
        preserve_part(run,p)
    for folder in sorted(dirs,key=lambda d:-len(d.parts)):
        while folder!=root and folder.exists() and not any(folder.iterdir()):
            folder.rmdir()
            folder=folder.parent
    # A process can die between mkdir(exist_ok=False) and the first output.
    if phase.endswith(('_net','_report')) and phase in REQ:
        d=(root/REQ[phase]).parent
        if d.is_dir() and not any(d.iterdir()):d.rmdir()
def ledger_rows(run):
    """Never use mixed-platform worker seconds as a comparative metric."""
    ident=read(run/'identity.json')
    yield ['source','phase','platform','device','id','path','sha256','bytes','train_s','evaluation_s','formal_timing']
    old=read(BASE/'completed_tasks.json')['tasks']
    with (BASE/'local_audit/causal_existing.csv').open(encoding='utf8',newline='') as f:
        info={v['id']:v for v in csv.DictReader(f)}
    for v in old:
        t=info.get(v['id'],{})
        yield ['input',v['stage'],'Windows-CPU','Ryzen 7 255',v['id'],v['path'],v['sha256'],v['bytes'],
                 t.get('train_s',''),t.get('evaluation_s',''),'no']
    for phase in PHASES:
        stage=read(marker(run,phase))
        for k,(n,h) in stage['outputs'].items():
            dev,task,train,ev='cpu',k,'',''
            if phase in BATCH:
                p=safe(run/'fits',k.removeprefix('frontier/')+'.json')
                q=read(p);dev=q['device'];task=q['job']['id']
                train=q['stats']['train_s'];ev=q['stats']['evaluation_s']
            elif phase in ACCEL and ident['backend']=='cuda':dev='cuda:0+cpu'
            yield ['output',phase,'GCE-'+ident['gce']['machine'],dev,task,k,h,n,train,ev,
                   'serial CPU' if phase in TIMED else 'no']
def finish(run):
    import io
    known,missing=manifest_chain(run,True)
    require(not missing and not fileset(run/'workspace',known),'incomplete ledger')
    for phase in BATCH:
        for r in fits(run,phase):validate_receipt(run,r)
    buf=io.StringIO(newline='')
    csv.writer(buf).writerows(ledger_rows(run))
    target=run/'platforms.csv'
    raw=buf.getvalue().encode('utf8')
    if target.exists():require(target.read_bytes()==raw,'platform ledger drift')
    else:atomic(target,raw)
    proofs={phase:digest(marker(run,phase)) for phase in PHASES}
    end=dict(tag=run.name,phases=proofs,all_complete=True,inputs=digest(run/'identity.json'),
             parity=digest(run/'parity.json'),platforms=digest(target),verified_fits=1453)
    if (run/'complete.json').exists():require(read(run/'complete.json')==end,'completion receipt changed')
    else:atomic(run/'complete.json',end)
    return end
