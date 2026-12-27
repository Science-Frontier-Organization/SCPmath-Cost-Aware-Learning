"""Local, read-only progress and checksum audit for the continuation. No model evaluation."""
from pathlib import Path
import argparse,collections,datetime as dt,hashlib,json,statistics,sys,time,zipfile,csv,os
from common import check_one,require,read,digest,now,stamp,atomic,append,safe
from progress import B,SRC,lines,time_of
R=B/'returns/r1/record'
D=B/'returns/direct2'
S=B/'returns/ssd'
P=B/'continuation'
SEAL='20261226T154155303799Z.json'
SEALHASH='82ea5e29046f323da1d7552747364d3331a2bb9deee3b1c4fc006c3d9de42ed4'
def check(q,description):
    if not q:raise ValueError(description)
def ledger():
    require(digest(R/'seals'/SEAL)==SEALHASH,'old seal changed')
    hist=read(R/'seals'/SEAL)
    check_one(R/'confirm_jobs.json',hist['files']['confirm_jobs.json'])
    check_one(R/'check1/parity.json',hist['files']['check1/parity.json'])
    frozen=read(SRC/'pending_tasks.json');rows=read(R/'confirm_jobs.json')
    existing={q['path'] for q in read(SRC/'completed_tasks.json')['tasks']+frozen['tune_jobs']}
    require(len(existing)==2297+1045,'original work')
    require(len(rows)==len({r['id'] for r in rows})==len({r['path'] for r in rows})==408,'plan')
    for q in rows:require(q['path'] not in existing and q['stage']=='confirm','duplicate research')
    for q in frozen['confirm_slots']:
        require(sum((r['kind'],r['seed'])==(q['kind'],q['seed']) for r in rows)==q['slots'],'slots')
    return rows
def last(p):
    result=lines(p)
    return result[-1] if result else {}
def report(full=False,save=False):
    plan=ledger()
    gate=digest(R/'check1/parity.json')
    records=[];missing=[];direct=0;main=0;both=0
    extra=[];counts=collections.Counter();starts=collections.Counter();finishes=collections.Counter()
    for f in (R/'validation').glob('w*.jsonl'):
        for e in lines(f):
            if e.get('event')=='claim':starts[e['job']]+=1
            if e.get('event')=='verified':finishes[e['job']]+=1
    for q in plan:
        k=q['path']
        proof='fits/'+q['kind']+'/confirm/'+Path(k).stem+'.json'
        files=[]
        for tag,r,u in [('direct',D,S),('primary',R,R/'new/frontier')]:
            p=r/proof;raw=u/k
            if not p.is_file() or not raw.is_file():continue
            rec=read(p)
            require(rec['row']==q and rec['gate']==gate and rec['stats']['marks']==15,'receipt drift '+k)
            require(raw.stat().st_size==rec['size'],'size '+k)
            if full:
                check_one(raw,[rec['size'],rec['sha']])
                if not files:
                    with zipfile.ZipFile(raw) as z:require(z.testzip() is None,'CRC '+k)
            if tag=='primary':main+=1
            else:direct+=1
            files.append(rec)
        if not files:
            missing.append(q)
            continue
        if len(files)==2:
            require(files[0]==files[1],'two receipt streams disagree')
            both+=1
        rec=files[0];counts[q['kind']]+=1
        records.append(rec)
    records.sort(key=lambda v:v['utc'])
    gpu=lines(R/'validation/resources.jsonl')
    start=(R/'validation_run.log').read_text().splitlines()
    first=next(time_of(v.split()[0]) for v in start if 'pending 408 workers 8' in v)
    elapsed=(time_of(records[-1]['utc']) if len(records)==408 else time.time())-first
    steps=sum(a['stats']['steps'] for a in records)
    N=len(records)
    recent=sum(time.time()-time_of(x['utc'])<300 for x in records)
    util=[float(a['gpu'].split(',')[0]) for a in gpu if len(a.get('gpu','').split(','))==3]
    extra=[q for q in (R/'phases').glob('*.json') if not (q.stem.startswith(('audit_','select_')) or q.stem in ('testinit','initial_exact'))]
    phases={q.stem:read(q)['utc'] for q in sorted((R/'phases').glob('*.json'))}
    live={}
    for k,p in [('primary',R.parent/'mirror.jsonl'),('direct',S/'copy.jsonl'),('receipts',D/'transfers.jsonl')]:
        item=last(p);live[k]=dict(age=round(time.time()-time_of(item['utc']),2),error=item.get('error'))
    affected={}
    for f in sorted(list((R/'validation').glob('worker-*.log'))+list(R.glob('*.log'))):
        if not f.exists():continue
        t=f.read_text(encoding='utf8',errors='replace')
        if 'Traceback (most recent call last)' in t:affected[f.name]=t.splitlines()[-1][:160]
    info=dict(utc=now(),completed=N,pending=408-N,verified_raw=full,primary=main,direct=direct,crosschecked=both,
        kinds=dict(counts),verified_last_5_min=recent,elapsed_s=elapsed,estimated_remaining_minutes=round(elapsed*(408-N)/N/60,1) if N else None,
        seconds_per_fit=statistics.mean(q['worker_total_s'] for q in records) if N else None,updates=steps,
        last_record=(records[-1]['utc'] if N else None),gpu_last=gpu[-1] if gpu else {},gpu_mean_pct=round(statistics.mean(util),2) if util else None,
        received_claims=sum(starts.values()),verified_events=sum(finishes.values()),repeated_claims={k:v for k,v in starts.items() if v>1},
        phases=phases,live=live,errors=affected,confirmed=(R/'confirm.done').exists(),post_complete=(R/'post.done').exists(),
        post_files={p.stem:len(lines(p)) for p in sorted((R/'units').glob('*.jsonl'))})
    if save:
        d=P/stamp()
        d.mkdir(parents=True)
        atomic(d/'progress.json',info);atomic(d/'still_unverified.json',missing)
        atomic(d/'hashes.json',{q['row']['path']:q['sha'] for q in records})
        if N:
            with (d/'confirm.csv').open('x',encoding='utf-8-sig',newline='') as f:
                w=csv.writer(f);cols=['steps','segments','paid','positions','marks','train_s','evaluation_s']
                w.writerow(['id','seed','family','cell','worker','utc','elapsed_s',*cols,'sha256'])
                for q in records:w.writerow([q['row']['id'],q['row']['seed'],q['row']['family'],q['row']['cell'],q['rank'],q['utc'],q['worker_total_s'],*[q['stats'][k] for k in cols],q['sha']])
        print(d)
    return info
if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('--save',action='store_true')
    opt=a.parse_args()
    z=report(opt.save,opt.save)
    print('local',dt.datetime.now().isoformat(timespec='seconds'),'confirmed',z['completed'],'remaining',z['pending'],'primary',z['primary'],'direct',z['direct'],'last 5 min',z['verified_last_5_min'],'ETA min',z['estimated_remaining_minutes'])
    print(z['kinds'],'gpu',z['gpu_last'].get('gpu'),'mean',z['gpu_mean_pct'],'lag',[x['age'] for x in z['live'].values()],'traces',z['errors'],'repeat',len(z['repeated_claims']))
    if z['confirmed']:print('post',z['post_files'],'phase',sorted(z['phases'],key=z['phases'].get)[-1:],'complete',z['post_complete'])
