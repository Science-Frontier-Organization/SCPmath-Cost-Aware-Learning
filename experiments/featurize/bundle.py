"""Read-only local audit and incremental recovery archive. Never write to either original study."""
from pathlib import Path
from collections import Counter
import datetime as dt,hashlib,json,zipfile,os,sys,argparse,statistics,csv
from progress import B,SRC,get,sha,lines,time_of,inspect
from common import require,check_one,atomic,now,stamp,safe
def check_remote(r,proof):
    p=get(proof)
    require(p['manifest']==sha(SRC/'project_manifest.json'),'frozen manifest')
    for k,v in p['files'].items():check_one(safe(r,k),v)
    for k,h in p['sources'].items():
        local=(B/k) if (B/k).exists() else SRC/k
        require(local.is_file() and sha(local)==h,k+' remote source drift')
    return p
def audit(tag,final):
    d=B/'returns'/tag;r=d/'record'
    verified,hashes,remaining=inspect(tag,True)
    if final:assert not verified['unmatched_receipt'] and not verified['unmatched_npz'],'wait for matching result/receipt'
    gate=get(r/'check1/parity.json')
    check=sha(r/'check1/parity.json')
    compat=get(r/'compatibility.json')
    assert compat['parity']==check and compat['inventory']['verified'] and compat['inventory']['files']==2855
    assert len(gate['checks'])==897 and not gate['flags']['autocast'] and not gate['flags']['matmul_tf32'] and not gate['flags']['cudnn_tf32']
    uploads=get(sorted((r/'staged').glob('*.json'))[-1])
    assert uploads['manifest']==sha(SRC/'project_manifest.json') and uploads['count']==2855
    for name,v in uploads['archives'].items():
        assert (B/'outbox'/(name+'.sha')).read_text().strip()==v['sha256']
    planned=get(SRC/'pending_tasks.json')
    old=get(SRC/'completed_tasks.json')
    phases={}
    for p in sorted((r/'phases').glob('*.json')):
        a=get(p)
        assert a['gate']==check and a['phase']==p.stem
        for k,e in a['files'].items():check_one(safe(r/'new/frontier',k),e)
        phases[p.stem]=a['utc']
    events=lines(d/'mirror.jsonl')
    received={q['file']:q for q in events if 'file' in q}
    arr=sorted([a for a in (get(p) for p in (r/'fits').rglob('*.json')) if a['row']['path'] in hashes],key=lambda x:x['utc'])
    delays=[]
    for p in arr:
        q=received['record/new/frontier/'+p['row']['path']]
        assert q['sha']==p['sha'] and q['n']==p['size']
        delays.append(time_of(q['utc'])-time_of(p['utc']))
    assert len(arr)==len(hashes)
    spare=B/'returns'/'ssd'
    rawlog=lines(spare/'copy.jsonl') if tag=='r1' else []
    extras=[];copied=set();lag=[]
    for x in rawlog:
        if 'k' not in x:continue
        k=x['k']
        if k in copied:continue
        copied.add(k)
        check_one(safe(spare,k),[x['n'],x['h']])
        if k not in hashes:extras.append(k)
        else:require(hashes[k]==x['h'],'two channels disagree '+k)
        lag.append(time_of(x['utc'])-x['t'])
    completed=Counter(a['row']['id'] for a in arr)
    aux=B/'returns'/'aux'
    extra_log=lines(aux/'evidence.jsonl') if tag=='r1' else []
    extra_files={x['k']:x for x in extra_log if 'k' in x}
    not_matched=[]
    for k,x in extra_files.items():
        check_one(safe(aux,k),[x['n'],x['h']])
        if not (r/k).exists():not_matched.append(k)
        else:check_one(safe(r,k),[x['n'],x['h']])
    records=[j for f in sorted(r.rglob('w*.jsonl')) for j in lines(f)]
    starts=Counter(v['job'] for v in records if v['event']=='claim')
    finishes=Counter(v['job'] for v in records if v['event']=='verified')
    summary=dict(utc=now(),mode='final' if final else 'snapshot',phases=phases,verified=verified,gate=check,
        experiment_end=arr[-1]['utc'] if arr else None,received_files=len(received),counts_by_source=old['counts'],
        mirror_retries=[q for q in events if 'retry' in q],mirror_audits=[q for q in events if 'audit' in q],
        seconds_to_local_p95=sorted(delays)[max(0,(len(delays)*95+99)//100-1)] if delays else None,
        claims=sum(starts.values()),verified_events=sum(finishes.values()),open=list((starts-finishes).elements()),
        multiple_claims={k:n for k,n in starts.items() if n>1},post_seal_files=[],
        direct_receipts=dict(copied=len(extra_files),unmatched=not_matched,errors=[q for q in extra_log if 'error' in q]),
        ssd_channel=dict(copied=len(copied),unmatched=extras,errors=[q for q in rawlog if 'error' in q],
            median_s=statistics.median(lag) if lag else None,max_s=max(lag) if lag else None))
    if final:
        proof=sorted((r/'seals').glob('*.json'))[-1]
        remote=check_remote(r,proof)
        assert remote['verified_jobs']==len(hashes) and finishes==completed,'event audit'
        assert not remote['conflicts'] and not remote['archived_extra'],'inspect uncommitted work first'
        extras=[k for k in r.rglob('*') if k.is_file() and k.parent!=proof.parent and k.relative_to(r).as_posix() not in remote['files']]
        summary.update(seal=proof.name,seal_sha=sha(proof),sealed_files=len(remote['files']),sealed_bytes=remote['bytes'],
            post_seal_files=[p.relative_to(r).as_posix() for p in extras])
        assert not extras and not summary['open'] and not summary['ssd_channel']['unmatched'] and not not_matched,'late writes, request a new seal'
        assert not any(f.name.startswith('.') and f.name.endswith('.part') for f in d.rglob('*'))
    return summary,hashes,remaining,arr
def build(tag='r1',final=False):
    d=B/'returns'/tag;r=d/'record'
    result,hashes,todo,arr=audit(tag,final)
    out=B/'audits'/('final-' if final else 'snapshot-')
    out=out.with_name(out.name+stamp())
    out.mkdir(parents=True)
    cfg=get(SRC/'pending_tasks.json')
    confirms=get(r/'confirm_jobs.json') if (r/'confirm_jobs.json').is_file() else None
    if confirms is not None:
        require(len(confirms)==len({q['path'] for q in confirms})==408,'confirmation keys')
        require(Counter(q['seed'] for q in confirms)==Counter({k:17 for k in range(1901,1925)}),'seed slots')
        require(not {q['path'] for q in confirms}.intersection(q['path'] for q in get(SRC/'completed_tasks.json')['tasks']+cfg['tune_jobs']),'task overlap')
        for v in cfg['confirm_slots']:
            require(sum((q['kind'],q['seed'])==(v['kind'],v['seed']) for q in confirms)==v['slots'],'frozen slot counts')
    left_conf=[x for x in confirms if x['path'] not in hashes] if confirms is not None else cfg['confirm_slots']
    finished=set(result['phases'])
    if 'catalog_pairs' in finished:
        require(any(k.endswith('/census.npz') for k in get(r/'phases/catalog_pairs.json')['files']),'shared census')
        finished.add('catalog_census')
    outstanding=[x for x in cfg['groups'][2:] if x['group'] not in finished]
    n_gpu=len(todo)+result['verified']['unverified_confirm']
    rest=dict(utc=now(),tune_jobs=todo,confirmation_frozen=confirms is not None,
        confirm_jobs_or_unselected_slots=left_conf,counts=dict(tune=len(todo),confirmation=result['verified']['unverified_confirm']),
        other_original_groups=cfg['groups'][2:],other_pending_groups=outstanding,returned_phases=result['phases'],
        units_min_max=[n_gpu+sum(x[k] for x in outstanding) for k in ('minimum','maximum')],
        note='Read phase receipts and per-unit logs before resuming any group. No confirmed task may be repeated.')
    for name,data in [('verification',result),('received',hashes),('remaining',rest)]:atomic(out/(name+'.json'),data)
    with (out/'gpu_fits.csv').open('x',encoding='utf-8-sig',newline='') as dst:
        writer=csv.writer(dst)
        fields=['steps','segments','paid','positions','marks','train_s','evaluation_s']
        writer.writerow(['utc','id','family','cell','seed','rank','worker_s',*fields,'sha256'])
        for a in arr:writer.writerow([a['utc'],a['row']['id'],a['row']['family'],a['row']['cell'],a['row']['seed'],a['rank'],a['worker_total_s'],*[a['stats'][k] for k in fields],a['sha']])
    print(out,flush=True)
    return out
def pack(out,tag):
    d=B/'returns'/tag
    final=get(out/'verification.json')['mode']=='final'
    if final:check_remote(d/'record',d/'record/seals'/get(out/'verification.json')['seal'])
    captured=get(out/'received.json')
    name='delta'+stamp().replace('T','').replace('Z','')
    z=B/'outbox'/(name+'.zip')
    index={}
    base='recovery/'+name+'/'
    with zipfile.ZipFile(z.with_suffix('.building'),'x',compression=zipfile.ZIP_STORED,allowZip64=True) as target:
        for root,prefix in [(d/'record','record/'),(out,'audit/'),(B,'helpers/')]:
            paths=sorted(root.rglob('*')) if root!=B else sorted(root.glob('*.py'))
            for p in paths:
                if not p.is_file() or p.is_symlink() or p.name.startswith('.') or p.suffix in ('.tmp','.part','.lock'):continue
                k=prefix+p.relative_to(root).as_posix()
                if not final and k.startswith('record/fits/') and get(p)['row']['path'] not in captured:continue
                if not final and k.startswith('record/new/frontier/') and ('/tune/' in k or '/confirm/' in k) and k.endswith('.npz') and k[len('record/new/frontier/'):] not in captured:continue
                b=p.read_bytes()
                index[k]=[len(b),hashlib.sha256(b).hexdigest()]
                target.writestr(base+k,b)
        for p,k in [(d/'mirror.jsonl','logs/mirror.jsonl'),(B/'returns'/'ssd'/'copy.jsonl','logs/ssd.jsonl'),(B/'returns'/'aux'/'evidence.jsonl','logs/evidence.jsonl'),(B/'returns'/'direct2'/'transfers.jsonl','logs/direct2.jsonl')]:
            if not p.exists():continue
            b=p.read_bytes()
            index[k]=[len(b),hashlib.sha256(b).hexdigest()]
            target.writestr(base+k,b)
        body=dict(final=final,tag=tag,manifest=sha(SRC/'project_manifest.json'),files=index)
        target.writestr(base+'index.json',json.dumps(body,ensure_ascii=False,sort_keys=True,indent=1))
    with zipfile.ZipFile(z.with_suffix('.building')) as target:
        assert target.testzip() is None
        assert len(target.namelist())==1+len(index)
        for k,(n,h) in index.items():
            b=target.read(base+k)
            assert len(b)==n and hashlib.sha256(b).hexdigest()==h
    z.with_suffix('.building').rename(z)
    value=sha(z)
    atomic(z.with_suffix('.sha'),value.encode('ascii'))
    atomic(out/'archive.json',dict(name=z.name,sha256=value,size=z.stat().st_size,indexed=len(index),final=final))
    print(z.name,z.stat().st_size,len(index),value,flush=True)
    return z
if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('--tag',default='r1');a.add_argument('--final',action='store_true');a.add_argument('--zip',action='store_true')
    opt=a.parse_args();assert opt.tag.isalnum() and __debug__
    out=build(opt.tag,opt.final)
    if opt.final or opt.zip:
        from window_report import report
        report(out,opt.tag)
    if opt.zip:pack(out,opt.tag)
