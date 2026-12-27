"""Read-only local verification of received artifacts. No model execution."""
from pathlib import Path
import argparse,datetime as dt,time,json,hashlib,collections,statistics,math,zipfile
B=Path(__file__).resolve().parent
SRC=B.parent/'cloud_migration'
def get(p):return json.loads(p.read_bytes())
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def time_of(t):return dt.datetime.fromisoformat(t).timestamp()
def lines(p):
    if not p.is_file():return []
    out=[]
    for s in p.read_text(encoding='utf8').splitlines():
        try:out.append(json.loads(s))
        except ValueError:pass
    return out
def inspect(tag='r1',verify=False):
    path=B/'returns'/tag
    r=path/'record'
    pending=get(SRC/'pending_tasks.json')
    tasks=pending['tune_jobs']
    known={q['path']:q for q in tasks}
    old={q['path'] for q in get(SRC/'completed_tasks.json')['tasks']}
    if (r/'confirm_jobs.json').is_file():known.update({q['path']:q for q in get(r/'confirm_jobs.json')})
    gate=r/'check1/parity.json';q=get(gate);gatehash=sha(gate)
    assert q['passed'] and all(v['passed'] for v in q['checks'])
    events=lines(path/'mirror.jsonl')
    recv={v['file']:time_of(v['utc']) for v in events if 'file' in v}
    on_disk={p.relative_to(r/'new/frontier').as_posix():p for p in (r/'new/frontier').rglob('*.npz')}
    rows=[];unmatched=[];hashes={};used=set()
    for jf in (r/'fits').rglob('*.json'):
        rec=get(jf);q=rec['row'];k=q['path']
        assert k not in used and k not in old and known[k]==q and rec['gate']==gatehash
        used.add(k)
        p=on_disk.get(k)
        if p is None:unmatched.append(k);continue
        assert p.stat().st_size==rec['size']
        if verify:
            assert sha(p)==rec['sha']
            with zipfile.ZipFile(p) as z:assert z.testzip() is None
        hashes[k]=rec['sha']
        rows.append(rec)
    rows.sort(key=lambda r:r['utc'])
    now=time.time()
    def describe(vals):
        return dict(min=round(min(vals),3),median=round(statistics.median(vals),3),mean=round(statistics.mean(vals),3),max=round(max(vals),3)) if vals else {}
    delay=[recv['record/new/frontier/'+v['row']['path']]-time_of(v['utc']) for v in rows if 'record/new/frontier/'+v['row']['path'] in recv]
    rs=lines(r/'resources.jsonl')
    gpu=[(float(v['gpu'].split(',')[0]),float(v['gpu'].split(',')[1]),float(v['gpu'].split(',')[2])) for v in rs if len(v.get('gpu','').split(','))==3]
    completes=collections.Counter(q['row']['kind']+'/'+q['row']['stage'] for q in rows)
    counts={i:sum(time_of(v['utc'])>now-i for v in rows) for i in (60,180,300,600)}
    start=time_of((r/'run.log').read_text().split(' ')[0]) if (r/'run.log').exists() and (r/'run.log').stat().st_size else None
    duration=(now-start) if start else 0.
    verified_tune=sum(v['row']['stage']=='tune' for v in rows)
    v=dict(utc=dt.datetime.now(dt.timezone.utc).isoformat(),tag=tag,completed_pairs=len(rows),stages=dict(completes),
      unmatched_receipt=unmatched,unmatched_npz=sorted(k for k in on_disk if k not in used and k in known),
      last_heartbeat_s=round(now-max((time_of(e['utc']) for e in events if 'beat' in e),default=0),2),
      arrival_delay_s_vs_receipt=describe(delay),checked_sha256_and_crc=verify,
      recent_counts=counts,elapsed_s=round(duration,2),tune_per_active_hour=round(verified_tune*3600/duration,1) if duration>0 else None,
      gpu_utilization=describe([x[0] for x in gpu]),gpu_MiB=describe([x[1] for x in gpu]),gpu_power_W=describe([x[2] for x in gpu]),
      host_cpu=describe([x['cpu_busy_pct'] for x in rs]),active_workers=rs[-1]['workers'] if rs else None,
      unverified_tune=1045-verified_tune,unverified_confirm=408-(len(rows)-verified_tune),
      total_formal_old_plus_new=2297+len(rows),attempt_errors=sum(s.read_text(errors='replace').count('Traceback') for s in r.rglob('worker-*.log')))
    return v,hashes,[q for q in tasks if q['path'] not in hashes]
if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('--tag',default='r1');a.add_argument('--verify',action='store_true');a.add_argument('--save',action='store_true')
    opts=a.parse_args()
    v,h,rest=inspect(opts.tag,opts.verify or opts.save)
    print(json.dumps(v,ensure_ascii=False))
    if opts.save:
        d=B/'audits'/dt.datetime.now().strftime('%Y%m%d_%H%M%S')
        d.mkdir(parents=True)
        for k,z in [('verification',v),('received',h),('remaining_tune',rest)]:
            (d/(k+'.json')).write_text(json.dumps(z,ensure_ascii=False,indent=1),encoding='utf8')
