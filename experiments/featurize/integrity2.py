"""Cross-check private local mirrors and kept historical files, without running any research jobs."""
import csv,json,sys,time,statistics,collections,datetime as dt,zipfile
from pathlib import Path
from follow import B,R,P,D,S,SEAL,SEALHASH,ledger
from progress import lines,time_of,SRC
from common import check_one,now,read,require,stamp,atomic,safe,digest
from pipeline import PHASES
def check_initial():
    ledger();h=read(R/'seals'/SEAL)
    for k,v in h['files'].items():check_one(safe(R,k),v)
    return len(h['files'])
def distribution(values):
    if not values:return {}
    return dict(n=len(values),mean=statistics.mean(values),median=statistics.median(values),
        p95=sorted(values)[(95*len(values)+99)//100-1],max=max(values))
def direct(last=False):
    prior=read(R/'seals'/SEAL)['files']
    extra=lines(D/'transfers.jsonl')
    direct={v['k']:v for v in extra if 'k' in v}
    lag=[];ahead=[];received=0
    for k,x in direct.items():
        require(k not in prior,'historical overwrite '+k)
        check_one(safe(D,k),[x['n'],x['h']])
        if (R/k).exists():
            check_one(safe(R,k),[x['n'],x['h']])
            received+=1
        else:ahead.append(k)
        if k.startswith('new/'):lag.append(time_of(x['utc'])-x['modified'])
    raw={v['k']:v for v in lines(S/'copy.jsonl') if '/confirm/' in v.get('k','')}
    results=[time_of(v['utc'])-v['t'] for v in raw.values()]
    jobs=ledger();keys={j['path'] for j in jobs}
    require(set(raw)<=keys,'unknown independent fit')
    if last:
        require(not ahead and len(raw)==408,'await all three channels')
        require(not [q for q in D.rglob('*.part')],'incomplete direct transfer')
        for q in jobs:
            k=q['path'];p='fits/'+q['kind']+'/confirm/'+Path(k).stem+'.json'
            require(p in direct,'missing direct receipt '+p)
            rec=read(R/p)
            require(rec['row']==q and rec['sha']==raw[k]['h'] and rec['size']==raw[k]['n'],'direct pair '+p)
            check_one(safe(S,k),[rec['size'],rec['sha']])
        for unit in (R/'units').glob('*.jsonl'):
            for a in lines(unit):
                k='new/frontier/'+a['key']
                require(k in direct and direct[k]['h']==a['value'][1],'direct evidence missing '+k)
    return dict(utc=now(),prior_file_count=len(prior),independent_npz=len(raw),extra_received=received,
        direct_receipts=sum(k.startswith('fits/') for k in direct),
        post_direct_files=sum(k.startswith('new/') for k in direct),ahead=ahead,
        independent_transfer_delay=distribution(results),post_transfer_delay=distribution(lag),
        errors=[q for q in extra if 'error' in q])
def phase_counts():
    cfg=read(SRC/'pending_tasks.json')
    receipts={p.stem:read(p) for p in (R/'phases').glob('*.json')}
    # fnext.STAGES predates the pipeline's audit_tune_* spelling. Bind the
    # exact first-window path and the exact pipeline command before mapping.
    aliases={}
    for name,source in [('base','causal'),('effects','effects'),('marginal','marginal')]:
        stored='audit_'+name
        stage='audit_tune_'+name
        require(PHASES[stage]==(source+'_audit','tune'),stage)
        require(stored in receipts and set(receipts[stored]['files'])=={'audit/'+source+'_tune.csv'},stored)
        aliases[stored]=stage
    require(len(receipts)==len(PHASES)-2 and {aliases.get(s,s) for s in receipts}==set(PHASES)-{'tune512','confirm512'},'missing stage receipt')
    require(read(R/'tune.done')['count']==1045 and read(R/'confirm.done')['count']==408 and (R/'post.done').exists(),'incomplete')
    keys=set()
    for ph,meta in receipts.items():
        require(ph==meta['phase'] and meta['gate']==digest(R/'check1/parity.json'),'wrong gate')
        for k,z in meta['files'].items():
            require(k not in keys and 'frontier/'+k not in read_manifest,'multiple writer '+k)
            keys.add(k)
            check_one(safe(R/'new/frontier',k),z)
        if ph in ('time64','time512','timecal','catalog_tune','catalog_pairs','prior_tune','prior_pairs'):
            require(meta['hardware']==read(R/'cpu_time_platform.json') and meta['device']=='cpu','mixed timers')
    def files(ph,suffix,part=None):
        return [k for k in receipts[ph]['files'] if k.endswith(suffix) and (not part or part in k)]
    totals=dict(confirm512=408,testinit=1,initial_exact=1,cal_holdout=len(files('cal_holdout','/test2.npz')),
        scatter=len(files('scatter','.npz','/scatter_')),time64=len(files('time64','.npz','/time/')),
        time512=len(files('time512','.npz','/time/')),timecal=len(files('timecal','.json','/runs/')),
        catalog_census=len(files('catalog_pairs','/census.npz')))
    for name in ('catalog','prior'):
        totals[name+'_tune']=len(files(name+'_tune','.npz','/tune/'))
        totals[name+'_pairs']=len(files(name+'_pairs','.npz','/paired/'))
        require(totals[name+'_pairs']%16==0,'unbalanced paired timing')
    for group in cfg['groups'][1:]:
        n=totals[group['group']]
        require(group['minimum']<=n<=group['maximum'],(group,n))
    for key in ['testinit','initial_exact']:totals.pop(key)
    return dict(phase_count=len(receipts)+2,phase_aliases=aliases,groups=totals,units_this_window=sum(totals.values()),
        post_receipts={ph:dict(files=len(a['files']),utc=a['utc'],seconds=a.get('seconds',a.get('elapsed_s'))) for ph,a in receipts.items()})
read_manifest=read(SRC/'project_manifest.json')
def finish(out):
    old=check_initial()
    q=direct(True)
    a=phase_counts()
    root=read(out/'verification.json')
    require(root['verified']['completed_pairs']==1453 and not root['multiple_claims'] and not root['open'],'claims')
    require(read(out/'remaining.json')['units_min_max']==[0,0],'accounting')
    seal=read(R/'seals'/root['seal'])
    require(not seal['archived_extra'] and not seal['conflicts'],'uncommitted artifacts')
    require(len(seal['files'])>old and len(seal['files'])==root['sealed_files'],'seal')
    a.update(utc=now(),old_sealed=old,new_files=len(seal['files'])-old,new_bytes=seal['bytes']-read(R/'seals'/SEAL)['bytes'],
        seal_count=root['sealed_files'],direct=q)
    atomic(out/'closure.json',a)
    print('Checked',a['units_this_window'],'units,',a['phase_count'],'phases,',a['new_files'],'new files')
    return a
if __name__=='__main__':
    if len(sys.argv)>1:finish(Path(sys.argv[1]))
    else:print(check_initial(),direct(False))
