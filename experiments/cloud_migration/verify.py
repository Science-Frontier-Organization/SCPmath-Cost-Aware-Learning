"""Offline release, frozen selection and task partition checks. No sampling or test2 scoring."""
import argparse, sys
from collections import Counter
from pathlib import Path
from common import BASE,PROJECT,require,safe,read,manifest,digest,check_map,project_path,project_lockcheck

def inventory(root=PROJECT,full=True):
    from common import PINS
    for k,h in PINS.items():require(digest(safe(BASE,k))==h,'pinned file changed '+k)
    items=manifest()
    if full:check_map(root,items)
    else:project_lockcheck(root)
    done=read(BASE/'completed_tasks.json')
    todo=read(BASE/'pending_tasks.json')
    ds=done['tasks'];ts=todo['tune_jobs']
    require(len(ds)==done['total']==2297 and len(ts)==1045,'wrong counts')
    require(not done['terminal_failed'] and Counter(r['kind']+'/'+r['stage'] for r in ds)==done['counts'],'completed partition')
    require(Counter(r['kind'] for r in ts)=={'causal':903,'effects':38,'marginal':104},'pending partition')
    require(Counter((r['kind'],r['slots']) for r in todo['confirm_slots'])=={('causal',13):24,('effects',2):24,('marginal',2):24},
            'unresolved confirmation slot counts')
    for k in ['causal','effects','marginal']:
        require(sorted(q['seed'] for q in todo['confirm_slots'] if q['kind']==k)==list(range(1901,1925)),'seed drift')
    for a in ['path','id']:require(len({v[a] for v in ds+ts})==len(ds)+len(ts),'overlapping '+a)
    for r in ds:require(items.get('frontier/'+r['path'])==[r['bytes'],r['sha256']],r['id'])
    for r in ts:
        require(r['stage']=='tune' and 'frontier/'+r['path'] not in items,'tune already completed')
        if root==PROJECT:require(not safe(root/'frontier',r['path']).exists(),'unexpected file in source')
    require([sum(g[key] for g in todo['groups']) for key in ('minimum','maximum')]==todo['units_min_max']==[1916,1980],
            'other units changed')
    if root==PROJECT:
        for f in ['results/causal/initial_test2.npy','results/calibration/raw/test2.npz',
                  'results/calibration/features/test2.npz','results/causal/locked.json',
                  'results/causal/effects/locked.json','results/causal/marginal/locked.json']:
            require(not safe(root/'frontier',f).exists(),'source no longer sealed')
    return dict(files=len(items),bytes=sum(v[0] for v in items.values()),verified=full,
           completed=len(ds),tuning=len(ts),confirm=sum(q['slots'] for q in todo['confirm_slots']))
def protocols(root=PROJECT):
    """Only imports, locked hashes, menu order and source checks. Not an experiment."""
    where=project_path(root)
    import causal_audit as a,effects_audit as b,marginal_audit as c,lm_audit,cal_audit
    import causal_train as ct,effects_train as et,marginal_train as mt
    import confirm_all,quota_collect,prior_execute,catalog_times,cal_time,cal_report
    import net_evidence,prior_times,quota_report,lm_summary,causal_summary,effects_summary,marginal_summary
    require(a.ROOT==where,'module path mismatch')
    for mod in (a,b,c):mod.protocol()
    lm=lm_audit.chosen()
    require(lm['strong']=='iid' and lm['primary']=='auto','lm lock')
    require(cal_audit.validate()['leader']=='full','calibration lock')
    quota_collect.guard('old')
    require(prior_execute.prices(),'prior price dependencies')
    selected=read(confirm_all.EX/'preferred.json')
    require(selected['source']==digest(where/'score_exact.py') and selected['selected']==1,'argmax selection')
    for mod in (catalog_times,prior_times):
        require((mod.DEST/'replay.npz').is_file() and (mod.DEST/'expected.csv').is_file(),'timing controls')
    completed=read(BASE/'completed_tasks.json')['tasks']
    todo=read(BASE/'pending_tasks.json')['tune_jobs']
    for kind,u in [('causal',ct),('effects',et),('marginal',mt)]:
        jobs=u.jobs('tune')
        cfg=ct.P.config if u is ct else u.config
        known=[r for r in completed+todo if r['kind']==kind and r['stage']=='tune']
        require(len(known)==len(jobs),'missing tune keys')
        for r in known:
            f,c,s=r['family'],r['cell'],r['seed']
            require((f,c,s)==jobs[r['order']] and list(cfg(f,c))==r['config'],r['id'])
            dest=ct.SEQ if u is ct else u.OUT
            require((dest/'tune'/f'{f}-{c:02d}-{s}.npz')==where/r['path'],'output path mismatch')
    require(len(ct.P.GRID)==15 and tuple(ct.P.SEED_TEST)==tuple(range(1901,1925)),'schedule changed')
    return dict(locked64=True,development512='protocols only',calibration='locked',prior='guarded',held_out='not loaded')
def locked(root,need_testinit=False):
    where=project_path(root)
    import causal_audit,effects_audit,marginal_audit,cal_audit,cal_common
    require(causal_audit.ROOT==where,'root drift')
    for u,n in [(causal_audit,13),(effects_audit,2),(marginal_audit,2)]:
        u.protocol();require(len(u.locked()['choices'])==n,'selection missing')
    require(cal_audit.validate()['choices'],'calibration not sealed')
    if need_testinit:cal_common.can_open()
def sealed_sequence(root):
    locked(root,True)
    import confirm_all as ca
    choice,deps=ca.checks()
    z=read(ca.CHECK)
    require(z['deps']==deps and z['unequal']==0 and choice==z['chosen']==1,'initial equivalence not verified')
    out=[]
    names={ca.ct:'causal',ca.et:'effects',ca.mt:'marginal'}
    for module,f,c,s in ca.sequence():
        parent=ca.SEQ if module is ca.ct else module.OUT
        p=(parent/'confirm'/f'{f}-{c:02d}-{s}.npz').relative_to(root/'frontier')
        out.append(dict(id=p.with_suffix('').relative_to('results').as_posix(),kind=names[module],
                   stage='confirm',family=f,cell=c,seed=s,path=p.as_posix()))
    slots=read(BASE/'pending_tasks.json')['confirm_slots']
    require(len(out)==len(set(r['path'] for r in out))==408,'missing confirmation keys')
    for q in slots:require(sum((r['kind'],r['seed'])==(q['kind'],q['seed']) for r in out)==q['slots'],'slot mismatch')
    return out
def main():
    require(__debug__,'use Python without -O')
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('--protocols',action='store_true')
    a.add_argument('--quick',action='store_true')
    opts=a.parse_args()
    print(inventory(full=not opts.quick))
    if opts.protocols:print(protocols())
if __name__=='__main__':main()
