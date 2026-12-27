"""End-of-window seal, only while project workers are idle. No inference or training."""
import os,sys,subprocess,fcntl,time
from pathlib import Path
from common import require,BASE,stamp,now,atomic,digest,read,check_one,manifest,PINS
from frun import SCR,STORE,R,W,D
def check_idle():
    held=[]
    for k in ['train','next','post','staging']:
        f=(SCR/(k+'.lock')).open('a')
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        held.append(f)
    return held
def all_files():
    for f in R.rglob('*'):
        require(not f.is_symlink(),'symlink '+str(f))
        if not f.is_file() or f.name.startswith('.') or f.suffix in ('.part','.ready','.lock','.tmp'):continue
        if f.parent==R/'seals':continue
        yield f
def main():
    held=check_idle()
    epoch=stamp()
    for k,h in PINS.items():require(digest(BASE/k)==h,'protocol drift '+k)
    frozen=manifest()
    jobs=read(BASE/'pending_tasks.json')['tune_jobs']
    if (R/'confirm_jobs.json').exists():jobs+=read(R/'confirm_jobs.json')
    planned={q['path']:q for q in jobs}
    seen=set()
    gatehash=digest(D/'parity.json')
    for p in (R/'fits').rglob('*.json'):
        a=read(p);k=a['row']['path']
        require(k not in seen and planned[k]==a['row'] and a['gate']==gatehash and 'frontier/'+k not in frozen,k)
        check_one(STORE/'frontier'/k,[a['size'],a['sha']])
        seen.add(k)
    # Protect every extra file made on ephemeral storage, including interrupted files.
    # Never treat an unreceipted file as a finished job.
    recovered=[];conflict=[]
    for p in W.rglob('*'):
        if not p.is_file() or '__pycache__' in p.parts:continue
        k=p.relative_to(W).as_posix()
        if k in frozen:continue
        dst=STORE/k
        if dst.is_file():
            if digest(dst)!=digest(p):conflict.append(k)
            else:continue
        q=R/'incomplete'/epoch/k
        atomic(q,p.read_bytes())
        recovered.append(k)
    obs={p.relative_to(R).as_posix():[p.stat().st_size,digest(p)] for p in sorted(all_files())}
    for p in all_files():
        k=p.relative_to(R).as_posix()
        require(k in obs and obs[k][0]==p.stat().st_size,'record in flux '+k)
    data=dict(utc=now(),deadline=(BASE/'deadline').read_text().strip(),archived_extra=recovered,
        conflicts=conflict,verified_jobs=len(seen),manifest=digest(BASE/'project_manifest.json'),
        sources={p.name:digest(p) for p in sorted(BASE.glob('*.py'))},
        locks_acquired=len(held),nvidia=subprocess.getoutput('nvidia-smi --query-gpu=name,memory.used,utilization.gpu --format=csv,noheader'),
        files=obs,bytes=sum(v[0] for v in obs.values()))
    atomic(R/'seals'/(epoch+'.json'),data)
    print(now(),'sealed',epoch,'verified',len(seen),'files',len(obs),'bytes',data['bytes'],'extra',len(recovered),'conflicts',conflict,'gpu',data['nvidia'],flush=True)
if __name__=='__main__':main()
