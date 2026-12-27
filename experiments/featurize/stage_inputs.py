"""Stage only immutable, byte-checked data on local VM storage. No model/data analysis."""
import os, time, sys, zipfile, hashlib, fcntl
from common import BASE,require,manifest,atomic,check_one,digest,now,read,stamp,PINS
from frun import SCR,W,R,lease,STOP
PACKS=[
'870e10e5ab1ec030b413a7c167175106551c4d9b85c1fba3621d76fc4a71bad3',
'2b2a5f4af353952c89a55b03cfbbad5488343a8e9fdc787b5a4616bc94ca5611',
'e0a191322936d06ace964fd19a02ee5d337dfee78d82e253aaad62e56de54d01',
'553cf16be6a08714b44db770ca8966a2843d5b934028629917bd600fef9b10a6',
'c54f19be362e8759f839b5ab1f352ac871c88c524aa3835cff024e1d13545952']
def main():
    SCR.mkdir(exist_ok=True)
    f=(SCR/'staging.lock').open('a')
    fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
    cache=BASE/'incoming'
    index=manifest()
    for k,h in PINS.items():require(digest(BASE/k)==h,k)
    need=set(range(5))
    seen=set()
    log={}
    while need:
        if STOP.exists() or lease()<65:return
        if 4 in need and (cache/'p04a.ok').is_file() and not (cache/'p04.ok').is_file():
            src=cache/'p04a.zip'
            require(digest(src)==PACKS[4],'parallel transfer')
            target=cache/'p04.zip'
            if not target.exists():os.link(src,target)
            require(digest(target)==PACKS[4],'parallel/canonical')
            (cache/'p04.ok').touch()
        for i in sorted(need):
            k='p%02d'%i
            if not (cache/(k+'.ok')).is_file():continue
            pack=cache/(k+'.zip')
            require(digest(pack)==PACKS[i],k)
            n=size=0
            with zipfile.ZipFile(pack) as z:
                for key in z.namelist():
                    if not key.startswith('project/'):continue
                    p=key[8:]
                    expected=index[p]
                    require(p not in seen,'multiple packages '+p)
                    seen.add(p)
                    dst=W/p
                    if not dst.exists():atomic(dst,z.read(key))
                    check_one(dst,expected)
                    n+=1;size+=expected[0]
            log[k]=dict(utc=now(),sha256=PACKS[i],files=n,raw_bytes=size)
            print(k,n,size,now(),flush=True)
            need.remove(i)
        if need:time.sleep(3)
    require(seen==set(index),'incomplete project')
    atomic(R/'staged'/(stamp()+'.json'),dict(manifest=digest(BASE/'project_manifest.json'),utc=now(),archives=log,count=len(seen)))
    print('ready',len(seen),now(),flush=True)
if __name__=='__main__':main()
