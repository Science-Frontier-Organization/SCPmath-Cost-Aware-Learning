"""Recover a complete sealed return into a FRESH empty record directory. Does not schedule work."""
import sys,re,os,shutil,fcntl
from pathlib import Path
from common import BASE,read,require,check_one,digest,manifest,safe,atomic,stamp,PINS
def recover(key):
    require(re.fullmatch('delta[0-9]+',key) and sys.platform=='linux','expected a numbered Featurize return archive')
    lock=(BASE/'recovery.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    root=BASE/'recovery'/key
    dst=BASE/'record'
    require(not dst.exists(),'live or prior records present. Use them directly or restore to a fresh workspace.')
    for path,h in PINS.items():require(digest(BASE/path)==h,'source mismatch '+path)
    manifest()
    x=read(root/'index.json');v=read(root/'audit/verification.json')
    require(x['final'] and v['mode']=='final' and x['manifest']==digest(BASE/'project_manifest.json'),'missing sealed recovery index')
    for k,z in x['files'].items():check_one(safe(root,k),z)
    seal=safe(root/'record/seals',v['seal'])
    require(digest(seal)==v['seal_sha'],'seal drift')
    receipt=read(seal)
    for k,entry in receipt['files'].items():check_one(safe(root/'record',k),entry)
    for k,h in receipt['sources'].items():require(digest(BASE/k)==h,'source drift '+k)
    target=BASE/('.restore-'+stamp())
    target.mkdir()
    for k,z in x['files'].items():
        if not k.startswith('record/'):continue
        dest=safe(target,k[7:])
        dest.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(safe(root,k),dest)
        check_one(dest,z)
    require(not dst.exists(),'another process is active')
    target.rename(dst)
    print('Preserved',receipt['verified_jobs'],'verified jobs. Hardware validation required before restarting.')
if __name__=='__main__':recover(sys.argv[1])
