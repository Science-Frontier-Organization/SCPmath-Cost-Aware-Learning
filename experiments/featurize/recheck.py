"""Read-only protocol and numerical check on replacement hardware. Never re-fit a completed task."""
import sys
from pathlib import Path
from common import read,require,digest,BASE,stamp,now,atomic
import fprobe
from frun import R,SCR,W,D,lease
from verify import inventory
def main():
    require(lease()>150,'too close to the authorized deadline')
    old=read(D/'parity.json')
    require(old['passed'] and all(q['passed'] for q in old['checks']),'invalid original gate')
    require(fprobe.env()==old['env'],'environment changed; keep hardware cohorts apart and review before resuming')
    for k,h in old['sources'].items():require(digest(BASE/k)==h,'source mismatch '+k)
    inventory(W,full=True)
    out=R/'rechecks'/stamp()
    out.mkdir(parents=True)
    fprobe.D=out
    fprobe.gate()
    new=read(out/'parity.json')
    require(new['sources']==old['sources'] and new['env']==old['env'] and new['flags']==old['flags']
        and new['limits']==old['limits'] and len(new['checks'])==len(old['checks']),'different numerical checks')
    atomic(out/'passed.json',dict(utc=now(),original=digest(D/'parity.json'),on_replacement=digest(out/'parity.json')))
    print('Replacement hardware passed. Timing platform identity remains separately pinned.')
if __name__=='__main__':main()
