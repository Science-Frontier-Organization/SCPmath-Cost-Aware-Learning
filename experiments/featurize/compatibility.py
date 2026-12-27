"""Confirm the remote software sees frozen, unchanged protocols before selection."""
from common import BASE,atomic,read,digest,require,now,stamp
from frun import SCR,W,R,D,lease,STOP
from verify import protocols,inventory
import sys,time,platform,os,subprocess
from pathlib import Path
def main():
    p=R/'compatibility.json'
    if p.exists():return
    while not list((R/'staged').glob('*.json')):
        if STOP.exists() or lease()<100:return
        time.sleep(2)
    require(not (W/'frontier/results/causal/initial_test2.npy').exists(),'test2 already initialized')
    facts=dict(utc=now(),system=platform.platform(),image=platform.freedesktop_os_release().get('PRETTY_NAME'),
        packages=read(D/'parity.json')['env'],affinity=sorted(os.sched_getaffinity(0)),
        threads_per_fit=1,allocation_cap=14,
        cpu=next(s.split(':',1)[1].strip() for s in Path('/proc/cpuinfo').read_text().splitlines() if s.startswith('model name')),
        capacity=subprocess.check_output(['df','-hT',str(SCR),str(BASE),'/dev/shm'],text=True),
        memory=Path('/proc/meminfo').read_text().splitlines()[0],
        cgroup={key:Path('/sys/fs/cgroup',key).read_text().strip() for key in ('cpu.max','memory.max') if Path('/sys/fs/cgroup',key).is_file()},
        torch_flags=read(D/'parity.json')['flags'],parity=digest(D/'parity.json'))
    facts.update(inventory=inventory(W,full=True),protocol=protocols(W))
    facts['finish']=now()
    atomic(p,facts)
    print('verified',facts['inventory'],facts['protocol'],flush=True)
if __name__=='__main__':main()
