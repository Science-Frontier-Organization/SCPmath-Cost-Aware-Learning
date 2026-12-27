"""Windows run snapshots only, no process or data modifications. Usage: python resources.py <label>."""
from pathlib import Path
from datetime import datetime,timezone
import ctypes as ct
import shutil, time, os, sys
import json,statistics
ROOT=Path(__file__).resolve().parent
JOBS={'lm/tune':702,'lm/confirm':312,'causal/tune':1584,'causal/effects/tune':288,
      'causal/marginal/tune':288,'calibration/develop':42,'calibration/confirm':126,'lm/time':52,
      'causal/time':156,'causal/effects/time':24,'causal/marginal/time':24,
      'causal/confirm':312,'causal/effects/confirm':48,'causal/marginal/confirm':48}
def cpu():
    k=[ct.c_ulonglong() for j in range(3)]
    assert ct.windll.kernel32.GetSystemTimes(*(ct.byref(x) for x in k))
    return [x.value/1.e7 for x in k]
def snapshot(n=5):
    import winreg
    with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,r'HARDWARE\DESCRIPTION\System\CentralProcessor\0') as key:
        name=winreg.QueryValueEx(key,'ProcessorNameString')[0].strip()
    t0=cpu()
    usage=[]
    for j in range(n):
        time.sleep(1.)
        t1=cpu()
        idle,k,u=(b-a for a,b in zip(t0,t1))
        usage.append(100*(1-idle/(k+u)))
        t0=t1
    v=(ct.c_ulonglong*8)()
    v[0]=64
    assert ct.windll.kernel32.GlobalMemoryStatusEx(ct.byref(v))
    jobs={}
    for key,expect in JOBS.items():
        sub=ROOT/'results'/key
        tt=sorted(p.stat().st_mtime for p in sub.glob('*.npz') if p.name!='ranks.npz')
        if tt:
            last=tt[-64:]
            rate=(len(last)-1)*60/max(1.,last[-1]-last[0])
            jobs[key]=dict(total=expect,count=len(tt),last_utc=datetime.fromtimestamp(tt[-1],timezone.utc).isoformat(),
                           last_64_per_min=rate,failures=len(list(sub.glob('failed-*.txt'))))
    info=dict(local_time=datetime.now().astimezone().isoformat(),utc_time=datetime.now(timezone.utc).isoformat(),
              cpu=name,logical=os.cpu_count(),system_busy_pct=usage,mean_pct=statistics.mean(usage),
              memory_GiB=v[1]/2**30,available_GiB=v[2]/2**30,commit_limit_GiB=v[3]/2**30,
              available_commit_GiB=v[4]/2**30,free_disk_GiB=shutil.disk_usage(ROOT).free/2**30,jobs=jobs)
    return info
if __name__=='__main__':
    lab=sys.argv[1];assert lab.replace('-','').isalnum()
    info=snapshot()
    out=ROOT/'audit'/'progress'
    out.mkdir(exist_ok=True,parents=True)
    with (out/(lab+'.json')).open('x',encoding='utf8') as f:json.dump(info,f,indent=2)
    for k,r in info.items():
        if k=='jobs':
            for key,item in r.items():print(key,item['count'],item['total'],item['failures'])
        else:print(k,r)
