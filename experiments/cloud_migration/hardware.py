"""Offline hardware inspection and local telemetry. No billing or cloud API calls."""
import argparse,csv,io,os,platform,shutil,subprocess,time,json,sys,math
from pathlib import Path
from common import BASE,append,now,require,package_versions
FIELDS='index,uuid,name,driver_version,memory.total,memory.free,utilization.gpu,power.draw,temperature.gpu'
def smi():
    if not shutil.which('nvidia-smi'):return []
    try:
        r=subprocess.run(['nvidia-smi','--query-gpu='+FIELDS,'--format=csv,noheader,nounits'],
                         check=True,capture_output=True,text=True,timeout=10)
        return [dict(zip(FIELDS.split(','),x)) for x in csv.reader(io.StringIO(r.stdout),skipinitialspace=True)]
    except (OSError,subprocess.SubprocessError) as e:return [{'error':str(e)}]
def txt(p):
    try:return Path(p).read_text(encoding='utf8').strip()
    except OSError:return ''
def memory():
    m={}
    for s in txt('/proc/meminfo').splitlines():
        k,v=s.split(':',1)
        if k in ('MemTotal','MemAvailable'):m[k+'_MiB']=int(v.strip().split()[0])//1024
    lim=txt('/sys/fs/cgroup/memory.max');cur=txt('/sys/fs/cgroup/memory.current')
    if lim.isdecimal() and cur.isdecimal():
        m['cgroup_limit_MiB']=int(lim)//2**20
        m['cgroup_free_MiB']=(int(lim)-int(cur))//2**20
    return m
def cpu():
    s=txt('/proc/cpuinfo')
    name=next((x.split(':',1)[1].strip() for x in s.splitlines() if x.startswith('model name')),platform.processor())
    count=os.cpu_count() or 1
    allowed=len(os.sched_getaffinity(0)) if hasattr(os,'sched_getaffinity') else count
    q=txt('/sys/fs/cgroup/cpu.max').split()
    if len(q)==2 and q[0].isdigit():allowed=min(allowed,int(q[0])/int(q[1]))
    return {'name':name,'logical':count,'available':allowed}
def status():
    stat=txt('/proc/stat').splitlines()
    return dict(utc=now(),gpu=smi(),memory=memory(),disk_free_GiB=round(shutil.disk_usage(BASE).free/2**30,2),
                load_1m=os.getloadavg()[0] if hasattr(os,'getloadavg') else None,
                cpu_ticks=([int(x) for x in stat[0].split()[1:9]] if stat else []))
def inventory():
    import torch
    avail=torch.cuda.is_available()
    devices=[]
    for k in range(torch.cuda.device_count() if avail else 0):
        p=torch.cuda.get_device_properties(k)
        devices.append(dict(index=k,uuid=str(getattr(p,'uuid','unknown')),model=p.name,
            total_MiB=p.total_memory//2**20,capability=[p.major,p.minor],sms=p.multi_processor_count))
    return dict(utc=now(),os=platform.platform(),cpu=cpu(),python=sys.version,versions=package_versions(),
                torch_cuda=torch.version.cuda,cudnn=torch.backends.cudnn.version(),visible_devices=devices,
                arch= torch.cuda.get_arch_list() if avail else [],status=status(),
                math_libraries=torch.__config__.show(),tf32_env=os.environ.get('NVIDIA_TF32_OVERRIDE'))
def signature(info):
    return {k:info[k] for k in ('os','cpu','python','versions','torch_cuda','cudnn','visible_devices','arch','math_libraries')} | {
             'drivers':sorted(set(g.get('driver_version','unavailable') for g in info['status']['gpu']))}
def check_capacity(info,backend,slots):
    devs=info['visible_devices'] if backend=='cuda' else []
    require(backend=='cpu' or devs,'CUDA unavailable')
    n=max(len(devs),1)*slots
    require(1<=slots<=16,'--slots range is 1 to 16')
    require(n<=info['cpu']['available'],'allow at least one host vCPU per worker')
    m=info['status']['memory']
    require(min(m.get('MemAvailable_MiB',0),m.get('cgroup_free_MiB',10**9))>=max(4096,2048*n+1024),
            'insufficient host memory headroom')
    require(info['status']['disk_free_GiB']>=10,'leave 10 GiB for the run and receipts')
    for v in devs:
        require(v['total_MiB']>=3072*slots,'reduce slots to leave device memory headroom')
        # Require a compatible CUDA binary for this capability. Do not assume an old GPU is supported.
        major,minor=v['capability']
        supported=[int(code[3:]) for code in info['arch'] if code.startswith('sm_') and code[3:].isdigit()]
        require(any(n//10==major and n%10<=minor for n in supported),
                'No compatible CUDA kernel in the pinned torch wheel. Stop and review the machine choice.')
def monitor(out,price,started,previous=0,interval=60):
    require(math.isfinite(price) and price>=0 and interval>=10,'invalid price or interval')
    old=None
    while True:
        d=status()
        cpu_ticks=d['cpu_ticks']
        if old and cpu_ticks and sum(cpu_ticks)>sum(old):
            d['busy_pct']=100*(1-(sum(cpu_ticks[3:5])-sum(old[3:5]))/(sum(cpu_ticks)-sum(old)))
        old=cpu_ticks
        d['active_driver_s']=round(time.monotonic()-started+previous,2)
        d['estimate_instance_usd']=round(d['active_driver_s']*price/3600,6) if price else None
        append(out,d)
        time.sleep(interval)
def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('--monitor',type=Path)
    a.add_argument('--usd-hour',type=float,default=0)
    a.add_argument('--interval',type=int,default=60)
    o=a.parse_args()
    if o.monitor:monitor(o.monitor,o.usd_hour,time.monotonic(),interval=o.interval)
    else:print(json.dumps(inventory(),ensure_ascii=False,indent=2))
if __name__=='__main__':main()
