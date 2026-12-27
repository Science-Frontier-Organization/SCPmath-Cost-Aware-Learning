"""Read-only release gate for the separate Featurize study."""
import os,sys,subprocess,time,shutil
from archive import SRC,OUT,parse,hfile,atom,utc,check,Path
TIMED=('time64','time512','timecal','catalog_tune','catalog_pairs','prior_tune','prior_pairs')
def original(strict=False):
    base=SRC.parent
    old=base/'record'
    cutoff=(base/'deadline').read_text().strip()
    assert cutoff==os.environ['CTX_LIMIT']
    p=old/'phases'
    header=parse(old/'cpu_time_platform.json')
    assert header['threads']==1
    gate=hfile(old/'check1/parity.json')
    evidence={}
    for tag in TIMED:
        f=p/(tag+'.json')
        r=parse(f)
        assert r['phase']==tag and r['gate']==gate and r['hardware']==header and r['device']=='cpu'
        assert len(r['files'])>0
        if tag in ('time64','time512'):assert len(r['files'])=={'time64':52,'time512':204}[tag]
        if tag=='catalog_pairs':assert sum(k.endswith('/census.npz') for k in r['files'])==1
        evidence[tag]=dict(sha=hfile(f),closed=r['utc'],n=len(r['files']))
    for d in Path('/proc').iterdir():
        if not d.name.isdigit():continue
        try:
            if d.stat().st_uid!=os.getuid():continue
            args=(d/'cmdline').read_bytes().split(b'\x00')
        except (FileNotFoundError,ProcessLookupError,PermissionError):continue
        if any(s.endswith(b'fpost.py') for s in args):
            assert not strict and not any(k.encode() in args for k in TIMED),'timing worker remains'
    if strict:
        assert (old/'post.done').is_file()
        assert all((p/(ph+'.json')).is_file() for ph in parse(old/'post.done')['phases'])
        file=sorted((old/'seals').glob('*.json'))[-1]
        seal=parse(file)
        assert 'post.done' in seal['files'] and not seal['conflicts'] and not seal['archived_extra']
        evidence['seal']=dict(name=file.name,h=hfile(file))
    return evidence
def gpu():
    fields='name,driver_version,memory.total,memory.free,utilization.gpu,temperature.gpu,power.draw'
    return subprocess.check_output(['nvidia-smi','--query-gpu='+fields,'--format=csv,noheader,nounits'],text=True).strip()
def ready(strict):
    check()
    if os.environ.get('CTX_STANDALONE')=='yes':
        assert not (SRC.parent/'record').exists(),'do not bypass the live host gate'
        prior='standalone replication'
    else:prior=original(strict)
    before=gpu()
    from benchmark import resources
    total,free,ram=resources()
    assert free>total*.85 and ram>10*2**30
    assert shutil.disk_usage(OUT).free>6*2**30
    assert not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip()
    return dict(prior=prior,utc=utc(),gpu=before,strict=strict,mem=[total,free,ram],
       cpus=sorted(os.sched_getaffinity(0)),soft_limit=os.environ['CTX_LIMIT'])
