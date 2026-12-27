"""Create a transport copy for this study. No deployment, network calls or key material."""
import json,hashlib,os,zipfile,sys,datetime as dt
from pathlib import Path
from common import require,atomic,stamp,digest,read,check_one
B=Path(__file__).resolve().parent
SRC=B.parent/'cloud_migration'
def archive(out):
    audit=read(out/'verification.json')
    require(audit['mode']=='final' and not audit['open'],'only after terminal verification')
    a=read(out/'archive.json')
    delta=B/'outbox'/a['name']
    check_one(delta,[a['size'],a['sha256']])
    target=B/('Featurize-'+stamp()+'.zip')
    files={}
    def add(p):
        require(p.is_file() and not p.is_symlink(),p.name)
        rel=p.relative_to(B.parent).as_posix()
        files[rel]=p
    for name in ['README.md','RUNTIME.md']:add(B/name)
    for p in sorted(B.glob('*.py')):add(p)
    for g in ['p00','p01','p02','p03','p04',delta.stem]:
        for ext in ('.zip','.sha'):add(B/'outbox'/(g+ext))
    for p in sorted(out.iterdir()):
        if p.is_file() and not p.name.startswith('.'):add(p)
    for name in ['pending_tasks.json','completed_tasks.json','project_manifest.json','local_audit/lm_fixed4096.csv',
                 'local_audit/exit.json','local_audit/cpu_first_steps.json','local_audit/windows_rates.json',
                 'local_audit/source_environment.json','local_audit/causal_existing.csv',
                 'cloud_migration_full.zip.sha256','environment.sh','audit_rates.py','verify.py','cuda_adapter.py','parity.py','pipeline.py','requirements.txt']:
        add(SRC/name)
    for name in ['README.md','docs/38_严格性审查.md','docs/39_独立成文与优先权.md','docs/40_合成与真实梯度对照.md','docs/stage.svg']:
        add(B.parent/'frontier'/name)
    # Record material is already contained exactly once in the recovery ZIP.
    temp=target.with_suffix('.building')
    checks={}
    with zipfile.ZipFile(temp,'x',compression=zipfile.ZIP_STORED,allowZip64=True) as z:
        for k,p in sorted(files.items()):
            h=digest(p)
            if k.endswith('.zip'):require(p.with_suffix('.sha').read_text().strip()==h,'zip fingerprint '+k)
            checks[k]=[p.stat().st_size,h]
            z.write(p,k)
        z.writestr('SHA256.json',json.dumps(checks,ensure_ascii=False,sort_keys=True,indent=1))
    with zipfile.ZipFile(temp) as z:
        require(len(z.namelist())==len(checks)+1,'duplicate')
        for name,(size,h) in json.loads(z.read('SHA256.json')).items():
            with z.open(name) as f:
                require(z.getinfo(name).file_size==size and hashlib.file_digest(f,'sha256').hexdigest()==h,name)
    temp.rename(target)
    h=digest(target)
    atomic(target.with_suffix('.zip.sha256'),(h+'  '+target.name+'\n').encode('utf8'))
    print('Verified',len(checks),'files',target.name,target.stat().st_size,h,flush=True)
    return target
if __name__=='__main__':archive(Path(sys.argv[1]).resolve())
