"""Shared, side-effect free helpers. Explicit authorization is required for any GCE work."""
from __future__ import annotations
import hashlib, json, os, re, shutil, sys, tempfile
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

BASE=Path(__file__).resolve().parent
PROJECT=BASE/'project'
PIN={'numpy':'2.3.5','sentencepiece':'0.2.3','torch':'2.16.0'}
PIN_MANIFEST='0e28e3a34b770a52846fca0e150d64b58b956e27d969558e3c1cfd6383163934'
PINS={
 'completed_tasks.json':'4fe05d53cbac9df6b68a5a6dfb92fed5911e894bb79f45094340988b150b26d2',
 'pending_tasks.json':'7a23fb99ac3cc3884fb7307b80db5f9dfbf8424ab8260181ad9c8a4d4a728136',
 'local_audit/cpu_first_steps.json':'cee6a8694e9e60cc2ed628ac15c8092ae7907449fa4ae9a31d422046446f6117',
 'local_audit/windows_rates.json':'810ccc903d1f75db432d769443207675fd4fabbf742f837b7f7484378881d77e'}
ENV={'OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','BLIS_NUM_THREADS':'1',
     'NUMEXPR_NUM_THREADS':'1','STORY_THREADS':'1','PYTHONDONTWRITEBYTECODE':'1','PYTHONHASHSEED':'0',
     'PYTHONUTF8':'1','CUBLAS_WORKSPACE_CONFIG':':4096:8','NVIDIA_TF32_OVERRIDE':'0',
     'CUDA_DEVICE_ORDER':'PCI_BUS_ID'}
def require(ok,msg):
    if not ok:raise RuntimeError(str(msg))
def now():return datetime.now(timezone.utc).isoformat(timespec='microseconds')
def stamp():return datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
def digest(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf8'))
def encode(obj):
    return (json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False,sort_keys=True,
        default=lambda x:x.tolist() if hasattr(x,'tolist') else str(x))+'\n').encode('utf8')
def atomic(path,data,replace=False):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    if not isinstance(data,bytes):data=encode(data)
    with tempfile.NamedTemporaryFile(dir=path.parent,prefix='.partial-',delete=False) as f:
        temp=Path(f.name)
        f.write(data);f.flush();os.fsync(f.fileno())
    try:
        if replace:os.replace(temp,path)
        elif os.name=='nt':os.rename(temp,path)  # Windows rename refuses to replace a destination
        else:os.link(temp,path)
    finally:
        temp.unlink(missing_ok=True)
    if os.name=='posix':
        fd=os.open(path.parent,os.O_RDONLY)
        try:os.fsync(fd)
        finally:os.close(fd)
def append(path,row):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('a',encoding='utf8',newline='\n') as f:
        print(json.dumps(row,ensure_ascii=False,allow_nan=False,default=str),file=f,flush=True)
def safe(root,key):
    root=Path(root).resolve()
    v=PurePosixPath(str(key))
    require(v.parts and not v.is_absolute() and not any(x in ('.','..') for x in v.parts)
            and '\\' not in str(key) and ':' not in str(key) and str(v)==str(key),'bad relative path')
    p=root.joinpath(*v.parts)
    require(p.resolve()==p and p.is_relative_to(root),'refuse symlink/escape: '+str(key))
    return p
def tagpath(tag):
    require(re.fullmatch(r'[a-zA-Z0-9][a-zA-Z0-9_-]{0,47}',tag or ''),'invalid or missing --tag')
    return safe(BASE,'runs/'+tag)
def manifest():
    m=BASE/'project_manifest.json'
    require(digest(m)==PIN_MANIFEST,'project manifest changed')
    return read(m)
def check_one(p,entry):
    require(p.is_file() and not p.is_symlink() and p.stat().st_size==entry[0] and digest(p)==entry[1],
            'missing, altered or unverified: '+str(p))
def check_map(root,items):
    for key,entry in items.items():check_one(safe(root,key),entry)
def clone(dest,source=PROJECT):
    """Copy frozen data once. Never link writable experiment output into the input tree."""
    for key,entry in manifest().items():
        p=safe(dest,key)
        if p.exists():
            check_one(p,entry)
            continue
        p.parent.mkdir(parents=True,exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=p.parent,prefix='.partial-',delete=False) as tmp:
            t=Path(tmp.name)
            with safe(source,key).open('rb') as fd:shutil.copyfileobj(fd,tmp,1024*1024)
        check_one(t,entry)
        if os.name=='nt':os.rename(t,p)
        else:os.link(t,p);t.unlink()
def source_lock():
    names=['completed_tasks.json','pending_tasks.json','project_manifest.json','local_audit/cpu_first_steps.json',
           'local_audit/source_environment.json','local_audit/windows_rates.json','requirements.txt']
    names.extend(p.name for p in sorted(BASE.glob('*.py')))
    names.extend(p.name for p in sorted(BASE.glob('*.sh')))
    if (BASE/'environment.freeze.txt').is_file():names.append('environment.freeze.txt')
    return {k:digest(safe(BASE,k)) for k in names}
def set_env():
    require(__debug__ and not sys.flags.optimize,'Python -O disables protocol assertions')
    os.environ.update(ENV)
    for name in ('TORCH_ALLOW_TF32_CUBLAS_OVERRIDE','PYTHONOPTIMIZE','PYTHONPATH'):
        os.environ.pop(name,None)
def package_versions():
    from importlib.metadata import version
    return {k:version(k) for k in PIN}
def verify_versions(backend):
    require(sys.version_info[:2]==(3,12),'Use Python 3.12')
    got=package_versions()
    for k,v in PIN.items():
        require(got[k].split('+')[0]==v,f'{k} mismatch {got[k]}')
    if backend=='cuda':require(got['torch']==PIN['torch']+'+cu132','wrong CUDA wheel')
    return got
def project_path(root):
    f=root/'frontier'
    sys.path.insert(0,str(f))
    os.chdir(f)
    return f
def gce():
    """Explicit opt-in only. No access to service account metadata or external hosts."""
    require(os.environ.get('ALLOW_GCE_EXECUTION')=='YES' and sys.platform=='linux',
            'Execution is restricted to explicitly authorized Google Compute Engine Linux instances.')
    allowed={k:os.environ.get('GCE_'+k.upper()) for k in ('project','zone','instance')}
    require(all(allowed.values()),'set GCE_PROJECT, GCE_ZONE and GCE_INSTANCE')
    from urllib.request import Request,build_opener,ProxyHandler,HTTPRedirectHandler
    class Direct(HTTPRedirectHandler):
        def redirect_request(self,*a,**kw):raise RuntimeError('unexpected metadata redirect')
    opener=build_opener(ProxyHandler({}),Direct())
    def get(key):
        q=Request('http://169.254.169.254/computeMetadata/v1/'+key,headers={'Metadata-Flavor':'Google'})
        with opener.open(q,timeout=3) as r:
            require(r.headers.get('Metadata-Flavor')=='Google','invalid metadata response')
            return r.read(1024).decode().strip().split('/')[-1]
    seen=dict(project=get('project/project-id'),zone=get('instance/zone'),instance=get('instance/name'))
    require(seen==allowed,'GCE identity differs from the authorized target')
    return dict(**seen,instance_id=get('instance/id'),machine=get('instance/machine-type'))
def run_info(run):
    return read(run/'identity.json')
def checked_run(tag,active=True):
    r=tagpath(tag)
    data=run_info(r)
    if active:require(data['gce']==gce(),'cloud identity changed')
    require(data['inputs']==source_lock(),'input or runner drift, isolate and review before resume')
    return r,data
def visible_paths(path):
    for a in sorted(path.rglob('*')):
        require(not a.is_symlink(),'unexpected symlink '+str(a))
        if a.is_file() and '__pycache__' not in a.parts:yield a
def project_lockcheck(root):
    """Fast guard on copied executable code and protocol files, no access to held-out arrays."""
    for k,v in manifest().items():
        if k.endswith('.py') or ('/audit/' in k and 'protocol' in k) or '/docs/' in k:
            check_one(safe(root,k),v)
    for folder in ('frontier','gradient_test'):
        for p in (root/folder).glob('*.py'):
            require(p.relative_to(root).as_posix() in manifest_cache(),'unexpected module '+str(p))
_cache=None
def manifest_cache():
    global _cache
    if _cache is None:_cache=manifest()
    return _cache
