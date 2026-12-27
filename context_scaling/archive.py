"""Append-only, restartable result bundles. A committed job is never run again."""
import os,sys,time,io,json,hashlib,tempfile,re,datetime as dt,shutil
from pathlib import Path
SRC=Path(__file__).resolve().parent
OUT=Path(os.environ.get('CTX_OUT',SRC/'results')).resolve()
BACK=Path(os.environ.get('CTX_BACKUP',SRC/'stable')).resolve()
def utc():return dt.datetime.now(dt.timezone.utc).isoformat()
def hfile(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def sha(raw):return hashlib.sha256(raw).hexdigest()
def parse(path):return json.loads(Path(path).read_bytes())
def code(obj):
    def cv(v):return v.tolist() if hasattr(v,'tolist') else str(v)
    return json.dumps(obj,sort_keys=True,ensure_ascii=False,separators=(',',':'),allow_nan=False,default=cv).encode()
def atom(path,data):
    path=Path(path);path.parent.mkdir(exist_ok=True,parents=True)
    if not isinstance(data,bytes):data=code(data)
    if path.exists():
        if hfile(path)!=sha(data):raise FileExistsError(path)
        return
    with tempfile.NamedTemporaryFile(dir=path.parent,prefix='.partial-',delete=False) as f:
        tmp=Path(f.name)
        f.write(data);f.flush();os.fsync(f.fileno())
    try:
        if os.name=='nt':os.rename(tmp,path)
        else:os.link(tmp,path)
    finally:tmp.unlink(missing_ok=True)
    if os.name=='posix':
        fd=os.open(path.parent,os.O_RDONLY)
        try:os.fsync(fd)
        finally:os.close(fd)
def key(job):
    name='/'.join([str(job[0]),str(job[1]),str(job[2]),'-'.join(map(str,job[3:]))])
    assert re.fullmatch('[0-9a-z/-]+',name)
    return name
def path(job):return OUT/'fits'/(key(job)+'.npz')
def commit(job,record,arrays):
    import numpy as np
    assert list(job)==list(record['job'])
    buf=io.BytesIO()
    np.savez(buf,meta=np.frombuffer(code(record),'u1'),**arrays)
    f=path(job)
    atom(f,buf.getvalue())
    receipt(f,job)
def meta(f):
    import numpy as np
    with np.load(f,allow_pickle=False) as z:return json.loads(z['meta'].tobytes())
def receipt(f,job):
    import numpy as np
    rec=f.with_suffix('.json')
    if not rec.exists():
        with np.load(f,allow_pickle=False) as z:
            r=json.loads(z['meta'].tobytes())
            assert r['job']==list(job) and all(np.isfinite(z[k]).all() for k in z.files)
        atom(rec,dict(job=job,n=f.stat().st_size,h=hfile(f),utc=utc(),lock=r['lock'],protocol=r['protocol']))
    q=parse(rec)
    assert q['job']==list(job) and q['n']==f.stat().st_size and q['h']==hfile(f)
    return q
def done(job,lock,protocol):
    f=path(job)
    if f.is_file():
        q=receipt(f,job)
        assert q['lock']==lock and q['protocol']==protocol
        return True
    assert not f.with_suffix('.json').exists()
    return False
def files(parent=OUT):
    for root,dirs,names in os.walk(parent):
        dirs[:]=[d for d in dirs if not d.startswith('.')]
        for n in names:
            if n.startswith('.') or n.endswith(('.part','.tmp','.lock','.log')):continue
            p=Path(root)/n
            assert not p.is_symlink() and p.resolve().is_relative_to(parent)
            yield p.relative_to(parent).as_posix(),p
def inventory(root=OUT):return {k:[p.stat().st_size,hfile(p)] for k,p in sorted(files(root))}
def restore_existing():
    if BACK==OUT:return
    for k,p in files(BACK):
        q=OUT/k
        if q.exists():assert hfile(p)==hfile(q)
        else:atom(q,p.read_bytes())
def mirror(stop):
    if BACK==OUT:return
    done=set()
    while True:
        finish=stop.is_set()
        for k,p in files():
            if k in done:continue
            q=BACK/k
            atom(q,p.read_bytes())
            assert hfile(q)==hfile(p)
            done.add(k)
        if finish:break
        stop.wait(2)
    assert inventory()==inventory(BACK)
def left():
    return dt.datetime.fromisoformat(os.environ['CTX_LIMIT']).timestamp()-time.time()
def check(n=600):
    if (SRC/'PAUSE').exists() or left()<n:raise SystemExit(75)
def pin(index):
    allowed=sorted(os.sched_getaffinity(0))
    cores=[int(s) for s in os.environ.get('CTX_CORES',','.join(map(str,allowed[-8:]))).split(',')]
    assert set(cores)<=set(allowed)
    os.sched_setaffinity(0,{cores[index%len(cores)]})
def check_code():
    m=SRC/'frozen.json'
    if not __debug__:raise RuntimeError('run with assertions enabled')
    for k,h in parse(m)['files'].items():assert hfile(SRC/k)==h,k
    return hfile(m)
