"""Read-only transport verification. No cloud, training, extraction or state writes."""
from pathlib import Path
import sys,zipfile,hashlib,json,io
def verify(path):
    with zipfile.ZipFile(path) as f:
        index=json.loads(f.read('SHA256.json'))
        assert len(f.namelist())==len(index)+1 and set(f.namelist())==set(index)|{'SHA256.json'}
        for k,(n,d) in index.items():
            with f.open(k) as q:
                assert f.getinfo(k).file_size==n
                assert hashlib.file_digest(q,'sha256').hexdigest()==d,k
        audit=next(k for k in index if k.endswith('/closure.json')).rsplit('/',1)[0]+'/'
        summary=json.loads(f.read(audit+'closure.json'))
        header=json.loads(f.read(audit+'verification.json'))
        assert summary['phase_count']==40 and not header['multiple_claims'] and not header['open']
        assert json.loads(f.read(audit+'remaining.json'))['units_min_max']==[0,0]
        delta=next(k for k in index if '/delta' in k and k.endswith('.zip'))
        with f.open(delta) as buf,zipfile.ZipFile(buf) as z:
            root=next(k for k in z.namelist() if k.endswith('/index.json')).rsplit('/',1)[0]+'/'
            idx=json.loads(z.read(root+'index.json'))
            assert idx['final'] and len(z.namelist())==len(idx['files'])+1
            raw=z.read(root+'record/seals/'+header['seal'])
            assert hashlib.sha256(raw).hexdigest()==header['seal_sha']
            seal=json.loads(raw)
            for k,(n,d) in seal['files'].items():
                assert idx['files']['record/'+k]==[n,d]
            for k,(n,d) in idx['files'].items():
                with z.open(root+k) as q:
                    assert z.getinfo(root+k).file_size==n and hashlib.file_digest(q,'sha256').hexdigest()==d,k
    print('PASS',summary['phase_count'],'phases,',summary['seal_count'],'sealed files')
if __name__=='__main__':
    if not __debug__:raise RuntimeError('requires assertions')
    verify(Path(sys.argv[1]))
