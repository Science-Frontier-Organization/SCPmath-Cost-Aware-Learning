"""Package only the study input. The old project and all authentication material are excluded."""
from archive import *
import zipfile
from selfcheck import run
def main():
    err=run()
    names=['archive.py','benchmark.py','books.py','chain_core.py','cloud.sh','design.py','driver.py',
       'gradients.py','guard.py','model.py','selfcheck.py','stream.py','PROTOCOL.md','SCHEDULING.md','SOURCES.md']
    import books
    rows=books.load()
    assert len(rows)==7 and len(set(row['raw'] for row in rows))==7
    names+=['books/manifest.json']+['books/'+r['path'] for r in rows]
    for k in names:
        if k.endswith('.py'):compile((SRC/k).read_bytes(),k,'exec')
    f=SRC/'frozen.json'
    summary=dict(files={k:hfile(SRC/k) for k in sorted(names)},algebra_max_difference=err)
    if f.is_file():assert parse(f)['files']==summary['files']
    else:atom(f,dict(utc=utc(),**summary))
    protocol=check_code()
    name=SRC.parent/'featurize/outbox/ctx01.zip'
    if not name.exists():
        with zipfile.ZipFile(name,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=5) as z:
            for n in ['frozen.json',*names]:z.write(SRC/n,'ctx01/'+n)
    with zipfile.ZipFile(name) as z:
        assert z.testzip() is None
        assert set(z.namelist())=={'ctx01/'+n for n in ['frozen.json',*names]}
        for n in ['frozen.json',*names]:assert sha(z.read('ctx01/'+n))==hfile(SRC/n)
    atom(name.with_suffix('.sha'),hfile(name).encode())
    print(protocol,name.stat().st_size)
if __name__=='__main__':main()
