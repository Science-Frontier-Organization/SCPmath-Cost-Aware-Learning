"""Final local verification and portable write-once ZIP. Independent of network and GPU."""
from archive import *
import collections,zipfile,xml.etree.ElementTree as ET
def receipt_audit():
    s=parse(OUT/'sealed.json')
    index=inventory()
    assert check_code()==s['protocol']
    assert {k:v for k,v in index.items() if k!='sealed.json'}==s['files']
    lines=[json.loads(r) for r in (SRC/'transfers.jsonl').read_text(encoding='utf-8').splitlines() if r]
    sent={t['k']:[t['n'],t['h']] for t in lines if 'k' in t}
    assert sent==index
    events=[]
    for i,r in enumerate(lines):
        if r.get('bad') or r.get('error'):
            fixed=[]
            for k in r.get('bad',[]):
                ok=next((t['local'] for t in lines[i:] if t.get('k')==k and t['h']==index[k][1]),None)
                fixed.append({'name':k,'next_copy':ok,'final':hfile(OUT/k)})
            events.append({'event':r,'resolved':fixed})
    assert not (SRC/'conflicts').exists()
    print('Checked',len(index),'files',len(events),'transport events',flush=True)
    return dict(files=len(index),bytes=sum(n for n,h in index.values()),seal=sha((OUT/'sealed.json').read_bytes()),
             active_delivery_errors=0,history=events,copies=len([t for t in lines if 'k' in t]),
             matching=len(sent),audit_runs=sum('audited' in t for t in lines))
def check(zname):
    with zipfile.ZipFile(zname) as z:
        table=json.loads(z.read('SHA256.json'))
        assert len(z.namelist())==len(table)+1 and set(z.namelist())==set(table)|{'SHA256.json'}
        for k,(n,h) in table.items():
            with z.open(k) as f:
                assert n==z.getinfo(k).file_size and hashlib.file_digest(f,'sha256').hexdigest()==h,k
        seal=json.loads(z.read('context_length_scaling/results/sealed.json'))
        assert seal['protocol']==table['context_length_scaling/frozen.json'][1]
        for k,q in seal['files'].items():assert table['context_length_scaling/results/'+k]==q
        print('Checked ZIP',len(table),'files',flush=True)
def build():
    a=receipt_audit()
    dest=SRC/'analysis'
    assert a==parse(dest/'receipt_audit.json')
    assert (SRC/'findings'/'TABLES.md').is_file()
    for p in (SRC/'findings').glob('*.svg'):ET.parse(p)
    assert (SRC/'REPORT.md').stat().st_size>450
    out=SRC.parent/'Context-Length-Scaling.zip'
    assert not out.exists()
    top=[p for p in SRC.iterdir() if p.is_file() and (p.suffix in ('.md','.py','.sh') or p.name in ('frozen.json','transfers.jsonl'))]
    for d in ('books','results','analysis','findings','core_512_4096'):
        top.extend(p for k,p in files(SRC/d))
    index={}
    temp=out.with_suffix('.building')
    with zipfile.ZipFile(temp,'x',compression=zipfile.ZIP_STORED,allowZip64=True) as z:
        for p in sorted(top):
            assert p.resolve()==p and p.is_relative_to(SRC)
            key=p.relative_to(SRC.parent).as_posix()
            index[key]=[p.stat().st_size,hfile(p)]
            z.write(p,key)
        z.writestr('SHA256.json',code(index))
    check(temp)
    temp.rename(out)
    h=hfile(out)
    atom(out.with_suffix('.zip.sha256'),(h+'  '+out.name+'\n').encode('ascii'))
    print(out,out.stat().st_size,h,flush=True)
if __name__=='__main__':
    if not __debug__:raise RuntimeError('requires asserts')
    if sys.argv[1:]==['pack']:build()
    elif sys.argv[1:]==['local']:atom(SRC/'analysis'/'receipt_audit.json',receipt_audit())
    elif sys.argv[1:2]==['verify']:check(Path(sys.argv[2]))
    else:raise SystemExit('verify archive.zip | pack | local')
