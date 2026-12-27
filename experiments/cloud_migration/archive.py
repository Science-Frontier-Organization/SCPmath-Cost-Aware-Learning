"""Local ZIP64 packaging. Verify each member by streaming SHA-256 and CRC. Never extract unsafely."""
import argparse,hashlib,json,os,stat,sys,zipfile,shutil
from pathlib import Path,PurePosixPath
from common import (BASE,require,safe,visible_paths,atomic,read,digest,encode,stamp,manifest,tagpath,check_map)
INDEX='SHA256SUMS.json'
def clean(name):
    p=PurePosixPath(name)
    require(not p.is_absolute() and p.parts and p.as_posix()==name and '..' not in p.parts
            and ':' not in name and '\\' not in name and '\x00' not in name,'invalid member')
    return name
def stream_member(z,name,path,compress=False):
    name=clean(name)
    info=zipfile.ZipInfo(name,date_time=(2026,12,26,0,0,0))
    info.external_attr=(stat.S_IFREG|(0o755 if name.endswith('.sh') else 0o644))<<16
    info.create_system=3
    info.compress_type=zipfile.ZIP_DEFLATED if compress else zipfile.ZIP_STORED
    h=hashlib.sha256()
    n=0
    with z.open(info,'w',force_zip64=True) as dest:
        if isinstance(path,bytes):
            dest.write(path);n=len(path);h.update(path)
        else:
            require(path.is_file() and not path.is_symlink(),'refuse non-regular file')
            stat0=path.stat()
            with path.open('rb') as f:
                while b:=f.read(2**20):
                    dest.write(b);h.update(b);n+=len(b)
            require(n==stat0.st_size and path.stat().st_mtime_ns==stat0.st_mtime_ns,'input changed during archive')
    return [n,h.hexdigest()]
def write_zip(target,items,expected=None,prefix=''):
    expected=expected or {}
    target.parent.mkdir(exist_ok=True,parents=True)
    tmp=target.with_name(target.name+'.partial.'+stamp())
    require(not target.exists(),'existing archive protected')
    records={}
    with zipfile.ZipFile(tmp,'x',allowZip64=True) as z:
        for key,path in sorted(items.items()):
            require(key!=INDEX,'reserved filename')
            compress=key.endswith(('.py','.csv','.md','.sh','.txt','.svg','.json','.log','.jsonl','.html'))
            v=stream_member(z,prefix+key,path,compress)
            if key in expected:require(expected[key]==v,'source checksum mismatch '+key)
            records[key]=v
        require(not set(expected)-set(records),'missing required input')
        stream_member(z,prefix+INDEX,encode(records),True)
    result=verify_zip(tmp,prefix)
    require(result==records,'ZIP integrity mismatch')
    if os.name=='nt':os.rename(tmp,target)
    else:os.link(tmp,target);tmp.unlink()
    return records
def verify_zip(path,prefix=''):
    with zipfile.ZipFile(path) as z:
        names=z.namelist()
        require(len(names)==len(set(names)) and all(x.startswith(prefix) for x in names),'duplicate or misplaced member')
        records=json.loads(z.read(prefix+INDEX))
        require(set(names)=={prefix+k for k in records}|{prefix+INDEX},'ZIP index changed')
        for key,(size,checksum) in records.items():
            name=clean(prefix+key)
            info=z.getinfo(name)
            require(stat.S_ISREG(info.external_attr>>16) and info.file_size==size,'invalid member '+key)
            h=hashlib.sha256()
            with z.open(info) as f:
                while b:=f.read(2**20):h.update(b)
            require(h.hexdigest()==checksum,'bad ZIP hash '+key)
    return records
def checksum_file(z):
    return z.with_name(z.name+'.sha256')
def seal(z):
    text=(digest(z)+'  '+z.name+'\n').encode('ascii')
    path=checksum_file(z)
    if path.exists():require(path.read_bytes()==text,'changed ZIP')
    else:atomic(path,text)
    return text.decode().split()[0]
def verify_archive(z,prefix=''):
    h=checksum_file(z).read_text(encoding='ascii').strip().split()
    require(len(h)==2 and h[1]==z.name and h[0]==digest(z),'archive digest mismatch')
    return verify_zip(z,prefix)
def result_path(run):return BASE/'exports'/run.name/'results.zip'
def verify_results(z,tag):
    items=verify_archive(z)
    with zipfile.ZipFile(z) as a:
        def inside(k):return json.loads(a.read(k))
        from pipeline import PHASES
        end=inside('complete.json')
        require(end['tag']==tag and end['all_complete'] and end['verified_fits']==1453,'wrong result run')
        require(set(end['phases'])==set(PHASES),'incomplete stages')
        for k,h in [('identity.json',end['inputs']),('parity.json',end['parity']),('platforms.csv',end['platforms'])]:
            require(items[k][1]==h,'invalid receipt '+k)
        require(inside('parity.json')['passed'],'missing parity')
        for name,h in end['phases'].items():
            p='stages/'+name+'.json'
            require(items[p][1]==h,'stage receipt drift')
            for k,v in inside(p)['outputs'].items():
                require(items['workspace/'+k]==v,'archived output mismatch')
        require(sum(k.startswith('fits/') and k.endswith('.npz.json') for k in items)==1453,'missing fit provenance')
        require(inside('identity.json')['inputs']['project_manifest.json']==digest(BASE/'project_manifest.json'),
                'unrelated input manifest')
    return end
def archive(run):
    from ledger import finish
    finish(run)
    z=result_path(run)
    if not z.exists():
        known=manifest()
        paths={}
        for p in visible_paths(run):
            k=p.relative_to(run).as_posix()
            if k.startswith('workspace/') and k[len('workspace/'):] in known:continue
            if k in ('driver.lock','lease.json','uploaded.json','active.json','STOP'):continue
            paths[k]=p
        paths['input/project_manifest.json']=BASE/'project_manifest.json'
        paths['input/completed_tasks.json']=BASE/'completed_tasks.json'
        paths['input/pending_tasks.json']=BASE/'pending_tasks.json'
        for k in read(run/'identity.json')['inputs']:
            paths['input/'+k]=safe(BASE,k)
        if (BASE/'environment.freeze.txt').is_file():paths['input/environment.freeze.txt']=BASE/'environment.freeze.txt'
        write_zip(z,paths)
    h=seal(z)
    end=verify_results(z,run.name)
    require(read(run/'complete.json')==end,'stale archive')
    print('Verified',z,h,flush=True)
    return z
def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('zip',type=Path)
    a.add_argument('--release',action='store_true')
    a.add_argument('--results-tag')
    o=a.parse_args()
    if o.results_tag:verify_results(o.zip,o.results_tag)
    else:print(len(verify_archive(o.zip,'cloud_migration/' if o.release else '')),'verified entries')
if __name__=='__main__':main()
