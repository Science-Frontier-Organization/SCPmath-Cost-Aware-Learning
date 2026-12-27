"""Push immutable outputs over one SSH stdout stream; no listening port."""
from pathlib import Path
import hashlib,json,sys,time,os
root=Path(__file__).resolve().parent
seen={}
sent=0
def line(msg):
    print(json.dumps(msg,separators=(',',':')),flush=True)
known=json.loads(sys.stdin.readline())
last_audit=last_beat=last_ack=0
while True:
    now=time.monotonic()
    audit=now-last_audit>880
    if audit:last_audit=now
    names={}
    base=root/'record'
    for p in sorted(base.rglob('*')):
        if p.is_symlink() or not p.is_file() or p.name.startswith('.') or p.suffix in ('.part','.lock','.tmp','.ready'):continue
        k=p.relative_to(root).as_posix()
        st=p.stat()
        mark=(st.st_size,st.st_mtime_ns)
        if not audit and k in seen and seen[k][:2]==mark:
            names[k]=seen[k][2]
            continue
        if st.st_size>1024**3:raise ValueError(k)
        data=p.read_bytes()
        if len(data)!=st.st_size:continue
        h=hashlib.sha256(data).hexdigest()
        names[k]=h
        seen[k]=(*mark,h)
        if known.get(k)==h:continue
        line(dict(file=k,n=len(data),sha=h))
        sys.stdout.buffer.write(data);sys.stdout.buffer.flush()
        sent+=1;known[k]=h
    if audit:line(dict(audit=names,ts=time.time()))
    if now-last_beat>10:
        line(dict(beat=time.time(),files=len(names),sent=sent))
        last_beat=now
    time.sleep(1.5)
