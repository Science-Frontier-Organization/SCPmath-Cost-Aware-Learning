"""SSH stdout is a framed binary feed. Only complete immutable study records are eligible."""
from archive import *
def serve():
    expected=json.loads(sys.stdin.readline())
    checked=set()
    last_audit=time.monotonic()
    try:os.sched_setaffinity(0,{min(os.sched_getaffinity(0))});os.nice(12)
    except OSError:pass
    out=sys.stdout.buffer
    while True:
        for k,p in files():
            if k in checked:continue
            raw=p.read_bytes()
            h=sha(raw)
            if expected.get(k)!=h:
                out.write(code(dict(k=k,n=len(raw),h=h,mtime=p.stat().st_mtime))+b'\n')
                out.write(raw);out.flush()
            checked.add(k)
        if time.monotonic()-last_audit>=780:
            out.write(code(dict(audit=inventory(),utc=utc()))+b'\n');out.flush()
            last_audit=time.monotonic()
        out.write(code(dict(beat=utc(),seen=len(checked)))+b'\n');out.flush()
        time.sleep(1.2)
if __name__=='__main__':serve()
