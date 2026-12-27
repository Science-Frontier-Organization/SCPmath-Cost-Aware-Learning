"""Offline only. Recompute statistics from saved records in a new directory."""
import os
for var in ['MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','OMP_NUM_THREADS']:os.environ[var]='1'
from archive import *
from evidence import run,write_csv
from audit import verify
from plots import create
from diagnostic import boundaries
def analyze(out,lengths,final=True):
    out.mkdir(parents=True,exist_ok=False)
    audit,pts,net,edges,grads,tests=run(lengths,out,final)
    create(out,pts,net,edges,grads)
    diag=boundaries(lengths)
    write_csv(out,'reversal.csv',diag)
    return audit,pts,net,edges,grads,tests,diag
def main():
    if not __debug__:raise RuntimeError('assertions required')
    if OUT!=SRC/'results':raise ValueError('unset CTX_OUT for archived verification')
    lengths=sorted(int(p.stem) for p in (OUT/'complete').glob('*.json'))
    assert lengths and (OUT/'sealed.json').exists()
    if sys.argv[1:]==['verify']:
        print(verify(lengths))
    elif sys.argv[1:2]==['analyze'] and len(sys.argv)==3:
        q=analyze(Path(sys.argv[2]).resolve(),lengths)
        from report import write
        write(Path(sys.argv[2]).resolve(),q)
        from overview import chart
        chart(Path(sys.argv[2]).resolve())
        print('PASS',q[0]['jobs'],'jobs')
    else:raise SystemExit('verify | analyze NEW_DIRECTORY')
if __name__=='__main__':main()
