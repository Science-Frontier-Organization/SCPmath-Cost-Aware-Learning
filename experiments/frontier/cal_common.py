"""Frozen-model, discrete top-logit post-training study, CPU and meta-only sampling."""
import numpy as np
from utils import OUT,ROOT,hash_of,write_json,write_table,read_json
from chain import UNIT,flops
from causal_data import Segments,M,W,SEQ
HOME=OUT/'calibration'
RAW=HOME/'raw'
BINS=np.array([.10,.20,.35,.50,.65,.80,.90])
GRID=np.arange(-20,21)*.025
ZERO=20
H=len(GRID)
G=len(BINS)+1
MENU=tuple((g,v) for g in (1,4,8) for v in (0.,.001,.01,.1))
LEVELS=(5,10,20,40,60,70,75,80,90,100,120,160,320,640)
MAIN=80
SEED=911251
DEVS=64
TRIALS=512
SPEC=ROOT/'docs'/'真实置信度后训练约定.md'
STATE=SEQ/'replication'/'causal-4096.npz'
PROVENANCE=(ROOT/'cal_common.py',ROOT/'cal_forward.py',SPEC,STATE,ROOT/'chain.py',ROOT/'causal_data.py',ROOT/'audit'/'splits.json')
def inputs():return {p.relative_to(ROOT).as_posix():hash_of(p) for p in PROVENANCE}
def save(path,**kw):
    path.parent.mkdir(exist_ok=True,parents=True)
    with path.open('xb') as f:np.savez(f,**kw)
def data(name):
    if name=='test2':can_open()
    with np.load(RAW/(name+'.npz')) as f:r=dict(f)
    assert read_json(RAW/(name+'.json'))['inputs']==inputs()
    return r
def can_open():
    from causal_audit import locked as one
    from effects_audit import locked as two
    from marginal_audit import locked as three
    for f in (one,two,three):assert f()['choices']
    assert (SEQ/'initial_test2.npy').exists()
    doc=read_json(HOME/'lock.json')
    assert doc['choices'] and all(hash_of(ROOT/k)==v for k,v in doc['deps'].items())
def losses(q,hit,eta):
    return np.log1p(q*np.expm1(eta))-hit*eta
def correct(gap,hit,alt,prior,eta):
    # At an exact tie between the old maximum and the runner up the lower index wins.
    w=gap+eta
    return np.where((w>0)|((w==0)&prior),hit,alt)
def bins(q):return np.searchsorted(BINS,q,side='right')
def ids(d):
    item=np.repeat(np.arange(d.n,dtype=np.int32),d.L)
    loc=np.arange(len(item),dtype=np.int32)-np.repeat(np.cumsum(d.L)-d.L,d.L)
    return item,loc
def meta(spec):
    d=getattr(spec,'name',spec)
    x=data(d)
    return {k:float(v) for k,v in x.items() if not v.ndim}
