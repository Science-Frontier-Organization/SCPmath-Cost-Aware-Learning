"""Audit development runs, then freeze. This program has no access to test targets."""
import numpy as np
from pathlib import Path,PureWindowsPath
from policy import FAMILIES,SIMPLE,TUNE_SEEDS,DEV,SELECT,config
from utils import write_json,write_table,hash_of,ROOT,OUT,table
from corpus import Stories
R=OUT/'lm'
def audit_protocol():
    entries=table(ROOT/'audit'/'protocol.csv')
    for r in entries:
        p=PureWindowsPath(r['Path'])
        assert hash_of(ROOT.joinpath(*p.parts[p.parts.index('frontier')+1:]))==r['Hash'].lower()
def select():
    audit_protocol()
    dev=Stories('dev')
    tr=Stories('train')
    start=np.load(R/'initial_dev.npy')[:,0]
    hard=start>=np.quantile(start,.75)
    long=dev.lengths>=512
    probes=[]
    cells=[]
    paths=list((R/'tune').glob('*.npz'))
    assert len(paths)==18*len(FAMILIES)*len(TUNE_SEEDS)
    for fam in FAMILIES:
        for c in range(18):
            choice,lr,schedule=config(fam,c)
            base=dict(family=fam,cell=c,parameter=choice,lr=lr,schedule=schedule)
            marks=[]
            for seed in TUNE_SEEDS:
                p=R/'tune'/f'{fam}-{c:02d}-{seed}.npz'
                with np.load(p) as z:
                    a=z['scores']
                    m=z['marks']
                    h=z['mark_cols'].tolist()
                    st=z['updates']
                    b=z['blocks']
                    e=z['episodes']
                    assert z['settings'].tolist()==list(map(str,['tune',fam,c,seed,choice,lr,schedule]))
                    assert h[9:]==['tune_score','ce','acc','tail_ce','long_ce','hard_ce']
                    assert a.shape==(len(DEV),dev.N,4) and np.isfinite(a).all()
                    assert np.isfinite(st).all() and np.isfinite(e).all() and np.isfinite(b).all()
                    assert (m[:,0]==DEV).all() and np.isfinite(m).all()
                    assert (m[:,1]*69574656==m[:,4]).all()
                    assert np.all((m[:,0]>=m[:,1])&(m[:,0]-m[:,1]<tr.max_cost))
                    assert (m[:,1]==st[m[:,3].astype(int)-1,1]).all()
                    assert len(b)==m[-1,1]==st[:,3].sum()==e[:,2].sum()
                    assert len(e)==m[-1,2]==st[:,4].sum()
                    for j,v in enumerate(a):
                        comp=np.array([v[:,0].mean(),v[:,1].mean(),v[:,2].mean(),v[long,0].mean(),v[hard,0].mean()],float)
                        assert np.max(abs(comp-m[j,10:]))<1.e-7
                        crit=.40*comp[0]+.15*(comp[2:].sum()-np.log(comp[1]))
                        assert abs(crit-m[j,9])<1.e-12
                    probes.append(dict(**base,seed=seed,sha256=hash_of(p),**dict(zip(h,m[DEV.index(SELECT)])),
                                       end_blocks=m[-1,1],end_sec=m[-1,5],eval_sec_all=m[:,8].sum()))
                    marks.append(m)
            mu=np.mean(marks,axis=0)
            cells.append(dict(**base,**dict(zip(h,mu[DEV.index(SELECT)])),early=mu[0,9],late=mu[-1,9]))
    top={f:min((x for x in cells if x['family']==f),key=lambda a:a['tune_score']) for f in FAMILIES}
    def best(pool):return min(pool,key=lambda f:top[f]['tune_score'])
    for f in sorted(top,key=lambda f:top[f]['tune_score']):
        print(f, top[f]['cell'],config(f,top[f]['cell']),round(top[f]['tune_score'],6),np.round([top[f][k] for k in h[10:]],6))
    write_table('lm/tuning_by_seed.csv',probes)
    write_table('lm/tuning.csv',cells)
    lock=dict(protocol=hash_of(ROOT/'audit'/'protocol.csv'),source=hash_of(__file__),
              raw_table=hash_of(R/'tuning_by_seed.csv'),summary=hash_of(R/'tuning.csv'),
              criterion='minimum paired mean criterion at 4096 blocks, earliest cell breaks ties',
              development=list(TUNE_SEEDS),primary='auto',simple=best(SIMPLE),strong=best(SIMPLE+('rr','lazy')),
              choices={f:top[f]['cell'] for f in FAMILIES})
    print(lock)
    write_json('lm/locked.json',lock)
if __name__=='__main__':select()
