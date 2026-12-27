"""Compute finite-population estimates on the locked price grid. No adaptive selection."""
from quota_model import BASE,ROOT,ROOT_RUN,FRACS,STATES,Directory,design,methods,score,weights
from quota_collect import FRESH,guard,LOCK,SELECTION,dirs,Segments
from replication_report import prepare
from utils import read_json,write_json,write_table,hash_of,table
import numpy as np,argparse,time

def independent(p,raw):
    # Disjoint endpoint rather than nested increment covariance. No prescribed residual supplied.
    b=raw['beta'];n=raw['n']
    A=weights(b,n)
    ends=np.arange(n.shape[1])[None,:]
    active=ends<p.K[:,None]
    quota=n*active
    D=quota-np.c_[quota[:,1:],np.zeros(len(n))]
    assert np.all(D>=0.)
    assert np.max(abs((D[:,:,None]*A).sum(1)-active))<1.e-10
    Z=np.einsum('ghi,mgij,ghj,gh->m',A,p.G,A,D,optimize=True)
    return Z-(p.G.sum((2,3))/p.N).sum(1)

def run(which):
    guard(which)
    selection=read_json(SELECTION)
    spec=list(methods())
    fresh=which=='fresh'
    root=FRESH if fresh else ROOT_RUN
    if fresh:
        sig=read_json(root/'source.json')
        assert all(hash_of(ROOT/k)==v for k,v in sig['files'].items())
    d0=Segments('test2' if fresh else 'test')
    out=BASE/which/'evaluation'
    out.mkdir(parents=True,exist_ok=True)
    picks=selection['picks']
    assert [list(spec[i]) for i in picks.values()]==selection['specs']
    cache={}
    all_rows=[];stored={};diff=0.
    start=time.perf_counter()
    for st in STATES:
        path=root/f'scatter_{st}.npz'
        with np.load(path) as a:z=dict(a)
        for key in ('owner','L','K'):assert np.array_equal(z[key],getattr(d0,key))
        assert np.array_equal(z['p'],d0.targ)
        for name,d,ids in dirs(d0):
            pops,cv=prepare(d,ids,name,z)
            plans={k:Directory(d,p.g) for k,p in pops.items()}
            for j,frac in enumerate(FRACS):
                for idx in dict.fromkeys(picks.values()):
                    label='|'.join(k for k,v in picks.items() if v==idx)
                    task=f'{name}_{j}_{idx}'
                    if task not in cache:
                        p=plans[spec[idx][1]]
                        assert not hasattr(p,'G')
                        about,raw=design(p,spec[idx],frac)
                        for k,v in raw.items():stored[f'{task}_{k}']=v
                        cache[task]=about,raw
                    about,raw=cache[task]
                    rows=score(pops,cv,about,raw,name,st,idx,label)
                    v=independent(pops[about['scheme']],raw)
                    err=np.max(abs(v-np.array([r['mse'] for r in rows])))
                    diff=max(diff,err)
                    assert err<1.e-9
                    all_rows.extend(rows)
                    if idx==picks['prefix'] and frac==.60:
                        print(st,name,round(time.perf_counter()-start,2),[round(float(r['save_cap'])*100,3) for r in rows],
                              [round(float(r['save_aux'])*100,3) for r in rows],flush=True)
    assert len(all_rows)==len(STATES)*(d0.N//512+1)*len(set(picks.values()))*len(FRACS)*4
    prim=[r for r in all_rows if r['state']=='causal' and r['split']=='all' and r['frac']==.60
                           and r['metric']=='identity' and r['index']==picks['prefix']]
    assert len(prim)==1
    if not fresh:
        dev=next(r for r in table(BASE/'dev.csv') if r['state']=='causal' and r['metric']=='identity' and
                 int(r['index'])==picks['prefix'])
        assert abs(prim[0]['save_cap']-float(dev['save_cap']))<1.e-10
    write_table(out/'all.csv',all_rows)
    write_table(out/'focus.csv',[r for r in all_rows if r['frac']==.60 and r['index']==picks['prefix']])
    with (out/'plans.npz').open('xb') as f:np.savez_compressed(f,**stored)
    write_json(out/'primary.json',prim[0])
    write_json(out/'integrity.json',dict(file=hash_of(__file__),guard=hash_of(LOCK),split=d0.name,rows=len(all_rows),
            policies=len(cache),check=diff,elapsed=time.perf_counter()-start,all=hash_of(out/'all.csv'),
            raw=hash_of(out/'plans.npz')))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('which',choices=['old','fresh'])
    run(p.parse_args().which)
