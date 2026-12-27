"""Analyse the locked finite population replication. Additional oracle controls are diagnostic only."""
import numpy as np
from utils import write_json,write_table,read_json,hash_of
from catalog_replicate import BASE,STATES,dirs,SCHEMES,grouping
from catalog_inverse import budget_for,compare,make_plan,FRACS
from catalog_eval import Directory,METRICS
from causal_data import Segments

def oracle_controls(z,d,ids,populations):
    # Exact finite-catalogue linear control slopes, unavailable to an actual estimator.
    # Give them to the comparison family as a stress test.
    rho=d.targ*d.N
    aux=np.column_stack([rho,d.L/512])
    cs=z['cross_within_K']
    out={}
    for scheme,p in populations.items():
        Y=[]
        for u in p.ix:
            N=len(u)
            if N==1:
                Y.append(np.zeros((3,4)))
                continue
            i=ids[u]
            x=aux[u]-aux[u].mean(0)
            # Constant metadata should be treated exactly as zero within a stratum.
            x[:,np.ptp(aux[u],axis=0)<1.e-12]=0.
            G=cs[:,i[:,None],i[None,:]]*np.outer(rho[u],rho[u])
            raw=np.trace(G,axis1=1,axis2=2)-G.sum((1,2))/N
            w=(N/d.N)**2/(N-1)
            assert np.allclose(raw*w,p.S[:,len(Y)],rtol=1.e-5,atol=2.e-8)
            res=[]
            for X in [x[:,:1],x[:,1:2],x]:
                U,s,V=np.linalg.svd(X,full_matrices=False)
                U=U[:,s>1.e-9]
                reduction=np.einsum('gia,ia->g',G@U,U)
                val=raw-reduction
                assert val.min()>=-1.e-7
                res.append(w*np.maximum(0.,val))
            Y.append(res)
        out[scheme]=np.array(Y).transpose(1,2,0)
    return out

def prepare(d,ids,name,z):
    pops={}
    for scheme in SCHEMES:
        p=Directory(d,z[f'{name}_{scheme}_group'])
        assert np.array_equal(p.g,grouping(d,scheme))
        p.moments(z[f'{name}_{scheme}_centered'])
        pops[scheme]=p
    cv=oracle_controls(z,d,ids,pops)
    return pops,cv
def run():
    protocol=read_json(BASE/'protocol.json')
    for key,v in protocol['files'].items():assert hash_of(key)==v
    d0=Segments('test')
    cache={};data=[];dump={}
    for label in STATES:
        with np.load(BASE/f'scatter_{label}.npz') as a:z=dict(a)
        assert np.array_equal(z['owner'],d0.owner) and np.array_equal(z['L'],d0.L)
        for group,d,ids in dirs(d0):
            pops,cv=prepare(d,ids,group,z)
            for j,frac in enumerate(FRACS):
                for method in ['complete_length0.5','nested_length0.5']:
                    key=f'{group}_{j}_{method}'
                    if key not in cache:
                        cache[key]=make_plan(d,pops['fine'],frac,method)
                    n,plan=cache[key]
                    dump[key]=np.c_[n,plan['d']]
                    meta=dict(split=group,state=label,frac=frac,method=method)
                    rows=compare(d,pops,meta,n,plan)
                    for m,r in enumerate(rows):
                        for h,tag in enumerate(('rho','length','both')):
                            b,a=min((budget_for(cv[a][h,m],t.N,t.prices['expected'].sum(1),
                              r['mse']+r['extra_mse_bound']),a) for a,t in pops.items())
                            r['oracle_'+tag]=b
                            r['choice_'+tag]=a
                            r['save_cv_'+tag]=1-r['cap']/b
                            assert b<=r['complete_expected_for_upper']+1.e-4
                        data.append(r)
                    if frac==.60 and method=='nested_length0.5':
                        print(label,group,np.round([x['save_cap'] for x in rows],5),
                            'CV',np.round([x['save_cv_both'] for x in rows],5),flush=True)
    main=[r for r in data if r['frac']==.60 and r['method']=='nested_length0.5']
    assert len(main)==48 and len(data)==960
    write_table(BASE/'all.csv',data)
    write_table(BASE/'fixed.csv',main)
    with (BASE/'counts.npz').open('xb') as f:np.savez_compressed(f,**dump)
    write_json(BASE/'primary.json',next(r for r in main if (r['state'],r['split'],r['metric'])==('causal','all','identity')))
if __name__=='__main__':run()
