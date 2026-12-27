"""Paired nonlinear single-update tests. Simultaneous multiplier bands across all comparisons."""
import numpy as np,time
from utils import table,read_json,write_table,write_json,hash_of
from adam_batch import HERE,CENTER,ROOT,TARGET,FAMILIES,CAND,STEP,COUNT,NREP,realize
from adam_exact import PAIR
from stats_pair import critical
B=6000
SEED=911207
def analyze():
    _,_,meta=realize()
    z=np.zeros((NREP,len(meta),4));bias=gb=0.;t=0.
    for start in range(0,COUNT,STEP):
        path=HERE/'tiles'/f'{start:06d}.npz'
        with np.load(path) as x:
            assert start==x['offset'] and int(x['end'])==min(COUNT,start+STEP)
            z+=x['vals'];bias+=x['bias'];gb+=x['gb'];t+=float(x['sec'])
    with np.load(HERE/'draws.npz') as x:prices=x['price']
    assert np.isfinite(z).all()
    energies=table(CENTER/'results.csv')
    lookup={(v['model'],v['source']):float(v['variance']) for v in energies if v['state']=='causal' and v['metric']=='identity'}
    affine={(v['method'],v['rule'],int(v['n'])):float(v['product'])/float(v['bill'])/int(v['n']) for v in
                        table(PAIR/'detail.csv') if v['state']=='causal' and v['metric']=='identity'}
    for r in table(PAIR/'decomposed.csv'):
        if r['state']!='causal' or r['metric']!='identity':continue
        for n in range(2,17):
            key=(r['method'],r['rule'],n)
            cost=float(r['bill'])*n
            value=(float(r['limit'])+float(r['extra_at_two'])/(n-1))/cost
            if key in affine:assert abs(affine[key]-value)<1.e-10
            affine[key]=value
    single={(v['method'],v['correction']):v for v in table(ROOT/'exact.csv')}
    direct=[]
    for i,v in enumerate(meta):
        f,m,n=v['family'],v['method'],v['n']
        gm,um,pj,un=z[:,i].mean(0)
        gs,us,ps,ns=z[:,i].std(0,ddof=1)/np.sqrt(NREP)
        b2=(NREP*bias[i]-um)/(NREP-1)
        gb2=(NREP*gb[i]-gm)/(NREP-1)
        pred=lookup[f,'zero' if m=='raw' else m]/n if m in ('raw','momentum') else affine[f,m,n]
        solve=single[f,m] if n==1 else None
        direct.append(dict(index=i,**v,work=prices[:,i].mean(),work_se=prices[:,i].std(ddof=1)/np.sqrt(NREP),
                 MSE_gradient=gm,gradient_se=gs,truth_gradient=pred,z_grad=(gm-pred)/gs,
                 gradient_bias2_est=gb2,MSE_update=um,update_se=us,update_bias2_est=b2,update_variance_est=um-b2,
                 inner=pj,inner_se=ps,energy=un,energy_se=ns,
                 z_single=(um-float(solve['update_MSE']))/us if solve is not None else None))
    # All feasible adjacent mixtures are determined before comparing scores.
    pairs=[]
    for r,v in enumerate(meta):
        if v['family']!=CAND:continue
        for f in FAMILIES[:-1]:
            cost=next(w['expected']/w['n'] for w in meta if w['family']==f)
            ratio=v['expected']/cost
            for kind in ('same_n','same_cost'):
                e=v['n'] if kind=='same_n' else ratio
                if e<1.:continue
                a,b=int(np.floor(e)),int(np.ceil(e))
                p=1.-(e-a)
                side=[[i for i,w in enumerate(meta) if w['family']==f and w['n']==h] for h in (a,b)]
                assert side[0] and side[1]
                for i in side[0]:
                    for j in side[1]:
                        if a==b and i!=j:continue
                        if kind=='same_cost':
                            assert abs(p*meta[i]['expected']+(1.-p)*meta[j]['expected']-v['expected'])<1.e-8
                        pairs.append((r,kind,i,j,p))
    rng=np.random.default_rng(SEED)
    multiplier=rng.standard_normal((B,NREP))
    sup=np.zeros(B)
    rows=[]
    projections=[]
    for r,kind,i,j,p in pairs:
        a,b=meta[i],meta[j]
        assert a['family']==b['family']
        x=z[:,r]
        y=p*z[:,i]+(1-p)*z[:,j]
        for column,target in [(0,'gradient_MSE'),(1,'update_MSE')]:
            c=x[:,column];d=y[:,column]
            ratio=c.mean()/d.mean()
            score=(ratio*d-c)/d.mean()
            std=score.std(ddof=1)
            assert std>0.
            projections.append(score/(std*np.sqrt(NREP-1)))
            rows.append(dict(index=r,method=meta[r]['method'],n=meta[r]['n'],match=kind,metric=target,
                      comparator=a['family'],low_n=a['n'],low=a['method'],high_n=b['n'],high=b['method'],
                      p_low=p,expected=meta[r]['expected'],opp_work=p*a['expected']+(1-p)*b['expected'],
                      candidate=c.mean(),baseline=d.mean(),gain=1-ratio,se=std/np.sqrt(NREP)))
    U=np.stack(projections,1)
    for j in range(0,U.shape[1],320):
        sup=np.maximum(sup,abs(multiplier@U[:,j:j+320]).max(1))
    crit=critical(sup)
    for row in rows:row.update(lo=row['gain']-crit*row['se'],hi=row['gain']+crit*row['se'])
    net=[]
    for i,v in enumerate(meta):
        if v['family']!=CAND:continue
        for kind in ('same_n','same_cost'):
            for metric in ('gradient_MSE','update_MSE'):
                eligible=[r for r in rows if (r['index'],r['match'],r['metric'])==(i,kind,metric)]
                best=min(eligible,key=lambda q:q['gain'])
                r=dict(best)
                r.update(competitors=len(eligible),net_lo=min(w['lo'] for w in eligible),net_hi=min(w['hi'] for w in eligible))
                net.append(r)
                if kind=='same_cost' and metric=='update_MSE':print(v['n'],v['method'],best['comparator'],best['low'],best['high'],
                     np.round(100*np.array([r[k] for k in ('gain','net_lo','net_hi')]),3),flush=True)
    checks=np.array([v['z_grad'] for v in direct])
    one=[abs(v['z_single']) for v in direct if v['z_single'] is not None]
    result=dict(seed=SEED,pairs=len(pairs),contrasts=len(rows),B=B,n=NREP,critical=crit,supervisor_seconds=t,
             max_grad_z=max(abs(checks)),max_n1_z=max(one),max_rel_work=max(abs(v['work']/v['expected']-1.) for v in direct),
             exact_replay=hash_of(ROOT/'exact.csv'),protocol=hash_of(HERE/'protocol.json'))
    print(result)
    for name,records in [('estimates',direct),('paired',rows),('net',net)]:write_table(HERE/f'{name}.csv',records)
    with (HERE/'summary.npz').open('xb') as f:np.savez_compressed(f,values=z,bias=bias,gradient_bias=gb,sup=sup)
    write_json(HERE/'summary.json',result)
if __name__=='__main__':analyze()
