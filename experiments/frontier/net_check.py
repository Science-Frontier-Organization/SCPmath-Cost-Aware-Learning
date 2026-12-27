"""Synthetic checks for crossed scores, exact ties, four and twelve timing runs, prices and spending sets."""
import numpy as np,net_evidence as q,itertools
from stats_pair import contrasts_for,inference
def run(ns):
    rng=np.random.default_rng(100)
    n=24
    grid=list(itertools.product(['cand','base','cheap'],[1790,4096]))
    M=len(grid)
    info=dict(track='lm',names=['cand','base','cheap'],choices=['cand'],pool=['base','cheap'],complete=['base'],
           primary=('cand','base'),main=4096,refs=['base','cheap'],caps=[1790,4096],grid=grid,ids={v:i for i,v in enumerate(grid)})
    ctr=rng.normal(3,.01,(M,5));ctr[:,1]/=12
    sw=rng.multinomial(n,np.ones(n)/n,6000)/n
    values=rng.normal(size=(n,M,5))*.03
    bs=ctr[None]+np.einsum('ij,jkl->ikl',sw-1/n,values)
    bs=bs.transpose(1,0,2)
    by=values.transpose(1,0,2)+ctr[:,None,:]
    p,h,d,qf=q.direct_tests(info,ctr,None,bs)
    cp=contrasts_for(info['names'],info['caps'],info['refs'],4096)
    orig=(ctr.reshape(3,2,5),by.reshape(3,2,n,5),bs.reshape(3,2,6000,5))
    ref=inference(info['names'],info['caps'],orig,4096,info['primary'],cp)[0]
    assert ref['all']==qf['global95'] and ref['primary']==qf['primary95']
    X={}
    for name in q.COST[1:]:
        x=rng.uniform(1,2,(n if 'gflops' in name else ns,M))
        x[:,0]=1.5
        x[:,1]=1.5
        if len(x)==n:w=sw
        elif ns==4:w=np.eye(4)[np.array(list(itertools.product(range(4),repeat=4)))].mean(1)
        else:w=rng.multinomial(ns,np.ones(ns)/ns,6000)/ns
        X[name]=x,x.mean(0),w@x
    C,s,t,m=q.time_cost(info,X)
    prices,net=q.envelope(info,h,C)
    assert len(net)==4*2*5*3
    for a in net:
        if a['pool']!='all':continue
        assert a['other_certified_arm'] is not None
        if a['lower'] is not None:assert a['lower']<=a['point']<=a['upper']
    assert all(w['lo']<=w['gain']<=w['hi'] for w in t)
    # Known valid intervals give a conservative net saving, including when we require no loss.
    allgood={(i,g):(-.03,-.02,-.01) for i in range(M) for g in info['refs']}
    price=np.array([[9.,20.,13.,15.,11.,15.],[10.,21.,14.,16.,12.,16.],[11.,22.,15.,17.,13.,17.]])
    _,check=q.envelope(info,allgood,dict(measure=price))
    v=next(r for r in check if r['pool']=='all')
    assert np.allclose([v['lower'],v['point'],v['upper']],[0.,1-10/12,1-9/13])
    print(ns,len(p),len(d),qf,len(prices),len(net),len(s),len(t),m)
if __name__=='__main__':
    run(4);run(12)
