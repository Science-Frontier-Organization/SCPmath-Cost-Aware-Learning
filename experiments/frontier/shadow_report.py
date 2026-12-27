"""Paired external NLL comparisons, with and without a first-order control for scoring only."""
from shadow import HERE,N,REPEATS,CHUNK,SEED,table,verify
from stats_pair import critical
from adam_envelope import minimum
from utils import write_table,write_json,hash_of
import numpy as np
B=6000
MSEED=911211
def collect():
    doc=verify()
    arms=table(HERE/'arms.csv')
    with np.load(HERE/'draws.npz') as z:story=z['story'];paid=z['work'];u=z['u']
    assert np.array_equal(u,np.random.default_rng(SEED).random((N*REPEATS,16,2)))
    for row in story.reshape(REPEATS,N):assert np.array_equal(np.sort(row),np.arange(N))
    metrics=[];out=[];elapsed=0.
    for a in range(0,N*REPEATS,CHUNK):
        with np.load(HERE/'splits'/f'{a:04d}.npz') as f:
            b=min(a+CHUNK,len(story))
            assert a==f['start'] and b==f['stop'] and np.array_equal(f['story'],story[a:b])
            assert np.array_equal(f['estimation'][:,:,0],paid[a:b])
            metrics.append(f['estimation'])
            out.append(f['results'])
            elapsed+=float(f['sec'])
    v=np.concatenate(out)
    m=np.concatenate(metrics)
    assert np.all(np.isfinite(v)) and v.shape==(N*REPEATS,39,2,6)
    assert np.isfinite(m).all() and m.shape==(N*REPEATS,36,5)
    with np.load(HERE/'reference.npz') as f:
        assert np.array_equal(v[:,36,0,:4],f['raw'][story])
        assert np.array_equal(v[:,37:],f['exact'][story])
        assert np.max(abs(f['exact'][:,:,:,4:6].mean(0)[:,:,0]-f['exact'][:,:,:,4:6].mean(0)[:,:,1]))<1.e-7
        assert hash_of(HERE/'control.npy')==str(f['sha'])
    return doc,arms,story,v,m,elapsed
def by_story(x,s):
    shape=(REPEATS,N,*x.shape[1:])
    order=np.argsort(s).reshape(N,REPEATS)
    return x[order].mean(1)
def bands(y,cut,controls):
    # Controls minus candidate. If the cheapest mixture also has a positive difference, the candidate wins.
    rng=np.random.default_rng(MSEED)
    normal=rng.standard_normal((B,N))
    assert y.shape==(N,39,2,2)
    means=y.mean(0)
    boot=(normal@(y-means).reshape(N,-1)/np.sqrt(N-1)).reshape(B,*means.shape)
    sup=np.zeros(B);sets={}
    for j in cut:
        diff=y[:,controls]-y[:,j:j+1]
        avg=diff.mean(0);sd=diff.std(0,ddof=1)
        assert sd.min()>1.e-13
        tmp=(boot[:,controls]-boot[:,j:j+1])/sd
        sup=np.maximum(sup,np.max(abs(tmp),axis=(1,2,3)))
        sets[j]=(avg,sd/np.sqrt(N))
    return sup,sets
def main():
    doc,arms,stories,v,m,elapsed=collect()
    raw=v[:,:,:,0]-v[:,36:37,:,0]
    acc=v[:,:,:,1]-v[:,36:37,:,1]
    tail=v[:,:,:,2]-v[:,36:37,:,2]
    first=v[:,:,:,5]
    remainder=raw-v[:,:,:,4]
    controlled=first+remainder
    y=by_story(np.stack([raw,controlled],-1),stories)
    cut=np.array([int(a['index']) for a in arms if a['cut']=='1'])
    controls=np.array([i for i in range(39) if i not in cut])
    fulls=controls[controls<36]
    extended=controls[controls<38]
    assert len(cut)==9 and len(fulls)==27 and len(controls)==30
    cap=np.array([float(z['expected']) if z['expected'] else np.inf for z in arms])
    estimates=[]
    for i,a in enumerate(arms):
        for k,lr in enumerate(doc['rates']):
            r=dict(**a,rate=lr,rate_index=k)
            for l,x in enumerate(['work','gradient_MSE','adam_MSE','project','energy']):
                r[x]=m[:,i,l].mean() if i<36 else None
                r[x+'_se']=m[:,i,l].std(ddof=1)/np.sqrt(len(m)) if i<36 else None
            for col,z in [('raw',raw),('controlled',controlled),('first',first),('remainder',remainder),
                       ('accuracy',acc),('tail_nll',tail)]:
                p=by_story(z[:,i,k],stories)
                r[col]=p.mean();r[col+'_se']=p.std(ddof=1)/np.sqrt(N)
            estimates.append(r)
    sup,sets=bands(y,cut,controls);q=critical(sup)
    contrasts=[];envelope=[]
    for j,(avg,se) in sets.items():
        for k,lr in enumerate(doc['rates']):
            for m_id,style in enumerate(('raw','controlled')):
                center=avg[:,k,m_id];error=se[:,k,m_id]
                fields=dict(candidate=j,family=arms[j]['family'],method=arms[j]['method'],n=arms[j]['n'],
                            work=cap[j],lr=lr,rate_index=k,score=style)
                for i,x,s in zip(controls,center,error):
                    contrasts.append(dict(**fields,control=i,gain=x,se=s,lo=x-q*s,hi=x+q*s))
                for name,idx in [('full',fulls),('uniform',np.array([i for i in fulls if arms[i]['family']=='uniform'])),
                                 ('extended',extended)]:
                    row=dict(**fields,pool=name)
                    for h,direction in [('mid',0.),('lo',-q),('hi',q)]:
                        z=np.zeros(len(arms));z[controls]=center+direction*error
                        value,i1,i2,p=minimum(cap,z,cap[j],idx)
                        assert np.isfinite(value)
                        row[h]=value
                        if h=='mid':
                            row.update(i=i1,j=i2,p=p,baseline_price=p*cap[i1]+(1.-p)*cap[i2])
                    assert row['lo']<=row['mid']<=row['hi']
                    envelope.append(row)
                    if name=='extended' and style=='controlled':
                        print(j,arms[j]['family'],arms[j]['method'],arms[j]['n'],k,
                                 np.round([1.e6*row[t] for t in ('mid','lo','hi')],3),row['i'],row['j'])
    assert len(contrasts)==1080
    with (HERE/'report.npz').open('xb') as f:np.savez_compressed(f,story_averages=y,sup=sup)
    write_table(HERE/'estimates.csv',estimates)
    write_table(HERE/'contrasts.csv',contrasts)
    write_table(HERE/'envelope.csv',envelope)
    result=dict(seed=MSEED,B=B,N=N,repeat=REPEATS,critical=q,contrasts=len(contrasts),sec=elapsed,
          protocol=hash_of(HERE/'protocol.json'),queries=len(v)*36*2,reported=len(envelope))
    print(result)
    write_json(HERE/'report.json',result)
if __name__=='__main__':main()
