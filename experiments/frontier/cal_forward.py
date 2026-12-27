"""Generate single-forward sufficient observations. Calibration data kept outside the original study.
Programmatic holdout guard requires three 512 training selections, one calibration selection, and testinit.
"""
from cal_common import *
from catalog_replicate import torch,F,get_model
import time,sys
@torch.inference_mode()
def summarize(v,y):
    # torch argmax is stable on ties. Compute log-softmax before masking the first choice.
    lp=F.log_softmax(v,-1)
    i=v.argmax(-1)
    q=lp.gather(-1,i.unsqueeze(-1)).squeeze(-1).exp()
    nll=-lp.gather(-1,y.clamp_min(0).unsqueeze(-1)).squeeze(-1)
    top=v.gather(-1,i.unsqueeze(-1)).squeeze(-1)
    v.scatter_(-1,i.unsqueeze(-1),-torch.inf)
    second,j=v.max(-1)
    gap=top.double()-second.double()
    return q.numpy(),(i==y).numpy(),(j==y).numpy(),gap.numpy(),(i<j).numpy(),nll.numpy()
def as_dict(rows):
    return dict(zip(('q','hit','alt','gap','prior','nll'),rows))
@torch.inference_mode()
def scan(which):
    if which=='test2':can_open()
    if which not in ('train','extra','test','test2'):raise ValueError(which)
    f=RAW/(which+'.npz');p=RAW/(which+'.json')
    if f.exists():
        assert read_json(p)['inputs']==inputs() and hash_of(f)==read_json(p)['file']
        return
    d=Segments(which).attach()
    net=get_model('causal')
    starts=np.r_[0,np.cumsum(d.L)]
    out=[np.empty(starts[-1],dtype=w) for w in ('f4','?','?','f8','?','f4')]
    tick=time.perf_counter()
    sec=0.
    for k in range(1,M+1):
        j=np.where(d.K==k)[0]
        t=k*W
        chunk=16 if k<=5 else 10
        for a in range(0,len(j),chunk):
            ix=j[a:a+chunk]
            y=d.y[ix,:t]
            ti=time.perf_counter()
            pred=net(d.x[ix,:t])
            sec+=time.perf_counter()-ti
            arrays=summarize(pred,y)
            for m,i in enumerate(ix):
                assert np.all((y[m]!=-100).numpy()==(np.arange(t)<d.L[i]))
                for v,w in zip(out,arrays):v[starts[i]:starts[i+1]]=w[m,:d.L[i]]
        print(which,'prefix group',k,len(j),round(time.perf_counter()-tick,2),flush=True)
    elapsed=time.perf_counter()-tick
    assert all(np.isfinite(x).all() for x in out)
    assert not (out[1]&out[2]).any() and np.max(out[0])<=1.
    save(f,**as_dict(out))
    a=dict(split=which,items=d.n,stories=d.N,tokens=int(d.L.sum()),seconds=elapsed,model_sec=sec,
           padded_GF=d.cost.sum()/3.e9,nominal_GF=d.actual.sum()/3.e9,inputs=inputs(),file=hash_of(f),
           words_per_sec=d.L.sum()/elapsed)
    if which=='extra':
        with np.load(SEQ/'effects'/'adam'/'external'/'reference.npz') as z:expected=z['raw']
        g=as_dict(out);idx,loc=ids(d)
        val=np.bincount(d.owner[idx],g['nll'])/d.story_lengths
        acc=np.bincount(d.owner[idx],g['hit'])/d.story_lengths
        assert np.max(abs(val-expected[:,0]))<1.e-5
        assert np.max(abs(acc-expected[:,1]))<1.e-6
        a.update(ce_check=np.max(abs(val-expected[:,0])),acc_check=np.max(abs(acc-expected[:,1])))
    write_json(p,a);print(which,round(elapsed,2),a.get('ce_check'),flush=True)
@torch.inference_mode()
def audit():
    d=Segments('extra').attach()
    v=data('extra')
    net=get_model('causal')
    idx=np.random.default_rng([SEED,0]).permutation(d.n)[:120]
    start=np.r_[0,np.cumsum(d.L)]
    e=[];mismatch=0;total=0;oldmax=0.;checks=0;gap=0.
    for ix in idx:
        L=int(d.L[ix])
        j=slice(start[ix],start[ix+1])
        y=d.y[ix,:L]
        raw=net(d.x[ix:ix+1,:int(d.K[ix])*W])[0,:L]
        q,hit,alt,diff,prior,nll=summarize(raw.clone(),y)
        oldmax=max(oldmax,float(np.max(abs(nll-v['nll'][j]))))
        mismatch+=int(np.sum(hit!=v['hit'][j]));total+=L
        arg=raw.argmax(-1)
        for eta in GRID:
            z=raw.double()
            z[torch.arange(L),arg]+=float(eta)
            ce=F.cross_entropy(z,y,reduction='none')
            ee=np.max(abs(ce.numpy()-nll-losses(q.astype(float),hit,eta)))
            e.append(ee);checks+=L
            assert np.array_equal((z.argmax(-1)==y).numpy(),correct(diff,hit,alt,prior,eta))
        for r in range(1,int(d.K[ix])):
            t=r*W
            h=net(d.x[ix:ix+1,:t])[0]
            gap=max(gap,float(torch.max(abs(raw[:t]-h))))
    assert max(e)<1.e-5 and gap<1.e-4 and oldmax<1.e-4
    print('verify causal',gap,oldmax,mismatch,total,checks,max(e))
    write_json(RAW/'causal_check.json',dict(items=idx.tolist(),cells=checks,ce_error=max(e),causal_gap=gap,
                one_item_ce_gap=oldmax,one_item_accuracy_switches=mismatch,one_item_positions=total,source=hash_of(__file__)))
if __name__=='__main__':
    if sys.argv[1]=='audit':audit()
    else:scan(sys.argv[1])
