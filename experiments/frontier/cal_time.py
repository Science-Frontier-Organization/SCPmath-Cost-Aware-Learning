"""Run frozen calibration plans on purchased CPU segments, never using the replay to fit."""
from cal_trial import *
from catalog_replicate import torch,F,get_model
from stats_pair import binom,holm
TIME=HOME/'cpu'
RUNS=12
CHARGES=('cold','reuse','post')
SECS=20
def design(d,f,lock,t,stream):
    c=Catalog(d)
    item=lock['choices'][f]
    p=Plan(c,f,item['config'],t)
    return c,p,item
def gather(c,p,stream):
    d=c.d
    rng=np.random.default_rng([SEED,2,stream])
    rank=np.empty(d.n,np.uint16)
    for loc in c.id:rank[loc]=rng.permutation(len(loc))
    h=p.h[c.g,rank]
    nodes=np.flatnonzero(h)
    order=nodes[np.argsort(h[nodes],kind='stable')]
    blocks=np.minimum(d.L,h.astype(int)*W)
    paid=flops(h.astype(np.int64)*W).sum()/UNIT
    assert abs(paid-p.cost)<1.e-8 and len(order)==p.starts and not p.naive
    return rank,h,blocks,paid,order
@torch.inference_mode()
def run(net,d,lock,f,t,stream):
    assert torch.get_num_threads()==1
    tc=time.process_time()
    t0=time.perf_counter()
    c,p,item=design(d,f,lock,t,stream)
    t1=time.perf_counter()
    rank,h,blocks,paid,order=gather(c,p,stream)
    t2=time.perf_counter()
    total=int(blocks.sum())
    q=np.empty(total);hit=np.zeros(total,bool);weight=np.empty(total)
    start=0
    model_seconds=0.
    first=None
    for k in range(1,M+1):
        ix=order[h[order]==k]
        length=k*W
        chunk=16 if k<=5 else 10
        bcols=np.arange(length)//W
        for j in range(0,len(ix),chunk):
            z=ix[j:j+chunk]
            # Only read the purchased part of a selected segment.
            toks=d.x[z,:length];labels=d.y[z,:length]
            tic=time.perf_counter()
            v=net(toks)
            model_seconds+=time.perf_counter()-tic
            lp=F.log_softmax(v,dim=-1)
            pred=v.argmax(-1)
            ok=d.ok[z,:length]
            prob=lp.gather(-1,pred.unsqueeze(-1)).squeeze(-1).exp()[ok].numpy()
            top=(pred==labels)[ok].numpy()
            n=len(prob)
            s=slice(start,start+n)
            q[s]=prob;hit[s]=top
            wt=p.weight[c.g[z],k-1][:,bcols]*(c.base[z]/d.L[z])[:,None]
            weight[s]=wt[ok.numpy()]
            start+=n
            if first is None or len(z)*length>len(first[0])*first[1]:first=(z.copy(),length)
    end=time.perf_counter()
    assert start==total
    idx=bins(q)
    loss=np.empty((G,H))
    grad=np.bincount(idx,weights=weight*(q-hit),minlength=G)
    for j,eta in enumerate(GRID):
        loss[:,j]=np.bincount(idx,weights=weight*losses(q,hit,eta),minlength=G)
    head=model(loss,*MENU[item['head']])
    finish=time.perf_counter()
    dt=time.process_time()-tc
    saved=load_plan(f,item['config'],t)
    err=np.max(abs(loss-saved['objective'][stream]))
    err2=np.max(abs(grad-saved['derivative'][stream]))
    switches=int(np.sum(head!=saved['eta_index'][stream]))
    assert saved['fees'][stream,1]==total
    info=dict(family=f,level=t,stream=stream,config=item['config'],tokens=total,
       padded=int(h.sum())*W,paid=paid,GF=paid*UNIT/3.e9,setup=t1-t0,gather=t2-t1,
       forward=model_seconds,observations=end-t2,solve=finish-end,cold=finish-t0,reuse=finish-t1,process=dt,
       per_sec=total/(finish-t0),err=float(err),gradient_err=float(err2),switches=switches,
       head=head,indices=first[0],length=first[1])
    return info
@torch.inference_mode()
def post(net,d,info,stream):
    rng=np.random.default_rng([SEED,5,stream])
    pos=np.asarray(info['indices'])
    length=int(info['length'])
    l0=time.perf_counter()
    out=net(d.x[pos,:length])[d.ok[pos,:length]]
    duration=time.perf_counter()-l0
    # Full vocabulary log-probabilities for every actual position.
    values=torch.from_numpy(GRID[np.asarray(info['head'])].astype(np.float32))
    bounds=torch.from_numpy(BINS)
    def transform(on):
        lp=F.log_softmax(out,dim=-1)
        if not on:return lp
        q,i=out.max(-1)
        q=lp.gather(-1,i[:,None]).squeeze(-1).exp()
        shift=values[torch.bucketize(q.double(),bounds,right=True)]
        lp-=torch.log1p(q*torch.expm1(shift))[:,None]
        lp.scatter_add_(-1,i[:,None],shift[:,None])
        return lp
    x=transform(True)
    q=transform(False)
    i=out.argmax(-1)
    ii=torch.arange(len(i))
    idx=bins(q[ii,i].exp().numpy().astype(float))
    u=out.clone()
    u[ii,i]+=values[idx]
    err=float((x-F.log_softmax(u,-1)).abs().max())
    assert err<1.e-5
    measured=np.zeros((SECS,2))
    order=rng.integers(2,size=SECS)
    transform(True);transform(False)
    for j,which in enumerate(order):
        for k in [which,1-which]:
            clock=time.perf_counter()
            result=transform(k)
            measured[j,k]=time.perf_counter()-clock
            del result
    return dict(post=measured.mean(0),post_raw=measured,first=order,batch_tokens=len(i),
                post_check=err,post_extra_forward=duration)
def validate(lock):
    assert lock['deps']==deps() and lock['leader']==lock['complete']=='full'
    assert lock['choices']['full']['head']==lock['choices']['residual']['head']==10
def execute(trial):
    d=Segments('train').attach()
    net=get_model('causal')
    lock=read_json(HOME/'lock.json')
    validate(lock)
    rng=np.random.default_rng([SEED,4])
    with torch.inference_mode():
        for _ in range(3):net(d.x[:10])
    cap=5 if trial else MAIN
    for stream in range(1 if trial else RUNS):
        order=rng.permutation(['residual','full'])
        for j,f in enumerate(order):
            f=str(f)
            filename=TIME/('test' if trial else 'runs')/f'{stream:02d}-{f}.json'
            if filename.exists():
                rec=read_json(filename);assert rec['source']==hash_of(__file__) and rec['order']==j
                continue
            item=run(net,d,lock,f,cap,stream)
            if f=='residual':item.update(post(net,d,item,stream))
            item.update(source=hash_of(__file__),order=j,lock=hash_of(HOME/'lock.json'),torch=torch.__version__)
            print(f,stream,item['cold'],item['tokens'],item['err'],item['gradient_err'],item['switches'],flush=True)
            write_json(filename,item)
def report():
    rr=[];measurements=[]
    for i in range(RUNS):
        z=[read_json(TIME/'runs'/f'{i:02d}-{f}.json') for f in ('residual','full')]
        assert sorted(a['order'] for a in z)==[0,1]
        assert all(a['source']==hash_of(__file__) and a['lock']==hash_of(HOME/'lock.json') for a in z)
        for a in z:rr.append({k:v for k,v in a.items() if k not in ['head','indices','post','post_raw','first','post_check','post_extra_forward','batch_tokens']})
        m=[[a[name] for a in z] for name in CHARGES[:2]]
        m.append(np.array(z[0]['post'])[::-1]/z[0]['batch_tokens'])
        measurements.append(m)
    v=np.asarray(measurements)
    rng=np.random.default_rng([SEED,6])
    counts=rng.multinomial(RUNS,[1/RUNS]*RUNS,size=60000)
    boot=np.einsum('ij,jkl->ikl',counts/RUNS,v)
    out=[]
    for j,name in enumerate(CHARGES):
        a,b=v[:,j].T
        mid=1.-a.mean()/b.mean()
        alpha=.025/len(CHARGES)
        lo,hi=np.quantile(1.-boot[:,j,0]/boot[:,j,1],[alpha,1-alpha])
        p=min(1.,2*binom(RUNS,int(max(sum(a<b),sum(a>b)))))
        out.append(dict(section=name,n=RUNS,method=a.mean(),reference=b.mean(),saving=mid,lo=lo,hi=hi,
                       faster=sum(a<b),p=p,unit='s/token' if j==2 else 's'))
    for x,h in zip(out,holm([z['p'] for z in out])):x['holm']=h
    write_table(TIME/'summary.csv',out)
    write_table(TIME/'pairs.csv',rr)
    save(TIME/'measured.npz',times=v,counts=counts)
    print(out);print('max errors',max(a['err'] for a in rr),sum(a['switches'] for a in rr))
if __name__=='__main__':
    if sys.argv[1]=='report':report()
    else:execute({'test':True,'runs':False}[sys.argv[1]])
