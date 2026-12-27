"""Fixed-state control variates. Exact integration over segment, nested stopping, and weights.
Training history and training pilots produce candidate centers. Test gradients only score them.
"""
from utils import write_json,write_table,hash_of,read_json
from effects_policy import OUT,ARMS,Plan,P,SEQ,M,W,UNIT,flops
from catalog_replicate import BASE,SEED,CELL,get_model,torch,optimizer,update,serialize,F,COUNT,flatten,Segments,model
from allocation import full
import numpy as np,time
DEST=OUT/'centers'
MODELS=('causal','initial')
METRICS=('identity','diagonal','direction','adam_diag')
SOURCES=('zero','momentum','train192')
def rewind(tr):
    # Independently reconstruct all 127 updates of the invoiced reference.
    _,net=model.models()
    plan=P.Plan(tr,'uniform',CELL,SEED)
    opt=optimizer(net,plan.lr)
    bill=0;log=[];ep=[]
    for cap in P.GRID:
        if cap>P.MAIN:break
        while cap*UNIT-bill>=plan.maxcost:
            info,row=update(net,opt,tr,plan,bill,cap*UNIT-bill)
            bill+=int(row[0])
            log.append([cap,bill,plan.used,*row])
            ep.append(np.column_stack(info))
    with np.load(BASE/'training.npz') as z:
        assert np.array_equal(np.concatenate(ep),z['episodes'])
        assert np.array_equal(np.array(log)[:,:8],z['updates'][:,:8])
        assert np.max(abs(np.array(log)[:,8]-z['updates'][:,8]))<1.e-7
    with np.load(BASE/'causal-4096.npz') as z:
        assert all(np.array_equal(z[k],v.detach().numpy()) for k,v in net.state_dict().items())
    u=plan.steps
    def read(k):
        return torch.cat([opt.state[p][k].flatten() for p in net.parameters()]).double()
    h=read('exp_avg')/(1.-.9**u)
    pre=1./((read('exp_avg_sq')/(1.-.99**u)).sqrt()+1.e-8)
    pre/=pre.square().mean().sqrt()
    return h,pre,u
def inputs(st,d):
    path=DEST/f'reference_{st}.npz'
    if path.exists():return
    if st=='causal':h,pre,u=rewind(d)
    else:h,pre,u=torch.zeros(COUNT,dtype=torch.float64),torch.ones(COUNT,dtype=torch.float64),0
    net=get_model(st)
    with np.load(BASE/f'scatter_{st}.npz') as z:
        j=z['train_ref']
        axis=z['axis']
        diag=z['scale']
    H=torch.zeros(COUNT,dtype=torch.float64)
    for i in j:
        t=int(d.L[i])
        H+=flatten(F.cross_entropy(net(d.x[i:i+1,:t])[0],d.y[i,:t]),net).double()
    H/=len(j)
    assert np.max(abs((H/H.norm()).numpy()-axis))<1.e-10
    centers=np.stack([np.zeros(COUNT),h.numpy(),H.numpy()])
    assert h.isfinite().all() and pre.isfinite().all()
    fee=float(d.targ@d.actual/UNIT)
    serialize(path,centers=centers,labels=SOURCES,steps=u,adam=pre.numpy(),axis=axis,diagonal=diag,
              fee=d.actual[j].sum()/UNIT,avg=fee,j=j)
    print(st,'steps',u,'train norms',float(H.norm()),float(h.norm()),'fee',d.actual[j].sum()/UNIT,flush=True)
def laws(d):
    live=np.arange(M)<d.K[:,None]
    last=np.eye(M)[d.K-1]
    v=np.broadcast_to(live[:,None,:],(d.n,M,M))
    for f in ('uniform','length05','length085'):
        if f=='uniform':w=np.ones(d.n)
        else:
            a=.5 if f=='length05' else .85
            w=(d.actual/UNIT)**(-a)
            w/=d.targ@w
        yield f,w,last,v/w[:,None,None]
    for f in ARMS:
        for c in (0,1):
            plan=Plan(d,f,c,19)
            w=plan.pr
            pi=-np.diff(np.pad(plan.q[d.L-1]*live,((0,0),(0,1))),axis=1)
            z=plan.gamma[d.L-1]*d.L[:,None,None]/w[:,None,None]
            yield f+'_'+str(plan.lam),w,pi,z
def mixture(d):
    Q=[];names=[];cov=[];unit=[];second=[];work=[];totals=[];reaches=[]
    for name,w,pi,coef in laws(d):
        pmf=(d.targ*w)[:,None]*pi
        assert np.min(pmf)>-1.e-13 and abs(pmf.sum()-1.)<1.e-10
        e=np.einsum('ih,ihb->ib',pmf,coef)
        assert np.max(abs(e-d.targ[:,None]*(d.valid>0)))<1.e-11
        mass=np.einsum('ihj,ij->ih',coef,d.valid/d.L[:,None])
        assert abs(np.sum(pmf*mass)-1.)<1.e-10
        charge=flops(np.minimum(d.L[:,None],W*(np.arange(M)+1)))/UNIT
        A=np.einsum('ih,ihj->ij',pmf*(mass-1.),coef)
        Q.append(A)
        names.append(name)
        cov.append(np.einsum('ih,ihj,ihk->ijk',pmf,coef,coef))
        unit.append(np.sum(pmf*(mass-1.)**2))
        work.append(np.sum(pmf*charge))
        reaches.append(np.sum(pmf*(np.arange(1,M+1)==d.K[:,None])))
        totals.append(np.sum(pmf*mass**2))
    assert np.max(abs(np.array(unit)+1.-totals))<1.e-10
    return names,np.stack(Q),np.stack(cov),np.array(unit),np.array(work),np.array(reaches)
def collect(st,d):
    target=DEST/f'moments_{st}.npz'
    if target.exists():return
    with np.load(DEST/f'reference_{st}.npz') as z:
        centers,axis,diag,pre=[torch.tensor(z[k]) for k in ('centers','axis','diagonal','adam')]
    with np.load(BASE/f'scatter_{st}.npz') as z:
        gram=z['dot'][:3]
        assert np.array_equal(z['p'],d.targ)
    names,Q,cov,tau,bill,reach=mixture(d)
    t0=time.perf_counter()
    net=get_model(st)
    extra=np.concatenate([(d.targ[:,None]*(d.valid>0))[None],Q],0)
    # Accumulate E[G] and E[(mass-1) Z0] for every policy and all coordinates.
    q=torch.tensor(extra)
    vectors=torch.zeros((len(names)+1,COUNT),dtype=torch.float64)
    extra_gram=np.zeros((d.n,M,M))
    full_cent=np.zeros((len(METRICS),len(SOURCES),d.n))
    cross=np.zeros((len(METRICS),len(SOURCES),len(names)+1))
    def coords(g):
        return (g,g*diag,(g@axis)[:,None],g*pre)
    anc=coords(centers)
    worst=0.
    for i in range(d.n):
        t,k=int(d.L[i]),int(d.K[i])
        y=d.y[i,:t]
        loss=F.cross_entropy(net(d.x[i:i+1,:t])[0],y,reduction='none')/t
        s=F.pad(loss,(0,k*W-t)).reshape(k,W).sum(1)
        g=torch.stack([flatten(s[h],net,h+1<k) for h in range(k)]).double()
        vectors.addmm_(q[:,i,:k],g)
        for j,(G,H) in enumerate(zip(coords(g),anc)):
            X=(G@G.T).numpy()
            if j<3:worst=max(worst,np.max(abs(X-gram[j,i,:k,:k])))
            else:extra_gram[i,:k,:k]=X
            full_cent[j,:,i]=((G.sum(0)-H)**2).sum(1).numpy()
        if (i+1)%200==0:print(st,i+1,round(time.perf_counter()-t0,2),'check',worst,flush=True)
    assert worst<1.e-8
    v2=np.stack([g.square().sum(1).numpy() for g in coords(vectors)])
    h2=np.stack([h.square().sum(1).numpy() for h in anc])
    for j,(v,h) in enumerate(zip(coords(vectors),anc)):cross[j]=(h@v.T).numpy()
    serialize(target,names=names,extra_gram=extra_gram,cross=cross,tau=tau,bill=bill,reach=reach,centers2=h2,vectors2=v2,
              full_cent=full_cent,vectors=vectors.numpy(),time=time.perf_counter()-t0,maxerr=worst,models=METRICS)
def analyze(st,d):
    with np.load(DEST/f'reference_{st}.npz') as z:fee=z['fee'].item();steps=z['steps'].item()
    with np.load(BASE/f'scatter_{st}.npz') as z:
        gram=z['dot'][:3];signed=z['signed']
    names,Q,cov,tau,bill,reach=mixture(d)
    with np.load(DEST/f'moments_{st}.npz') as z:
        assert z['names'].tolist()==names and np.allclose(z['tau'],tau)
        assert np.allclose(z['bill'],bill) and np.allclose(z['reach'],reach)
        gram=np.concatenate([gram,z['extra_gram'][None]],0)
        full_cent,h2,v2,cross=[z[k] for k in ('full_cent','centers2','vectors2','cross')]
    first=np.einsum('aijk,bijk->ab',gram,cov)-v2[:,0,None]
    expected=first[:,None,:]-2*cross[:,:,1:]+h2[:,:,None]*tau[None,None,:]
    assert (expected>0).all()
    assert np.max(abs(full_cent[:,0]-gram.sum((2,3))))<1.e-8
    assert np.max(abs((d.targ*full_cent[:,0]).sum(1)-v2[:,0]-first[:,0]))<1.e-8
    assert np.max(abs(np.einsum('kij,ij->k',Q,signed)**2-v2[2,1:]))<1.e-7
    product=expected*bill
    oracle=first-v2[:,1:]/np.where(tau>1.e-15,tau,1.)
    assert np.min(expected-oracle[:,None,:])>-1.e-8
    rows=[]
    for a,j in enumerate(METRICS):
        for h,u in enumerate(SOURCES):
            group=np.bincount(d.K-1,d.targ)
            C=np.bincount(d.K-1,d.targ*d.actual)/UNIT/group
            S=np.bincount(d.K-1,d.targ*full_cent[a,h])/group
            m=max(0.,v2[a,0]-2*cross[a,h,0]+h2[a,h])
            optk=full(group,m,S,C,np.zeros(M))[-1]
            opts=full(d.targ,m,full_cent[a,h],d.actual/UNIT,np.zeros(d.n))[-1]
            assert opts<optk+1.e-7 and opts<=product[a,h,0]+1.e-7
            for k,f in enumerate(names):
                v=product[a,h,k]
                firstfull=min(product[a,h,:3].min(),product[a,h,5:].min())
                tied=names.index(f.replace('effects_','effects_full_',1)) if k in (3,4) else 0
                rows.append(dict(state=st,metric=j,model=f,source=u,steps=steps,extra_bill=fee if h==2 else 0.,
                 bill=bill[k],prob_complete=reach[k],weight_variance=tau[k],mu2=v2[a,0],H2=h2[a,h],J2=v2[a,k+1],
                 JH=cross[a,h,k+1],V0=first[a,k],variance=expected[a,h,k],product=v,minimum_H=bill[k]*oracle[a,k],
                 full_K_oracle=optk,full_segment_oracle=opts,center_gain=1.-v/product[a,0,k],
                 vs_paired_or_uniform=1.-v/product[a,h,tied],vs_complete_menu=1.-v/firstfull,
                 vs_complete_centers=1.-v/min(product[a,:2,:3].min(),product[a,:2,5:].min()),
                 vs_optimal_K=1-v/optk,vs_optimal_segment=1-v/opts))
    return rows
def main():
    DEST.mkdir(exist_ok=True,parents=True)
    tr=Segments('train').attach();d=Segments('test').attach()
    rows=[]
    for st in MODELS:
        inputs(st,tr)
        collect(st,d)
        vals=analyze(st,d)
        for v in vals:
            if v['model']=='effects_512' and v['metric']!='diagonal':
                print(st,v['metric'],v['source'],np.round([100*v[k] for k in ('center_gain','vs_paired_or_uniform','vs_complete_centers','vs_optimal_K','vs_optimal_segment')],4))
        rows+=vals
    write_table(DEST/'results.csv',rows)
if __name__=='__main__':main()
