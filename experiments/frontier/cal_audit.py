"""Independent checks, combinatorial exact design risk and full-census regret for the head fit."""
from cal_trial import *
def validate():
    lock=read_json(HOME/'lock.json')
    assert lock['deps']==deps()
    report=read_json(HOME/'confirm'/'integrity.json')
    assert report['selection']==hash_of(HOME/'lock.json')
    for a in [lock['selection'],report['files']]:
        for file,v in a.items():assert hash_of(HOME/file)==v
    return lock
def independent(plan,r,grad,ref):
    """Check each purchase by telescoping on actual prefixes. Compute variances differently."""
    c=plan.c
    vals=np.zeros(G)
    mu=np.zeros(G)
    var=0.;padded=0;tokens=0;active=0
    for j,ids in enumerate(c.id):
        ng=c.N[j]
        k=c.K[j]
        n=plan.n[j,:k]
        pos=np.sum(r[ids,None]<n[None,:],1)
        length=c.lengths[ids]
        tokens+=np.minimum(W*pos,length).sum()
        active+=np.sum(pos>0)
        padded+=flops(W*pos).sum()
        Y=grad[ids,:k]*c.base[ids,None,None]
        if plan.naive:
            Y=Y*(length[:,None]/np.minimum(W*(np.arange(k)+1),length[:,None]))[:,:,None]/n[0]
            used=np.where(pos>0)[0]
            vals+=np.sum(Y[used,pos[used]-1],0)
            counts=np.r_[ng,n]-np.r_[n,0]
            A=np.concatenate([np.zeros((ng,1,G)),Y],axis=1)
            mu+=counts@A.mean(0)
            if ng>1:
                # Subtract row and column marginals of the full random permutation cost matrix.
                centered=A-A.mean(0)
                centered-=(centered*counts[None,:,None]/ng).sum(1,keepdims=True)
                var+=np.sum(centered**2*counts[None,:,None])/(ng-1)
        else:
            x=Y*plan.beta[j,None,:k,None]
            full=Y[:,-1]
            mu+=full.mean(0)
            for h in range(k):
                idx=pos>h
                pred=0 if h==0 else x[:,h-1]
                delta=x[:,h]-pred
                assert np.sum(idx)==n[h]
                vals+=delta[idx].mean(0)
                if ng>1:
                    V=np.var(full-pred,axis=0,ddof=1).sum()
                    var+=V*(1/n[h]-1/(n[h-1] if h else ng))
    assert abs(padded/UNIT-plan.cost)<1.e-8 and active==plan.starts
    return vals,mu,float(np.sum((mu-ref)**2)),var,tokens
def design_audit(phase,lock):
    c=Catalog(Segments('train'))
    grad=sufficient(c)
    stats=read('train')
    ref=read('grad')['target']
    obj,gr=get_x()
    opt=predict(stats['opt'],stats['truth'])
    special={k:truth_plan(c,grad,k=='known_full') for k in ORACLES}
    out=HOME/phase_label(phase)
    if phase==1:base,t=average(read('test'));scores_dev=table(out/'scores.csv')
    with np.load(out/'ranks.npz') as f:
        ranks=f['ranks']
        assert np.array_equal(c.ranks(phase,len(ranks)),ranks)
    runs=table(out/'runs.csv')
    assert len(runs)==(6*len(FAMILIES) if phase==1 else len(LEVELS)*len(FAMILIES+ORACLES))
    rows=[];selections=[];mx=0.
    for j,r in enumerate(runs):
        fam,i,l=r['family'],int(r['config']),int(r['level'])
        if phase==2:assert i==lock['choices'][fam]['config']
        p=Plan(c,fam,i,l,special.get(fam))
        assert p.cost==float(r['paid']) and p.starts==int(r['starts'])
        a=load_plan(fam,i,l,phase)
        for k,x in aux(p).items():assert np.array_equal(x,a[k])
        t0,bias,var=moments(p,grad)
        # One distinct stream for each plan, stress sampled endpoints against an alternate derivation.
        q=(37*j+11)%len(ranks)
        single=ranks[q]
        hit,mu,b2,v,tok=independent(p,single,grad,ref)
        dx=max(np.max(abs(hit-a['derivative'][q])),np.max(abs(mu-t0)),abs(b2-bias),abs(v-var))
        assert dx<1.e-12 and tok==a['fees'][q,1],(fam,l,dx)
        w,bill,h=p.draw(single[None],True)
        assert np.array_equal(bill[0],a['fees'][q])
        ix=np.flatnonzero(w[0])
        y=(w[0,ix]@obj[ix]).reshape(G,H)
        err=np.max(abs(y-a['objective'][q]))
        assert err<1.e-12
        mx=max(dx,mx,err)
        if phase==1:
            ii=np.stack([model(a['objective'],*h) for h in MENU])
            assert np.array_equal(ii,a['eta_index'])
            nll=base[0]+predict(ii,t[0])
            for k in range(len(MENU)):
                row=scores_dev[j*len(MENU)+k]
                assert row['family']==fam and int(row['config'])==i and int(row['head'])==k
                assert abs(float(row['nll'])-nll[k].mean())<1.e-12
                selections.append((fam,float(row['nll']),i,k))
        else:
            k=lock['choices'][fam]['head']
            ii=model(a['objective'],*MENU[k])
            assert np.array_equal(ii,a['eta_index'])
            nll=predict(ii,stats['truth'])-opt
            assert np.min(nll)>-1.e-12
        mse=np.sum((a['derivative']-ref)**2,1)
        rows.append(dict(family=fam,config=i,level=l,cost=p.cost,bias2=bias,variance=var,mse=bias+var,
                    observed=mse.mean(),obs_se=mse.std(ddof=1)/np.sqrt(len(mse)),min_coefficient=np.min(p.weight),
                    excess=nll.mean() if phase==2 else None,excess_se=nll.std(ddof=1)/np.sqrt(len(mse)) if phase==2 else None,
                    stream=q,gather_err=err,moment_err=dx))
    if phase==1:
        for fam in FAMILIES:
            s=min((z for z in selections if z[0]==fam),key=lambda z:z[1])
            w=lock['choices'][fam]
            assert s[2:]==(w['config'],w['head'])
        for tribe,key in [(BASIC,'leader'),(FAMILIES[:2],'complete')]:
            assert lock[key]==min(tribe,key=lambda f:lock['choices'][f]['nll'])
    write_table(HOME/('verification-'+phase_label(phase)+'.csv'),rows)
    print(phase,len(rows),'plans residual',mx,'grid optimum',opt,flush=True)
if __name__=='__main__':
    selection=validate()
    for ph in (1,2):design_audit(ph,selection)
