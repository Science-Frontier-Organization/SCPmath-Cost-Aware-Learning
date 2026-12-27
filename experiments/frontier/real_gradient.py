"""Empirical frozen-model comparisons using sufficient statistics of full-parameter gradients."""
import numpy as np,math
from utils import write_table,write_json,weighted_corr,ratio,best
from corpus import OUT,W,Stories
from allocation import full,joint,criterion
from policy import free_product
from synthetic import tail_rule
TARGET=OUT/'grad'
STATES=[0,1024,2048,4096]
METHODS=[]
CUTS=[]
ALLOCS=[]
DETAIL=[]
SUMMARY=[]
BP=[]
DP=[]
RAW=[]
B=4096

def exact(t,z,cross,bias,hdata,st):
    K=z['counts']
    L=z['lengths']
    maxk=K.max()
    j=np.arange(maxk)
    k,nf=np.unique(K,return_counts=True)
    gidx=np.searchsorted(k,K)
    n=len(K)
    p=nf/n
    def grouped(v):
        return np.bincount(gidx,v,minlength=len(p))/nf
    C=K.mean()
    mean= z['mean_sum'].sum((1,2))/n**2
    real=np.minimum(W,np.maximum(L[:,None]-j*W,0))
    assert (real.sum(1)==L).all()
    data={}
    for index,label in enumerate(z['metrics'].tolist()):
        mat=z['dot'][index]
        g2=mat.sum((1,2))
        m=mean[index]
        V=g2.mean()-m
        bucketS=grouped(g2)
        assert V>0
        normc=weighted_corr(K,g2)
        dirval=z['direction'].sum(1)
        tail=(L>=512)
        Q=K>0
        w,_,price,reference=full(p,m,bucketS,k/2,k/2)
        def add(method,cost,var,bs=0.,oracle='no',audit_q=None):
            # Compare expected work and fixed numbers of fresh IID stories.
            nround=int(np.floor(B/cost+1.e-9))
            assert var>=-1.e-7 and bs>=-1.e-8
            METHODS.append(dict(state=t,metric=label,method=method,oracle=oracle,mean_sq=m,variance=var,
                    bias_sq=bs,unit_blocks=cost,expected_blocks=nround*cost,rounds=nround,mse4096=var/nround+bs,
                    kappa_ratio=cost*var/(C*V),eff_vs_length_is=cost*var/reference,
                    mse_ratio4096=(var/nround+bs)/(V/int(np.floor(B/C))),
                    q=None if audit_q is None else '|'.join('%.6g'%x for x in audit_q)))
        add('full',C,V)
        add('opt_length',p@(w*k),p@(bucketS/w)-m,oracle='empirical second moments')
        for power in [.25,.5,1.]:
            raw=K.astype(float)**(-power)
            raw=raw/raw.mean()
            add(f'is_{power}',np.mean(raw*K),np.mean(g2/raw)-m)
        diagonal=np.diagonal(mat,axis1=1,axis2=2)
        inv=np.divide(L[:,None],real,where=real>0,out=np.zeros_like(diagonal))
        add('iid',1,(inv*diagonal).sum()/n-m)
        # Cyclic without replacement: exact joint inclusion by enumerating every start.
        for cnt in (1,2,4):
            s2=0.
            for nr in k:
                b=int(min(nr,cnt))
                incl=((np.arange(nr)[None,:]-np.arange(nr)[:,None])%nr<b)*nr/b
                s2+=np.sum(mat[K==nr,:nr,:nr].sum(0)*(incl.T@incl/nr))
            add(f'crop_{cnt}',np.minimum(K,cnt).mean(),s2/n-m)
        # Rhee-Glynn nested sum: E[I_j/p_j I_l/p_l]=1/max(p_j,p_l).
        for h in (1,2,4):
            prob=np.minimum(1,np.sqrt(h/(j+1)))
            coef=1./np.maximum.outer(prob,prob)
            cost=np.sum((j[None,:]<K[:,None])*prob)/n
            add(f'rr_{h}',cost,np.sum(mat.sum(0)*coef)/n-m)
        # Exact best position-only raw-gradient survival using pooled coefficients.
        total=mat.sum(0)/n
        suffix=np.array([total[a:,a:].sum() for a in range(maxk+1)])
        increments=-np.diff(suffix)
        increments[0]-=m
        spent=(K[:,None]>j).mean(0)
        # May have negative adjacent increments; pooled ratios still positive when suffix energy positive.
        qr=tail_rule(increments,spent)
        add('oracle_menu',spent@qr,increments@(1/qr),oracle='pooled trajectory variance',audit_q=qr)
        bmat=bias['gram'][index]
        for idx,h in enumerate([2,4,6],1):
            alpha=L/np.minimum(L,h*W)
            ss=(mat[:,:h,:h].sum((1,2))*alpha**2).mean()
            add(f'fixed_{h}',np.minimum(h,K).mean(),ss-bmat[idx,idx],bmat[0,0]-2*bmat[0,idx]+bmat[idx,idx])
            if h==2:
                for u in [.35,.55,.75]:
                    mbar=(u*u*bmat[0,0]+(1-u)**2*bmat[idx,idx]+2*u*(1-u)*bmat[0,idx])
                    add(f'flat_{u}',(1-u)*np.minimum(h,K).mean()+u*C,
                        u*g2.mean()+(1-u)*ss-mbar,
                        (1-u)**2*(bmat[0,0]-2*bmat[0,idx]+bmat[idx,idx]))
        summary=dict(state=t,metric=label,var=V,mean_sq=m,mean_cost=C,corr_cost_norm2=normc,
                     corr_cost_signed=weighted_corr(K,dirval),
                     long_cost=K[tail].sum()/K.sum(),long_second=g2[tail].sum()/g2.sum(),
                     long_signed=dirval[tail].sum()/dirval.sum(),
                     proposal_save=1-reference/(C*V))
        SUMMARY.append(summary)
        for h in range(1,maxk):
            tail2=mat[:,h:,h:].sum((1,2))
            pref2=mat[:,:h,:h].sum((1,2))
            crossgp=mat[:,:h,:].sum((1,2))
            long=(K>h)
            s=(K-h).clip(min=0).mean()/C
            r=tail2.mean()/V
            ids=z['keys'][:,1]>=h
            meanH=z['mean_sum'][index][np.ix_(ids,ids)].sum()/n**2
            centered=(tail2.mean()-meanH)/V
            q,eff=best(s,r,minimum=.125)
            qc,effc=best(s,centered,minimum=.125)
            rawbeta=grouped(crossgp)/np.maximum(grouped(pref2),1.e-20)
            beta=np.where(k>h,rawbeta,1.)
            tailB=grouped(tail2)
            tailB=np.maximum(0,tailB)
            tailR=np.maximum(0,bucketS-2*beta*grouped(crossgp)+beta**2*grouped(pref2))
            tailR[k<=h]=0.
            c=np.maximum(k-h,0.)
            a=k-c
            qset=np.ones(len(k))
            act=c>0
            qset[act]=free_product(c[act],tailB[act],p[act],p@a,V)
            _,_,eff_i=criterion(p,m,bucketS,a,c,tailB,np.ones(len(k)),qset)
            if h<=6:
                if h==2:
                    for u in [.35,.55,.75]:
                        add(f'ipw_{u}',C*(1-s+s*u),V*(1-r+r/u))
                wi,qi,_,fi=joint(p,m,bucketS,a,c,tailB)
                wr,qr,_,fr=joint(p,m,bucketS,a,c,tailR)
                assert fr<fi+1.e-5 and fi<=reference+1.e-5
                for pol,u,v,risk in [('raw',wi,qi,tailB),('fit',wr,qr,tailR)]:
                    bill,var,_=criterion(p,m,bucketS,a,c,risk,u,v)
                    add(f'oracle_joint_{pol}_{h}',bill,var,oracle='empirical proposal and probability',audit_q=v)
                for i in range(len(k)):
                    ALLOCS.append(dict(state=t,metric=label,h=h,K=k[i],n=nf[i],prefix=a[i],extra=c[i],
                            norm2=bucketS[i],raw=tailB[i],beta=beta[i],resid=tailR[i],
                            crit=price*c[i]*w[i]**2,w0=w[i],w=wr[i],q=qr[i],q_raw=qi[i]))
            else:
                fi=fr=np.nan
            CUTS.append(dict(state=t,metric=label,h=h,s=s,r=r,r_quota=centered,margin=s-r,
                          margin_quota=s-centered,q=q,q_quota=qc,save=1-eff,save_quota=1-effc,
                          oracle_ipw_byK=1-eff_i/(V*C),
                          oracle_joint_raw_vs_fullIS=1-fi/reference,oracle_joint_fit_vs_fullIS=1-fr/reference))
            if h<=6:
                data[label,h]=dict(s=s,r=r,q=q,eff=eff,tail=tail2)
        for lens in np.unique(K):
            mask=K==lens
            DETAIL.append(dict(state=t,metric=label,K=lens,n=mask.sum(),mean_nll=z['nll'][mask].mean(),
                               mean_norm2=g2[mask].mean(),mean_signed=dirval[mask].mean()))
    for h in range(1,7):
        for label in ['identity','diagonal','direction']:
            base=data[label,h]
            proxy=data['offset',h]
            cost=ratio(proxy['q'],base['s'],base['r'])
            DP.append(dict(state=t,h=h,metric=label,true_margin=base['s']-base['r'],
                        proxy_margin=proxy['s']-proxy['r'],true_q=base['q'],proxy_q=proxy['q'],
                        best_saved=1-base['eff'],saved_by_proxy=1-cost,regret=cost-base['eff']))
    # Paired two-sided simultaneous bootstrap for 4 states x 2 prereported cuts x 4 metrics.
    # Empirical moments reweighted by the same 512 story multiplicities at every state.
    probs=hdata
    cmean=probs@K
    for l,label in enumerate(z['metrics'].tolist()):
        crosss=cross['gram'][l]
        vv=(probs@np.diag(crosss))-np.einsum('ij,ij->i',probs@crosss,probs)
        for h in [2,4]:
            s=(probs@(K-h).clip(min=0))/cmean
            d=data[label,h]
            r=(probs@d['tail'])/vv
            BP.append(dict(state=t,h=h,metric=label,s=d['s'],r=d['r'],margin=d['s']-d['r']))
            RAW.append(s-r)

def main():
    d=Stories('probe')
    rng=np.random.default_rng(21983)
    w=rng.multinomial(d.N,np.ones(d.N)/d.N,size=6000)/d.N
    for t in STATES:
        def openz(name):
            with np.load(TARGET/f'{name}_{t}.npz') as f:return dict(f)
        exact(t,openz('probe'),openz('cross'),openz('bias'),w,d)
    y=np.stack(RAW)
    center=np.array([r['margin'] for r in BP])
    err=y.std(axis=1,ddof=1)
    cut=np.quantile(np.max(abs((y-center[:,None])/err[:,None]),axis=0),.95)
    for r,se in zip(BP,err):
        r.update(se=se,critical=cut,lo=r['margin']-cut*se,hi=r['margin']+cut*se)
        if r['metric']=='identity':print(r['state'],r['h'],np.round([r[x] for x in ('s','r','margin','lo','hi')],4))
    write_table('grad/methods.csv',METHODS)
    write_table('grad/cuts.csv',CUTS)
    write_table('grad/allocations.csv',ALLOCS)
    write_table('grad/by_length.csv',DETAIL)
    write_table('grad/states.csv',SUMMARY)
    write_table('grad/proxy.csv',DP)
    write_table('grad/margins.csv',BP)
    print('simultaneous critical',cut)
if __name__=='__main__':main()
