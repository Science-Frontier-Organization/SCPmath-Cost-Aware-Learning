"""Controlled 4 x 5 x 5 x 5 environments. Population moments, no hidden Monte Carlo."""
import numpy as np
import itertools,math
from fractions import Fraction
from functools import lru_cache
from utils import write_table,write_json,weighted_corr,pava,ratio,best
from allocation import full,joint,criterion
from policy import free_product

P=np.array([.45,.30,.15,.08,.02])
A=np.full(5,2.)
SHAPES={'A':[.95,.98,1,1.02,1.05],'B':[.7,1,1.3,2,4],
        'C':[1,2,5,12,36],'D':[1,2,8,32,768]}
PROFILES={'E':[.25,.6,1,2,6], 'F':[3,2,1,.4,.1], 'G':[1]*5,
          'H':[.1/.98]*4+[45], 'I':[.9999/.98]*4+[.005]}
DELTA=(.05,.2,.5,.8,1.)
ENVS=tuple(itertools.product(SHAPES,PROFILES,PROFILES,DELTA))
BUDGET=40960
DIM=32

def normed(x):
    return np.array(x,float)/(P@x)
def params(tag,signal,variance,delta):
    C=8*normed(SHAPES[tag])
    mu=np.zeros((5,DIM))
    mu[:,0]=normed(PROFILES[signal])
    mu[:,1]=.3*(mu[:,0]-1)
    w=normed(PROFILES[variance])
    g=P@mu
    assert np.isclose(g@g,1) and np.isclose(P@(A+C),10)
    return C,mu,w

@lru_cache(None)
def sqrt_wait(tag):
    # Set the smallest common integral time grid for this distribution.
    scales=[Fraction(str(t)) for t in SHAPES[tag]]
    pk=[Fraction(str(t)) for t in P]
    z=sum(p*k for p,k in zip(pk,scales))
    L=[2+8*s/z for s in scales]
    den=math.lcm(*(u.denominator for u in L))
    t=np.array([int(u*den) for u in L])
    cost=np.cumsum(1/np.sqrt(np.arange(1,t.max()+1)))[t-1]/den
    return den,t,1/np.sqrt(t),cost

def tail_rule(v,c):
    # v[0] includes the mean subtraction if b != target mean.
    groups=pava(v,c)
    q=np.ones(len(c))
    ref=groups[0][2]/groups[0][3]
    for i,j,a,b in groups:q[i:j]=np.sqrt((a/b)/ref)
    assert abs(q[0]-1)<1e-9 and min(q)>0 and np.max(np.diff(q))<1e-10
    return q

def exact():
    systems=[]
    panels=[]
    for key in ENVS:
        tag,signal,variance,delta=key
        meta=dict(cost=tag,signal=signal,noise=variance,delta=delta)
        C,mu,w=params(*key)
        t=mu[:,0]
        L=A+C
        g=P@mu
        m=g@g
        mu2=np.sum(mu**2,1)
        S=mu2+w
        V=P@S-m
        ideal=delta*w
        ipwd=.16*mu2+ideal
        start=.36*mu2+(1-delta)*w
        ones=np.ones(5)
        d0=V*(P@L)
        wf,_,price,F0=full(P,m,S,A,C)
        wi,qi,_,Fi=joint(P,m,S,A,C,ipwd)
        wo,qo,_,Fo=joint(P,m,S,A,C,ideal)
        strat=(P@np.sqrt(L*w))**2
        sub=np.where(delta<C/L,(np.sqrt(A*(1-delta))+np.sqrt(C*delta))**2,L)
        nested=(P@np.sqrt(w*sub))**2
        s=P@C/(P@L)
        r=P@ipwd/V
        qfix,rgain=best(s,r,minimum=.125)
        # When the only cue is non-arrival, observe successes in order.
        # Tail grouping includes the waiting increment up to each possible completion.
        spend=np.diff(np.r_[0.,L])*np.cumsum(P[::-1])[::-1]
        cond=np.sum((mu-g)**2,1)+w
        raw=P*S
        raw[0]-=m
        center=P*cond
        qr=tail_rule(raw,spend)
        qc=tail_rule(center,spend)
        hidden=(spend@qr)*(raw@(1/qr))
        cen=(spend@qc)*(center@(1/qc))
        win_cond=any(raw[j:].sum()/V<spend[j:].sum()/sum(spend)-1e-12 for j in range(1,len(P)))
        assert (hidden/d0<1-1e-10)==win_cond or abs(hidden/d0-1)<1e-9
        assert min(F0,Fi,Fo,hidden,cen,strat,nested)>0
        assert Fo<=Fi+1.e-8 and Fi<=F0+1.e-8 and F0<=d0+1.e-8 and nested<=strat+1.e-8
        systems.append(dict(**meta,cost_cv=np.sqrt(P@((L-10)**2))/10,
            last_cost_share=P[-1]*L[-1]/10,last_signal_share=P[-1]*t[-1],
            last_noise_share=P[-1]*w[-1],cost_cond_mean_corr=weighted_corr(L,t,P),
            cost_second_corr=weighted_corr(L,S,P),cost_noise_corr=weighted_corr(L,w,P),
            variance=V,unit_eff=d0,save_wait_raw=1-hidden/d0,save_wait_center=1-cen/d0,
            save_full_proposal=1-F0/d0,save_uniform_cont=1-rgain,
            save_cont_vs_proposal=1-Fi/F0,save_ideal_vs_proposal=1-Fo/F0,
            save_stratified_full=1-strat/d0,save_nested_vs_strat=1-nested/strat,
            cutoff_count=int(np.sum(ipwd<price*C*wf**2-1e-12)),s=s,r=r))
        def add(protocol,method,bill,var,bias=0.,oracle='none',weights=ones,prob=ones):
            # Equal *expected* budget via deterministic number of independent rounds.
            n=int(np.floor(BUDGET/bill+1e-10))
            panels.append(dict(**meta,protocol=protocol,method=method,oracle=oracle,unit=bill,
                trace_var=var,bias_sq=bias,n=n,expected_cost=n*bill,mse=var/n+bias,
                kappa=var*bill,variance_cost_ratio=var*bill/d0,
                proposal='|'.join(f'{x:.10g}' for x in P*weights),
                q='|'.join(f'{x:.10g}' for x in prob)))
        add('both','full',P@L,V)
        for k in (2,3,4):
            inc=(np.arange(5)<k).astype(float)
            target=(P*inc)@mu
            add('wait',f'cut{k}',spend@inc,P@(inc*S)-target@target,np.sum((target-g)**2),prob=inc)
        den,times,pr,cost=sqrt_wait(tag)
        assert BUDGET*den>=4*times.max() and np.allclose(times/den,L)
        add('wait','patience',P@cost,P@(S/pr)-m,prob=pr)
        target=(P*pr)@mu
        add('wait','patience_raw',P@cost,P@(S*pr)-target@target,np.sum((target-g)**2),prob=pr)
        add('wait','menu_ipw',spend@qr,raw@(1/qr),oracle='moments',prob=qr)
        add('wait','menu_center',spend@qc,center@(1/qc),oracle='mean+moments',prob=qc)
        # No information except the past completion state is used to *apply* a menu rule.
        half=np.array([1.,1.,.5,.5,.5])
        add('wait','fixed_ipw',spend@half,raw@(1/half),prob=half)
        add('prefix','prefix',P@A,P@start-.36*m,.16*m,prob=ones*0)
        for u in [.25,.5,.75]:
            q=ones*u
            add('prefix',f'uncorrected{u}',P@(A+C*q),P@(start*(1-q)+S*q)-m*(.6+.4*u)**2,
                m*(.4*(1-u))**2,prob=q)
            bill,var,_=criterion(P,m,S,A,C,ipwd,ones,q)
            add('prefix',f'ipw{u}',bill,var,prob=q)
        for name,w0,q0,d,oracle in [
            ('length',normed(1/np.sqrt(L)),ones,ipwd,'costs'),
            ('full_importance',wf,ones,ipwd,'moments'),
            ('best_common',ones,qfix*ones,ipwd,'moments'),
            ('best_by_group',ones,free_product(C,ipwd,P,P@A,V),ipwd,'moments'),
            ('joint_ipw',wi,qi,ipwd,'moments'),('joint_residual',wo,qo,ideal,'conditional_mean+moments')]:
            bill,var,_=criterion(P,m,S,A,C,d,w0,q0)
            add('prefix',name,bill,var,oracle=oracle,weights=w0,prob=q0)
    write_table('synth/systems.csv',systems)
    write_table('synth/exact.csv',panels)
    write_json('synth/settings.json',dict(shapes=SHAPES,profiles=PROFILES,masses=P,delta=DELTA,dim=DIM,
        grid={k:dict(scale=sqrt_wait(k)[0],ticks=sqrt_wait(k)[1]) for k in SHAPES}))
    print(len(systems),len(panels))
    for g in SHAPES:
        rows=[r for r in systems if r['cost']==g]
        print(g,[(k,round(100*np.median([r[k] for r in rows]),2)) for k in ('save_wait_raw','save_full_proposal','save_cont_vs_proposal','save_nested_vs_strat')])
if __name__=='__main__':exact()
