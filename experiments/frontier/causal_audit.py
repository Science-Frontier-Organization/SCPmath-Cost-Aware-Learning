"""Read-only validation of the lengths, weights and RNG traces in the 512-position experiment."""
from pathlib import PureWindowsPath
import numpy as np,argparse
import causal_policy as P
from chain import UNIT,flops,solver
from causal_data import M,Segments,SEQ
from utils import ROOT,table,read_json,hash_of,write_table

def protocol():
    for r in table(ROOT/'audit'/'causal_protocol.csv'):
        p=PureWindowsPath(r['Path'])
        key=p.parts[p.parts.index('frontier')+1:]
        assert hash_of(ROOT.joinpath(*key))==r['Hash'].lower()
def masks(split):
    d=Segments(split)
    th=np.quantile(np.load(SEQ/'initial_pilot2.npy')[:,0],.75)
    hard=np.load(SEQ/f'initial_{split}.npy')[:,0]>=th
    long=d.story_lengths>=512
    assert min(long.sum(),hard.sum())>5
    return d,long,hard
def policy_replay(d,plan,history,st,ep):
    j=used=paid=done=last=0
    for ix,row in enumerate(st):
        assert row[7]==P.rate(plan.lr,plan.schedule,paid/UNIT)
        if plan.adaptive and done>=64 and used-last>=64:
            rec=history[j];j+=1
            assert rec.shape==(4+2*M+3*M*M,) and np.all(rec[:3]==[ix,used,done])
            last=used
            a,b,c,e,h=np.split(rec[4:],[M,M+M*M,M+2*M*M,2*M+2*M*M])
            q,beta,D=(f.reshape(M,M) for f in (b,c,h))
            mode={'history':'full_only','residual':'continue_only','joint':'joint','raw':'joint'}[plan.name]
            w0,q0,_,_=solver(d.P,e,D,plan.cost,rec[3],.25,mode)
            assert np.max(abs(a-(1-plan.a)-plan.a*w0))<1.e-10
            assert np.max(abs(q-(1-plan.a)-plan.a*q0))<1.e-10
            assert (q>=.25-1.e-9).all() and np.max(np.diff(q,axis=1))<1.e-9
            assert np.min(beta)>=0 and np.max(beta)<=3
            assert np.max(abs(np.diag(beta)-1))<1.e-9
            if plan.name in ('history','raw'):assert (beta==1.).all()
            plan.pr=a[d.K-1]
            plan.cdf=P.cdf(d,plan.pr)
            plan.q=q;plan.beta=beta
        # The calibration sufficient statistics were already recorded; plan.adapt is empty.
        # Reconstruct the exact menu from those records, and rerun the independent RNG.
        assert plan.adapt.completed==0
        v=np.column_stack(plan.sample(int(row[0])*UNIT-paid))
        n=len(v)
        assert n==row[4] and np.max(abs(v-ep[used:used+n]))<1.e-11
        assert row[3]==v[:,4].sum() and row[5]==v[:,3].sum() and row[6]==len(np.unique(v[:,3]))
        completed=v[:,1]==v[:,2]
        if plan.adaptive:
            done+=completed.sum()
            assert row[12]==v[completed,3].sum()
        else:assert row[12]==row[10]==0
        paid+=int(row[3]);used+=n
    assert j==len(history) and used==len(ep) and paid==st[-1,1]

def validate(z,tr,stage,f,c,s,dm=None,replay=False):
    st,m,ep,history,log=(z[k] for k in ('updates','marks','episodes','history','scores'))
    assert z['settings'].tolist()==list(map(str,[stage,f,c,s,*P.config(f,c)]))
    assert all(np.isfinite(x).all() for x in [st,m,ep,history,log])
    assert m.shape[1]==15 and st.shape[1]==14 and ep.shape[1]==15
    assert z['mark_cols'].tolist()[9:]==['criterion','ce','acc','tail_ce','long_ce','hard_ce']
    grid=(P.MAIN,) if stage=='tune' else P.GRID
    assert np.array_equal(m[:,0],grid)
    assert np.array_equal(m[:,4],m[:,1]*1.e-9)
    assert np.array_equal(st[:,1],np.cumsum(st[:,3])) and np.array_equal(st[:,2],np.cumsum(st[:,4]))
    assert m[-1,1]==st[-1,1]==ep[:,4].sum() and len(ep)==m[-1,2]==st[-1,2] and m[-1,3]==len(st)
    assert np.allclose(m[0,7]+np.cumsum(st[:,11]),st[:,13],rtol=1.e-10,atol=1.e-9)
    assert (st[:,9:12]>=0).all() and (st[:,9:11].sum(1)<st[:,11]+1.e-8).all()
    assert np.all(np.diff(m[:,3])>0) and np.all(np.diff(m[:,6])>=0)
    ids=ep[:,0].astype(int)
    k,h,t=ep[:,1:4].T
    assert np.array_equal(k,tr.K[ids]) and np.all((1<=h)&(h<=k))
    assert np.array_equal(t,np.minimum(tr.L[ids],64*h))
    assert np.array_equal(ep[:,4],flops(t.astype('i8')))
    assert np.all(ep[:,5]>0) and np.min(ep[:,6])>=0 and np.max(ep[:,6])<=1+1.e-10
    assert not (ep[:,7:][np.arange(M)>=h[:,None]]!=0).any()
    plan=P.Plan(tr,f,c,s)
    for v in m:
        cap,spent,num,step=map(int,v[:4])
        assert 0<=cap*UNIT-spent<plan.maxcost and np.array_equal(st[step-1,:3],[cap,spent,num])
        assert abs(st[step-1,-1]-v[5])<1.e-8
    if dm is None:assert len(log)==0 and not m[:,8:].any()
    else:
        d,long,hard=dm
        assert log.shape==(len(m),d.N,4)
        cols=log[:,:,[1,3]]
        assert np.min(cols)>=0 and np.max(cols)<=1.
        for a,v in zip(log,m):
            sc=np.array([a[:,0].mean(),a[:,1].mean(),a[:,2].mean(),a[long,0].mean(),a[hard,0].mean()],float)
            assert np.max(abs(sc-v[10:]))<1.e-7
            assert abs(v[9]-(.4*sc[0]+.15*(sc[2:].sum()-np.log(sc[1]))))<1.e-12
    if replay:policy_replay(tr,plan,history,st,ep)
    return dict(paid_flops=int(m[-1,1]),units=m[-1,1]/UNIT,steps=len(st),segments=len(ep),
                train_sec=m[-1,5],eval_sec=m[:,8].sum(),calibrations=len(history),valid=int(ep[:,3].sum()))
def locked():
    from select_causal import choose
    protocol()
    lock=read_json(SEQ/'locked.json')
    assert lock['protocol']==hash_of(ROOT/'audit'/'causal_protocol.csv')
    assert lock['source']==hash_of(ROOT/'select_causal.py')
    assert lock['audit']==hash_of(__file__)
    for k,b in [('raw_table','tuning_by_seed.csv'),('summary','tuning.csv')]:
        assert lock[k]==hash_of(SEQ/b)
    check=choose(table(SEQ/'tuning.csv'))
    for k,v in check.items():assert v==lock[k]
    return lock
def main(stage):
    lock=locked()
    seeds=dict(tune=P.SEED_DEV,confirm=P.SEED_TEST,time=P.SEED_TIME)[stage]
    dm=None if stage=='time' else masks('pilot2' if stage=='tune' else 'test2')
    tr=Segments('train')
    names=P.FAMILIES if stage=='tune' else list(lock['choices'])
    h={f"{r['family']}-{int(r['cell']):02d}-{r['seed']}.npz":r['sha256'] for r in table(SEQ/'tuning_by_seed.csv')}
    checks=[]
    for s in seeds:
        for f in names:
            for c in (range(P.CELLS) if stage=='tune' else [lock['choices'][f]]):
                p=SEQ/stage/f'{f}-{c:02d}-{s}.npz'
                dg=hash_of(p)
                if stage=='tune':assert h[p.name]==dg
                with np.load(p) as z:res=validate(z,tr,stage,f,c,s,dm,True)
                checks.append(dict(file=p.name,sha256=dg,**res))
        print(stage,s,'checked',len(checks),flush=True)
    assert len(list((SEQ/stage).glob('*.npz')))==len(checks)
    write_table(ROOT/'audit'/f'causal_{stage}.csv',checks)
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('stage',choices=('tune','confirm','time'))
    main(a.parse_args().stage)
