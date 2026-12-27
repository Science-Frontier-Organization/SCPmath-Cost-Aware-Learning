"""Read-only structural and policy replay checks. No network and no change to input files."""
from pathlib import Path
import argparse
import numpy as np
import policy as P
from corpus import ROOT,OUT,Stories,W
from utils import table,read_json,hash_of,write_table
from select_lm import audit_protocol
R=OUT/'lm'
BLOCK=3*(3*(2*W*(64*192+3*64*172)+2*64*W*(W+1))+2*W*64*512)
def chosen():
    audit_protocol()
    lock=read_json('lm/locked.json')
    assert lock['source']==hash_of(ROOT/'select_lm.py')
    assert lock['raw_table']==hash_of(R/'tuning_by_seed.csv')
    assert lock['summary']==hash_of(R/'tuning.csv')
    costs=table('lm/tuning.csv')
    assert len(costs)==18*len(P.FAMILIES)
    for f,c in lock['choices'].items():
        best=min((r for r in costs if r['family']==f),key=lambda r:float(r['tune_score']))
        assert int(best['cell'])==c
    return lock
def masks(name):
    d=Stories(name)
    hard=np.load(R/f'initial_{name}.npy')[:,0]>=np.quantile(np.load(R/'initial_dev.npy')[:,0],.75)
    long=d.lengths>=512
    return d,long,hard

def validate(z,tr,stage,fam,cell,seed,dm=None,policy_replay=True):
    st,m=z['updates'],z['marks']
    ep,b=z['episodes'],z['blocks']
    history=z['history']
    log=z['scores']
    sel=[stage,fam,str(cell),str(seed),*map(str,P.config(fam,cell))]
    assert z['settings'].tolist()==sel
    for v in [st,m,ep,b,history,log]:assert np.isfinite(v).all()
    assert (m[:,0]==(P.DEV if stage=='tune' else P.MILESTONES)).all()
    assert np.all(m[:,4]==m[:,1]*BLOCK)
    assert m[-1,1]==len(b)==st[:,3].sum()==ep[:,2].sum()
    assert len(ep)==m[-1,2]==st[:,4].sum()
    assert (ep[:,1]==tr.counts[ep[:,0].astype(int)]).all()
    assert (st[:,1]==np.cumsum(st[:,3])).all()
    assert (st[:,2]==np.cumsum(st[:,4])).all()
    assert (st[:,7:9]>=0).all() and (st[:,7:9].sum(1)<st[:,9]+1.e-8).all()
    assert np.allclose(st[:,10],m[0,7]+st[:,9].cumsum(),rtol=1.e-9)
    assert np.all(np.diff(m[:,3])>0) and len(st)==m[-1,3]
    plan=P.Plan(tr,fam,cell,seed)
    for row in m:
        cap,paid,n,step=map(int,row[:4])
        assert 0<=cap-paid<plan.maxcost and (st[step-1,:3]==[cap,paid,n]).all()
        assert abs(st[step-1,10]-row[5])<1.e-9
    if dm is None:
        assert len(log)==0 and not m[:,8:].any()
    else:
        d,long,hard=dm
        assert log.shape==(len(m),d.N,4)
        for v,row in zip(log,m):
            comp=np.array([v[:,0].mean(),v[:,1].mean(),v[:,2].mean(),v[long,0].mean(),v[hard,0].mean()],float)
            assert np.max(abs(comp-row[10:]))<1.e-7
            assert abs(row[9]-(.4*comp[0]+.15*(comp[2:].sum()-np.log(comp[1]))))<1.e-12
            assert np.min(v[:,[1,3]])>=0 and np.max(v[:,[1,3]])<=1
    if policy_replay:
        # Replay the complete RNG stream and all decisions with the online statistics
        # logged at their update step. No post-hoc checkpoint or test input drives sampling.
        paid=n=j=0
        for i,row in enumerate(st):
            if j<len(history) and history[j,0]==i:
                rec=history[j]
                plan.grid_beta=rec[3:8]
                plan.grid_q[1:]=rec[13:]
                j+=1
            assert row[6]==P.rate(plan.lr,plan.schedule,paid)
            ids,w,info=plan.sample(int(row[0])-paid)
            assert len(ids)==row[3] and len(info[0])==row[4]
            cut=slice(paid,paid+len(ids))
            assert (b[cut,0]==ids).all() and np.max(abs(b[cut,1]-w))<1.e-13
            paid+=len(ids)
            v=np.column_stack(info[:5])
            assert abs(v-ep[n:n+len(v)]).max()<1.e-13
            n+=len(v)
        assert j==len(history) and paid==len(b) and n==len(ep)
    return dict(paid=len(b),train_sec=m[-1,5],evaluation_sec=m[:,8].sum(),
                steps=len(st),observations=len(ep),calibrations=len(history))
def main():
    args=argparse.ArgumentParser()
    args.add_argument('stage',choices=('tune','confirm','time'))
    args.add_argument('--skip-replay',action='store_true')
    a=args.parse_args()
    lock=chosen()
    tr=Stories('train')
    seeds=dict(tune=P.TUNE_SEEDS,confirm=P.CONFIRM_SEEDS,time=range(1301,1305))[a.stage]
    dm=None if a.stage=='time' else masks('dev' if a.stage=='tune' else 'test')
    checks=[]
    hashes={f"{r['family']}-{int(r['cell']):02d}-{r['seed']}.npz":r['sha256'] for r in table('lm/tuning_by_seed.csv')}
    for seed in seeds:
        for fam in P.FAMILIES:
            for cell in (range(18) if a.stage=='tune' else [lock['choices'][fam]]):
                p=R/a.stage/f'{fam}-{cell:02d}-{seed}.npz'
                sha=hash_of(p)
                if a.stage=='tune':assert hashes[p.name]==sha
                with np.load(p) as z:
                    vals=validate(z,tr,a.stage,fam,cell,seed,dm,not a.skip_replay)
                checks.append(dict(file=p.name,sha256=sha,**vals))
        print('checked',len(checks),flush=True)
    assert len(list((R/a.stage).glob('*.npz')))==len(checks)
    if not a.skip_replay:write_table(ROOT/'audit'/f'lm_{a.stage}.csv',checks)
if __name__=='__main__':main()
