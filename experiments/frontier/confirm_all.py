"""Launch the three frozen 512 confirmation collections together, without changing their training code.
Only the equal first-maximum implementation on a continuous CPU float32 row is optionally faster.
Use 'validate' after all selection locks and original testinit. No test-time hyperparameter changes.
"""
import argparse,time,traceback
import numpy as np
from utils import write_json,read_json,hash_of,ROOT
import causal_train as ct
import effects_train as et
import marginal_train as mt
from score_exact import equal_score,EX
SEQ=ct.SEQ
CHECK=EX/'initial_exact.json'
def checks():
    import causal_audit as a,effects_audit as b,marginal_audit as c
    deps=[ROOT/x for x in ('confirm_all.py','score_exact.py','causal_train.py','effects_train.py','marginal_train.py')]
    deps+=[EX/'preferred.json',SEQ/'initial_test2.npy']
    for u,folder in ((a,SEQ),(b,et.OUT),(c,mt.OUT)):
        u.protocol();assert u.locked()['choices']
        deps.append(folder/'locked.json')
    preferred=read_json(EX/'preferred.json')
    assert preferred['source']==hash_of(ROOT/'score_exact.py') and preferred['selected'] in (0,1)
    return preferred['selected'],{p.relative_to(ROOT).as_posix():hash_of(p) for p in deps}
def sequence():
    mods=(ct,et,mt)
    groups=[u.jobs('confirm') for u in mods]
    assert list(map(len,groups))==[312,48,48]
    # Preserve the order inside each independent pre-randomized list. Interleave for load balancing.
    todo=sorted((((j+.5)/len(g),i,k) for i,g in enumerate(groups) for j,k in enumerate(g)))
    out=[(mods[i],*k) for _,i,k in todo]
    assert len(set(out))==408
    for mod,g in zip(mods,groups):
        assert [(f,c,s) for u,f,c,s in out if u==mod]==g
    return out
def main():
    arg=argparse.ArgumentParser()
    arg.add_argument('action',choices=['validate','run','list'])
    arg.add_argument('--shard',nargs=2,type=int,default=[0,1])
    args=arg.parse_args()
    option,checksums=checks()
    grid=ct.P.GRID
    jobs=sequence()
    if args.action=='list':
        for j,(u,f,c,s) in enumerate(jobs):print(j,u.__name__,f,c,s)
        return
    if args.action=='validate':
        d=ct.Segments('test2').attach()
        base=np.load(SEQ/'initial_test2.npy')
        t0=time.perf_counter()
        observed=equal_score(ct.model.models()[1],d,1,True)
        assert np.array_equal(observed,base)
        write_json(CHECK,dict(deps=checksums,chosen=option,size=list(base.shape),jobs=len(jobs),seconds=time.perf_counter()-t0,
                 unequal=int(np.sum(observed!=base)),max_diff=float(np.max(abs(observed-base)))))
        print('all initial scores match',base.shape,len(jobs),flush=True)
        return
    verify=read_json(CHECK)
    assert verify['deps']==checksums and verify['unequal']==0 and option==verify['chosen']
    if option==1:ct.score=equal_score
    i,n=args.shard;assert 0<=i<n
    for root in (SEQ,et.OUT,mt.OUT):(root/'confirm').mkdir(parents=True,exist_ok=True)
    tr=ct.Segments('train').attach()
    d=ct.Segments('test2').attach()
    masks=ct.setup(d)
    for f in ('uniform','joint'):
        _,net=ct.model.models()
        opt=ct.optimizer(net,.001)
        plan=ct.P.Plan(tr,f,2,1777)
        ct.update(net,opt,tr,plan,0,256*ct.UNIT)
    et.warm(tr);mt.warm(tr)
    for j in range(i,len(jobs),n):
        u,f,c,s=jobs[j]
        dst=(SEQ if u==ct else u.OUT)/'confirm'
        if (dst/f'{f}-{c:02d}-{s}.npz').exists():continue
        tic=time.perf_counter()
        print('begin',j,u.__name__,f,c,s,flush=True)
        try:u.run('confirm',tr,d,masks,f,c,s,grid)
        except Exception:
            with (dst/f'failed-{f}-{c:02d}-{s}.txt').open('a') as log:traceback.print_exc(file=log)
            raise
        print('end',j,round(time.perf_counter()-tic,2),flush=True)
if __name__=='__main__':main()
