"""Audit the additional trial in a separate folder. Refuse to overwrite any run or lock."""
from utils import ROOT,write_table,read_json,table,hash_of,write_json
from marginal_policy import OUT,SEQ,ARMS,P,Plan,config,UNIT,flops,W,M
_CACHE={}
from causal_audit import protocol as original,masks
from causal_data import Segments
from pathlib import Path
import argparse,numpy as np
FILES=['docs/逐位置校准约定.md','marginal_train.py','marginal_policy.py','marginal_audit.py',
       'token_calibration.py','token_bounds.py','balance_opt.py','effects_train.py','effects_measure.py',
       'audit/effects_protocol.json','audit/causal_protocol.csv','causal_audit.py','select_causal.py']
SPEC=ROOT/'audit'/'marginal_protocol.json'
def protocol(freeze=False):
    original()
    files={k:hash_of(ROOT/k) for k in FILES}
    if freeze:
        assert not (OUT/'locked.json').exists() and not list((OUT/'tune').glob('*.npz'))
        assert not (SEQ/'initial_test2.npy').exists()
        write_json(SPEC,files)
    assert read_json(SPEC)==files
def validate(z,d,stage,f,c,s,dm,full=True):
    st,m,ep,hist,ev=(z[k] for k in ('updates','marks','episodes','history','scores'))
    assert z['settings'].tolist()==list(map(str,[stage,f,c,s,*config(f,c)]))
    grid={'smoke':(64,192),'tune':(P.MAIN,)}.get(stage,P.GRID)
    assert m.shape==(len(grid),15) and st.shape[1]==14 and ep.shape[1]==15 and hist.size==0
    assert all(np.isfinite(x).all() for x in [st,m,ep,hist,ev])
    assert np.array_equal(m[:,0],grid) and np.array_equal(m[:,4],m[:,1]*1.e-9)
    assert np.array_equal(st[:,1],np.cumsum(st[:,3])) and np.array_equal(st[:,2],np.cumsum(st[:,4]))
    assert len(st)==m[-1,3] and len(ep)==m[-1,2] and st[-1,1]==ep[:,4].sum()
    assert np.allclose(m[0,7]+np.cumsum(st[:,11]),st[:,13],rtol=1.e-10,atol=1.e-9)
    assert (st[:,9:12]>=0).all() and (st[:,9]<st[:,11]+1.e-10).all() and (st[:,10]==0).all()
    assert (st[:,12]==0).all()
    assert np.all(np.diff(m[:,3])>0) and np.all(np.diff(m[:,6])>=0)
    ids=ep[:,0].astype(int)
    k,h,t=ep[:,1:4].T
    assert np.array_equal(k,d.K[ids]) and np.all((1<=h)&(h<=k))
    assert np.array_equal(t,np.minimum(d.L[ids],W*h))
    assert np.array_equal(ep[:,4],flops(t.astype('i8')))
    assert np.all(ep[:,5]>0) and ep[:,6].min()>0 and ep[:,6].max()<=1+1.e-11
    assert not (ep[:,7:][np.arange(M)>=h[:,None]]!=0).any()
    if f=='marginal_full':assert (k==h).all()
    plan=Plan(d,f,c,s,_CACHE)
    for v in m:
        cap,spent,num,step=map(int,v[:4])
        assert 0<=cap*UNIT-spent<plan.maxcost and np.array_equal(st[step-1,:3],[cap,spent,num])
        assert abs(st[step-1,-1]-v[5])<1.e-8
    if dm is None:assert len(ev)==0 and not m[:,8:].any()
    else:
        test,long,hard=dm
        assert ev.shape==(len(m),test.N,4)
        assert ev[:,:,[1,3]].min()>=0 and ev[:,:,[1,3]].max()<=1.
        for a,v in zip(ev,m):
            sc=np.array([a[:,0].mean(),a[:,1].mean(),a[:,2].mean(),a[long,0].mean(),a[hard,0].mean()],float)
            assert np.max(abs(sc-v[10:]))<1.e-7
            assert abs(v[9]-(.4*sc[0]+.15*(sc[2:].sum()-np.log(sc[1]))))<1.e-12
    begin=np.r_[0,st[:-1,2].astype(int)]
    total=np.add.reduceat((ep[:,7:]*d.valid[ids]).sum(1),begin)
    assert np.max(abs(total-1.))<1.e-10

    if full:
        paid=used=0
        for j,row in enumerate(st):
            assert row[7]==P.rate(plan.lr,plan.schedule,paid/UNIT)
            v=np.column_stack(plan.sample(int(row[0])*UNIT-paid))
            n=len(v)
            assert n==row[4] and np.max(abs(v-ep[used:used+n]))<1.e-11
            assert row[3]==v[:,4].sum() and row[5]==v[:,3].sum() and row[6]==len(np.unique(v[:,3]))
            assert n==min(plan.batch,(int(row[0])*UNIT-paid)//plan.maxcost)
            paid+=int(row[3]);used+=n
        assert used==len(ep) and paid==m[-1,1]
    return dict(paid_flops=int(m[-1,1]),units=m[-1,1]/UNIT,steps=len(st),segments=len(ep),
           train_sec=m[-1,5],eval_sec=m[:,8].sum(),control_sec=0.,valid=int(ep[:,3].sum()))

def choose(cells):
    assert len(cells)==len(ARMS)*P.CELLS
    result={}
    for f in ARMS:
        group=[r for r in cells if r['family']==f]
        assert sorted(map(int,(v['cell'] for v in group)))==list(range(P.CELLS))
        result[f]=int(min(group,key=lambda x:(float(x['criterion']),int(x['cell'])))['cell'])
    return result
def select():
    protocol()
    assert not (OUT/'locked.json').exists() and not (SEQ/'initial_test2.npy').exists()
    assert len(list((OUT/'tune').glob('*.npz')))==P.CELLS*len(ARMS)*len(P.SEED_DEV)
    d=Segments('train')
    dm=masks('pilot2')
    rows=[];cells=[]
    for f in ARMS:
        for c in range(P.CELLS):
            marks=[]
            batch,lr,schedule,a=config(f,c)
            base=dict(family=f,cell=c,batch=batch,lr=lr,schedule=schedule,parameter=a)
            for s in P.SEED_DEV:
                p=OUT/'tune'/f'{f}-{c:02d}-{s}.npz'
                with np.load(p) as z:
                    validate(z,d,'tune',f,c,s,dm,False)
                    fields=z['mark_cols'].tolist()
                    marks.append(z['marks'][0])
                rows.append(dict(**base,seed=s,sha256=hash_of(p),**dict(zip(fields,marks[-1]))))
            cells.append(dict(**base,**dict(zip(fields,np.mean(marks,0)))))
    lock=choose(cells)
    write_table(OUT/'tuning_by_seed.csv',rows)
    write_table(OUT/'tuning.csv',cells)
    write_json(OUT/'locked.json',dict(protocol=hash_of(SPEC),raw=hash_of(OUT/'tuning_by_seed.csv'),
                  summary=hash_of(OUT/'tuning.csv'),primary='marginal',strong='marginal_full',choices=lock))
    for f,c in lock.items():
        print([r for r in cells if r['family']==f and r['cell']==c])
def locked():
    protocol()
    lock=read_json(OUT/'locked.json')
    assert lock['protocol']==hash_of(SPEC) and lock['raw']==hash_of(OUT/'tuning_by_seed.csv')
    assert lock['summary']==hash_of(OUT/'tuning.csv') and lock['choices']==choose(table(OUT/'tuning.csv'))
    return lock
def audit(stage):
    lock=locked() if stage!='smoke' else None
    d=Segments('train')
    dm=None if stage in ('time','smoke') else masks('pilot2' if stage=='tune' else 'test2')
    rows=[]
    if stage=='tune':
        shas={f"{v['family']}-{int(v['cell']):02d}-{v['seed']}.npz":v['sha256'] for v in table(OUT/'tuning_by_seed.csv')}
    for s in dict(smoke=[3323],tune=P.SEED_DEV,confirm=P.SEED_TEST,time=P.SEED_TIME)[stage]:
        for f in ARMS:
            cells=[0,47] if stage=='smoke' else range(P.CELLS) if stage=='tune' else [lock['choices'][f]]
            for c in cells:
                path=OUT/stage/f'{f}-{c:02d}-{s}.npz'
                digest=hash_of(path)
                if stage=='tune':assert digest==shas[path.name]
                with np.load(path) as z:row=validate(z,d,stage,f,c,s,dm)
                rows.append(dict(file=path.name,sha256=digest,**row))
        print(stage,s,len(rows),flush=True)
    assert len(list((OUT/stage).glob('*.npz')))==len(rows)
    write_table(ROOT/'audit'/f'marginal_{stage}.csv',rows)
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('stage',choices=['freeze','smoke','select','tune','confirm','time'])
    stage=a.parse_args().stage
    if stage=='freeze':protocol(True)
    elif stage=='select':select()
    else:audit(stage)
