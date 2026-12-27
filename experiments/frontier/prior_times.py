"""Cross-check pre-selected prior timing results via primary gradients, in a separate process."""
from prior_execute import *
from catalog_times import intervals,torch
from catalog_execute import DEST as ORIGINAL
def prepare():
    from adam_exact import cache,ROOT as REF
    d=Segments('test')
    ps=prices();live=d.valid>0
    G=cache();assert live.sum()==len(G)
    rows=[];weights=[];theory=[]
    with np.load(ROOT_RUN/'scatter_causal.npz') as z:
        centered=z['all_fine_centered']
        group=z['all_fine_group']
    for arm in ARMS:
        sch=Proposed(d,arm,ps[arm])
        p=sch.p
        assert np.array_equal(p.g,group)
        p.moments(centered)
        V=p.residual(sch.beta) if sch.nested else p.raw
        work=float((sch.n*p.prices['expected']).sum())
        x=dict(policy=arm,expected=work)
        for m,name in enumerate(('identity','diagonal','direction','offset')):
            v=risk(V[m],sch.n,p.N)
            extra=sch.raw['penalty']@V[m,np.arange(len(p.K)),p.K-1] if sch.nested else 0.
            x[name]=v;x['extra_'+name]=extra
        theory.append(x)
        for seed in SEEDS:
            lens,coef,r,planned,paid=sch.draw(seed,False,True)
            used=np.arange(M)*W<lens[:,None]
            h=coef*d.L[:,None]*used
            weights.append(h[live])
            rows.append([arm,seed,planned/UNIT,paid/UNIT,int(lens.sum()),int(r)])
    v=theory[0]['identity']+theory[0]['extra_identity']
    assert theory[1]['identity']>theory[2]['identity']>v>theory[3]['identity']
    with np.load(REF/'state.npz') as z:truth=z['g']
    co=torch.tensor(np.stack(weights),dtype=torch.float64)
    targets=torch.zeros((len(co),G.shape[1]),dtype=torch.float64)
    for k in range(0,len(G),128):
        targets.addmm_(co[:,k:k+128],torch.tensor(G[k:k+128],dtype=torch.float64))
        if k%2048==0:print(k,flush=True)
    serialize(DEST/'replay.npz',values=np.array(rows),reference=targets.numpy(),weights=co.numpy(),truth=truth,
              names=['policy','seed','planned','paid','valid','rescue'],source=hash_of('prior_execute.py'))
    write_table(DEST/'expected.csv',theory)
    write_json(DEST/'replay.json',dict(source=hash_of(__file__),raw=hash_of(DEST/'replay.npz'),expected=hash_of(DEST/'expected.csv')))
def report():
    ps=prices();todo,get=tasks()
    lock=read_json(DEST/'replay.json')
    assert lock['raw']==hash_of(DEST/'replay.npz') and lock['expected']==hash_of(DEST/'expected.csv')
    with np.load(DEST/'replay.npz') as z:
        assert z['source'].item()==hash_of('prior_execute.py')
        refs={(r[0],int(r[1])):(g,np.array(r[2:],float)) for r,g in zip(z['values'],z['reference'])}
        census=z['truth']
    truth,_=load_one(ORIGINAL/'census.npz')
    truth=truth.astype(float)
    err=np.linalg.norm(truth-census)/np.linalg.norm(census)
    assert err<1.e-4
    tuning=table(DEST/'tune.csv')
    paired=table(DEST/'paired.csv')
    for stage,rows in (('tune',tuning),('paired',paired)):
        for r in rows:
            x=[r['policy']]+[str(int(float(r[k]))) for k in ('seed','pad','tile')]
            path=DEST/stage/('_'.join(x)+'.npz')
            assert hash_of(path)==r['sha']
    expected={r['policy']:r for r in table(DEST/'expected.csv')}
    arms={};records=[];stats=[]
    def key(item):return '_'.join(map(str,item))
    for item in todo:
        a,pad,b=item
        label=key(item)
        rs=[]
        for s in SEEDS:
            path=DEST/'paired'/f'{a}_{s}_{pad}_{b}.npz'
            g,v=load_one(path)
            saved=next(x for x in paired if x['sha']==hash_of(path))
            ref,bill=refs[a,s]
            assert np.max(abs(bill-np.array([v[k] for k in ('planned','paid','valid','rescue')])))<1.e-9
            rel=np.linalg.norm(g-ref)/np.linalg.norm(ref)
            assert rel<1.e-4
            mse=np.sum((g-truth)**2)
            assert abs(float(saved['mse'])-mse)<1.e-10
            for k,x in v.items():
                if k!='policy':assert float(saved[k])==x
            assert int(v['seed'])==s and v['policy']==a
            r=dict(**v,mse=mse,gradient_replay_rel=rel,once=v['seconds']+v['setup_once'],
                   throughput_cost=v['seconds']/v['valid'])
            rs.append(r);records.append(dict(**r,arm=label,order=saved['order']))
        v=arms[label]={k:np.array([x[k] for x in rs]) for k in rs[0] if k!='policy'}
        avg={k:x.mean() for k,x in v.items() if k!='seed'}
        ex=expected[a]
        stats.append(dict(arm=label,**avg,expected_mse=ex['identity'],
                upper_mse=float(ex['identity'])+float(ex['extra_identity']),max_replay_rel=v['gradient_replay_rel'].max(),
                pooled_tokens_sec=v['valid'].sum()/v['seconds'].sum(),stage_fraction=v['draw_sec'].sum()/v['seconds'].sum(),
                total_rescue=int(v['rescue'].sum())))
    assert len(records)==len(paired)
    comp=[(key(get('prior',0)),key(get(a,0)),'chosen') for a in ARMS[1:]]
    q=key(get('prior',1)),key(get('easier',1))
    if q not in [v[:2] for v in comp]:comp.append((*q,'no_padding'))
    out,crit=intervals(arms,comp)
    for r in out:
        if r['measure'] in ('seconds','paid','charged','once'):
            print(r['kind'],r['baseline'],r['measure'],np.round([r[k] for k in ('gain','lo','hi','holm_family')],6))
    cost={a:sum(float(z['seconds']) for z in tuning if z['policy']==a) for a in ('prior','equal')}
    for name,rr in [('validated',records),('summary',stats),('ratios',out)]:write_table(DEST/f'{name}.csv',rr)
    write_json(DEST/'stats.json',dict(critical=crit,checks=len(records),source=hash_of(__file__),replay=lock,
               census_error=err,dev_seconds=cost,paired=hash_of(DEST/'paired.csv')))
if __name__=='__main__':
    {'prepare':prepare,'report':report}[sys.argv[1]]()
