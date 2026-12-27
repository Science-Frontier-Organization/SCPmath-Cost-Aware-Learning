"""Paired bootstrap of test scores. One sample of 512 optimizers crossed with one sample of stories."""
from cal_audit import *
import stats_pair as s
NAMES=FAMILIES+ORACLES+('identity','census')
BASE=BASIC+('identity','census')
NB=6000
def sketch(cross,a):
    b=a['base']
    C=np.column_stack([cross.ew@b,*[(cross.ew[:,h]@b[h,0])/d for h,d in zip(cross.masks,cross.denoms)]])
    A=[]
    for key,wt in zip(('ce','accuracy','tail'),(cross.ew,)*3):
        A.append(wt@a[key].reshape(len(b),-1))
    for h,d in zip(cross.masks,cross.denoms):
        A.append((cross.ew[:,h]@a['ce'][h].reshape(h.sum(),-1))/d[:,None])
    return C,np.ascontiguousarray(np.stack(A,axis=2).transpose(1,0,2))
def values(idx,cross,b,t,sk):
    U=idx+np.arange(G)*H
    assert U.min()>=0 and U.max()<H*G and len(U)==cross.sw.shape[1]
    per=b+np.stack([predict(idx,z) for z in t],-1)
    chosen,ix=np.unique(U.ravel(),return_inverse=True)
    bit=np.zeros((len(idx),len(chosen)))
    bit[np.arange(len(idx))[:,None],ix.reshape(idx.shape)]=1.
    freq=cross.sw@bit
    boot=sk[0]+np.einsum('ij,jik->ik',freq,sk[1][chosen])
    return per.mean(0),per,boot
def compare(est,arms,lock,active):
    pairs=s.contrasts_for(NAMES,LEVELS,NAMES,MAIN)
    crit,r,detail,absval,exact=s.inference(NAMES,LEVELS,est,MAIN,('residual',lock['leader']),pairs)
    cuts=[];net=[]
    def best(name,ref,t,test):
        rr=[(active[name,c],c) for c in LEVELS if comparetab[name,c,ref][test]<=t]
        return min(rr) if rr else (None,None)
    def first(sets,k):
        f=[(X[k][0],name,X[k][1]) for name,X in sets.items() if X[k][0]!=None]
        return min(f) if f else (None,None,None)
    def gain(a,b):
        if a is None or b in (None,0):return None
        return 1-a/b
    comparetab={(row['method'],row['cap'],row['reference']):row for row in r if row['band']=='simultaneous' and row['target']==MAIN}
    for ref in NAMES:
        for t in s.CUTS:
            allcost={}
            for f in NAMES:
                allcost[f]=tmp=[best(f,ref,t,k) for k in ('lo','D','hi')]
                z=dict(reference=ref,threshold=t,family=f)
                for k,(pay,tag) in zip(('possible','point','certified'),tmp):
                    z[k+'_tag']=tag if f not in ('identity','census') else (pay if pay==0 else (None if pay==None else 1000))
                    z[k]=pay
                cuts.append(z)
            for group,pool in [('complete',FAMILIES[:2]+('census',)),('sampling',BASIC+('census',)),('all',BASE)]:
                other={f:allcost[f] for f in pool}
                prices=allcost['residual']
                lb,pt,ub=[first(other,i) for i in range(3)]
                net.append(dict(reference=ref,threshold=t,pool=group,possible=prices[0][0],point=prices[1][0],
                   certified=prices[2][0],opp_possible=lb[0],opp_point=pt[0],opp_certified=ub[0],
                   possible_name=lb[1],point_name=pt[1],certified_name=ub[1],lower_saving=gain(prices[2][0],lb[0]),
                   point_saving=gain(prices[1][0],pt[0]),upper_saving=gain(prices[0][0],ub[0]),zero_confirmed=int(ub[0]==0)))
    return crit,dict(risk=r,metrics=detail,absolute=absval,sign=exact,thresholds=cuts,net=net,runs=arms)
def head(f,c,lock,optimal):
    if f=='identity':return np.full((TRIALS,G),ZERO,np.uint8)
    if f=='census':return np.broadcast_to(optimal,(TRIALS,G))
    return load_plan(f,lock['choices'][f]['config'],c)['eta_index']
def check(a,idx,seed=983391):
    # Compare the compressed per-bin bootstrap to brute force crossed evaluation.
    n=min(30,len(a['base']))
    a={k:(v[:n] if v.ndim else v) for k,v in a.items()}
    a['long']=np.arange(n)%3==0;a['hard']=np.arange(n)%4==0
    u=s.Cross(len(idx),a['long'],a['hard'],nboot=90,seed=seed)
    v=values(idx,u,*average(a),sketch(u,a))
    group=[]
    for y in idx:
        D=np.stack([a[k][:,np.arange(G),y].sum(1) for k in ('ce','accuracy','tail')],1)
        group.append(D+a['base'])
    ref=u.estimate(np.stack(group))
    return max(np.max(abs(l-r)) for l,r in zip(v,ref))
def test():
    rng=np.random.default_rng([SEED,192])
    a=read('extra')
    worst=0.
    for i in range(8):worst=max(worst,check(a,rng.integers(H,size=(25,G),dtype=np.uint8),111+i))
    print('independent compressed score check',worst)
    assert worst<1.e-12
def report():
    lock=validate()
    a=read('test2')
    b,t=average(a)
    ds=read('train')
    opt=ds['opt']
    d=Segments('train')
    full=d.cost.sum()/UNIT
    runs=table(HOME/'confirm'/'runs.csv')
    ver=table(HOME/'verification-confirm.csv')
    active={(z['family'],int(z['level'])):float(z['paid']) for z in runs}
    grad={(z['family'],int(z['level'])):z for z in ver}
    cross=s.Cross(TRIALS,a['long'],a['hard'],NB,SEED+3)
    st=time.perf_counter()
    sk=sketch(cross,a)
    shape=(len(NAMES),len(LEVELS))
    estimates=np.empty(shape+(5,)),np.empty(shape+(TRIALS,5)),np.empty(shape+(NB,5))
    arms=[];models=[]
    for i,f in enumerate(NAMES):
        for j,c in enumerate(LEVELS):
            idx=head(f,c,lock,opt)
            vals=values(idx,cross,b,t,sk)
            if f in ('identity','census'):
                active[f,c]=full if f=='census' else 0.
                if j:assert np.array_equal(vals[2],estimates[2][i,0])
            for k in range(3):estimates[k][i,j]=vals[k]
            if f in ('identity','census') and j:continue
            g=grad.get((f,c),{})
            arm=dict(family=f,tag=c if f not in ('identity','census') else (1000 if f=='census' else 0),
                paid=active[f,c],fraction=active[f,c]/full,forward_GF=active[f,c]*UNIT/3.e9,
                mean_nll=vals[0][0],train_excess=np.mean(predict(idx,ds['truth'])-predict(opt,ds['truth'])),
                variance=g.get('variance'),bias2=g.get('bias2'),mse=g.get('mse'),**dict(zip(s.METRICS,s.levels(vals[0]))))
            arms.append(arm)
            for q in range(G):
                count=np.bincount(idx[:,q],minlength=H)
                models.append(dict(family=f,tag=arm['tag'],bin=q,mean=GRID[idx[:,q]].mean(),sd=GRID[idx[:,q]].std(),
                    **{'count_'+str(k):val for k,val in enumerate(count)}))
        print('bootstrap',f,round(time.perf_counter()-st,2),flush=True)
    crit,data=compare(estimates,arms,lock,active)
    out=HOME/'report'
    crit.update(primary_method='residual',reference=lock['leader'],long=int(cross.lb.sum()),hard=int(cross.hb.sum()),
                hard_threshold=float(a['threshold']),stories=len(a['long']),streams=TRIALS,grid=LEVELS,main=MAIN,
                train_census=full,grid_optimum=GRID[opt],identity_nll=b[0],bootstrap_seed=SEED+3,
                source=hash_of(__file__),test=hash_of(FEATURES/'test2.npz'),lock=hash_of(HOME/'lock.json'))
    write_json(out/'summary.json',crit)
    for k,v in data.items():write_table(out/(k+'.csv'),v)
    write_table(out/'heads.csv',models)
    s.save_cross(out,cross,estimates,names=NAMES,levels=LEVELS)
    print([r for r in data['risk'] if r['band']=='primary'])
    for r in data['net']:
        if r['reference']==lock['leader'] and r['pool']=='all':print(r)
if __name__=='__main__':{'test':test,'run':report}[sys.argv[1]]()
