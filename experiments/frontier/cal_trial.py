"""Fixed-price fitting. All costs count cold inference. Labels before purchase are oracle-only."""
from cal_plan import *
CODE=('cal_plan.py','cal_features.py','cal_trial.py','quotas.py','utils.py','corpus.py')
def deps():
    out=inputs()
    files=[ROOT/a for a in CODE]+[FEATURES/k for k in ('train.npz','grad.npz','objectives.npy','test.npz')]
    files+= [RAW/(f+'.json') for f in ('train','test','extra','causal_check')]
    out.update({a.relative_to(ROOT).as_posix():hash_of(a) for a in files})
    return out
def phase_label(phase):
    return {0:'unit',1:'develop',2:'confirm'}[phase]
def path(phase,fam,i,level):
    return HOME/phase_label(phase)/f'{fam}-{i}-{level}.npz'
def load_plan(fam,i,level,phase=2):
    with np.load(path(phase,fam,i,level)) as a:return dict(a)
def fast(plan,ranks,obj,gr,verify=False):
    # Offline sufficient-statistic replay, with no change of design after observing a label.
    # The independent audit and the live CPU experiment gather only the actually purchased rows.
    y=[];z=[];v=[]
    for a in range(0,len(ranks),32):
        ix=ranks[a:a+32]
        w,fee,h=plan.draw(ix,verify)
        y.append((w@obj).reshape(len(ix),G,H))
        z.append(w@gr)
        v.append(fee)
    return np.concatenate(y),np.concatenate(z),np.concatenate(v)
def metadata(plan,result,head=None):
    y,z,v=result
    row=plan.meta()
    row.update(nominal=float(np.mean(v[:,0])),tokens=float(np.mean(v[:,1])),
        padded_tokens=float(np.mean(v[:,2])),dense=float(np.mean(v[:,3])),
        minvalue=float(y.min()),maxvalue=float(y.max()))
    if head is not None:
        g,reg=MENU[head]
        row.update(head=head,bins=g,ridge=reg)
    return row
def dev_scores(y,a):
    vals=np.stack([model(y,*s) for s in MENU])
    score=a[0][0]+predict(vals,a[1][0])
    return vals,score
def get_x():
    return np.load(FEATURES/'objectives.npy',mmap_mode='r').reshape(-1,G*H),read('grad')['blocks']
def aux(plan):
    return dict(n=plan.n,beta=plan.beta,alpha=plan.alpha,weight=plan.weight)
def stage(phase):
    assert phase in (1,2)
    out=HOME/phase_label(phase);out.mkdir(parents=True,exist_ok=True)
    c=Catalog(Segments('train'))
    start=time.perf_counter()
    S=DEVS if phase==1 else TRIALS
    fp=deps()
    if (out/'manifest.json').exists():
        assert read_json(out/'manifest.json')['deps']==fp
    else:write_json(out/'manifest.json',dict(deps=fp,seed=SEED,phase=phase,streams=S,units=UNIT/3))
    ranks=c.ranks(phase,S);c.validate_ranks(ranks)
    perm=out/'ranks.npz'
    if perm.exists():
        with np.load(perm) as z:assert np.array_equal(z['ranks'],ranks)
    else:save(perm,ranks=ranks,seed=SEED,phase=phase,streams=np.arange(S))
    if phase==2:
        frozen=read_json(HOME/'lock.json')
        assert fp==frozen['deps']
        for file,digest in frozen['selection'].items():assert hash_of(HOME/file)==digest
        choices=frozen['choices']
        assert set(choices)==set(FAMILIES+ORACLES)
        tasks=[(k,choices[k]['config'],t) for t in LEVELS for k in FAMILIES+ORACLES]
        grad=sufficient(c)
        special={k:truth_plan(c,grad,k=='known_full') for k in ORACLES}
    else:
        tasks=[(k,i,MAIN) for k in FAMILIES for i in range(6)]
        a=average(read('test'));special={}
    obj,gr=get_x()
    summaries=[];development=[]
    completed={}
    for j,(fam,i,level) in enumerate(tasks):
        tic=time.perf_counter()
        plan=Plan(c,fam,i,level,special.get(fam))
        p=path(phase,fam,i,level)
        if p.exists():
            r=load_plan(fam,i,level,phase)
            for field,array in aux(plan).items():assert np.array_equal(array,r[field])
            y,z,fee,idx=r['objective'],r['derivative'],r['fees'],r['eta_index']
            seconds=float(r['seconds'])
            plan.seconds=float(r['setup'])
        else:
            y,z,fee=fast(plan,ranks,obj,gr)
            idx=(dev_scores(y,a)[0] if phase==1 else model(y,*MENU[choices[fam]['head']]))
            seconds=time.perf_counter()-tic
            save(p,**aux(plan),objective=y,derivative=z,fees=fee,eta_index=idx,seconds=seconds,setup=plan.seconds)
        completed[p.relative_to(HOME).as_posix()]=hash_of(p)
        row=metadata(plan,(y,z,fee),None if phase==1 else choices[fam]['head'])
        row['replay_sec']=seconds
        assert np.max(abs(y[:,:,ZERO]))==0.
        if phase==1:
            vals,score=dev_scores(y,a)
            assert np.array_equal(idx,vals)
            for k,(g,reg) in enumerate(MENU):
                development.append(dict(family=fam,config=i,head=k,bins=g,ridge=reg,nll=score[k].mean(),
                                        sd=score[k].std(ddof=1),padded=plan.cost,tokens=fee[:,1].mean()))
        else:assert np.array_equal(idx,model(y,*MENU[choices[fam]['head']]))
        summaries.append(row)
        print(phase,j+1,'of',len(tasks),fam,i,level,'sec',round(seconds,3),'elapsed',round(time.perf_counter()-start,1),flush=True)
    write_table(out/'runs.csv',summaries)
    for p in [out/'runs.csv',out/'manifest.json',perm]:completed[p.relative_to(HOME).as_posix()]=hash_of(p)
    if phase==2:
        write_json(out/'integrity.json',dict(files=completed,selection=hash_of(HOME/'lock.json')))
        return
    write_table(out/'scores.csv',development)
    completed['develop/scores.csv']=hash_of(out/'scores.csv')
    choice={f:min((row for row in development if row['family']==f),key=lambda r:r['nll']) for f in FAMILIES}
    leader=min(BASIC,key=lambda k:choice[k]['nll'])
    complete=min(FAMILIES[:2],key=lambda k:choice[k]['nll'])
    for f,base in zip(ORACLES,('full','residual')):
        choice[f]=dict(config=0,head=choice[base]['head'],inherits=base)
    write_json(HOME/'lock.json',dict(choices=choice,leader=leader,complete=complete,
                selection=completed,deps=fp,levels=LEVELS,budget=MAIN,head_menu=MENU))
    print('frozen',leader,complete,choice,flush=True)
def test():
    c=Catalog(Segments('train'))
    obj,gr=get_x()
    grad=sufficient(c)
    full=read('train')
    m=read('grad')['target']
    a=average(read('test'))
    ranks=c.ranks(0,32)
    for fam in FAMILIES+ORACLES:
        st=time.perf_counter()
        special=truth_plan(c,grad,fam=='known_full') if fam in ORACLES else None
        plan=Plan(c,fam,1,MAIN,special)
        y,z,v=fast(plan,ranks,obj,gr,True)
        mu,bias,var=moments(plan,grad)
        if not plan.naive:
            assert np.allclose(mu,m)
            y1,z1,v1=fast(Plan(c,fam,1,1000,special),ranks[:1],obj,gr,True)
            assert np.max(abs(z1-m))<1.e-13 and np.max(abs(y1-full['truth']))<1.e-13
        direct=np.mean(((z-m)**2).sum(1))
        print(fam,round(time.perf_counter()-st,3),plan.cost,plan.starts,'squared bias',bias,'variance',var,'observed',direct,flush=True)
        assert np.all(np.isfinite(y)) and dev_scores(y,a)[1].shape==(len(MENU),32)
if __name__=='__main__':
    if sys.argv[1]=='test':test()
    else:stage({'develop':1,'confirm':2}[sys.argv[1]])
