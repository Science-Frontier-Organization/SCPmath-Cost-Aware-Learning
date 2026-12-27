"""Read only finished observations. No model forward/backward, drawing, tuning or holdout scoring."""
import argparse, csv, hashlib, json, sys, platform, importlib.metadata as meta
from collections import Counter
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
if not __debug__:raise RuntimeError("Run without -O")
def sha(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def load(p):return json.loads(p.read_text(encoding="utf-8"))
def rows(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def emit(path,z):
    with path.open('x',encoding='utf-8',newline='\n') as f:json.dump(z,f,ensure_ascii=False,indent=2,allow_nan=False)
def write(path,rs):
    with path.open('x',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rs[0]))
        w.writeheader()
        w.writerows(rs)
def scan(src,dest):
    sys.path.insert(0,str(src))
    import causal_policy as P, policy as L, effects_policy as E, marginal_policy as M
    import causal_audit as ca, effects_audit as ea, marginal_audit as ma, lm_audit as la
    from chain import flops, UNIT
    from causal_data import Segments
    from corpus import ROOT
    if ROOT!=src:raise ValueError('wrong source root')
    # Only protocol hashes and already recorded scores are used. Do not instantiate any new Plan.
    ca.protocol();ea.protocol();ma.protocol()
    lm=la.chosen()
    R=src/'results'
    assert not (R/'causal/initial_test2.npy').exists()
    assert not any((R/q/'locked.json').exists() for q in ('causal','causal/effects','causal/marginal'))
    train=Segments('train')
    dev,long,hard=ca.masks('pilot2')
    done=[];todo=[];summary=[];anchors={}
    def record(key,path,stage,kind,check,**info):
        row=dict(id=key,path=path.relative_to(src).as_posix(),sha256=sha(path),
                 bytes=path.stat().st_size,kind=kind,stage=stage,verification=check,**info)
        done.append(row)
        return row
    for stage in ['tune','confirm']:
        directory=R/'lm'/stage
        ver=rows(src/'audit'/f'lm_{stage}.csv')
        assert {p.name for p in directory.glob('*.npz')}=={v['file'] for v in ver}
        for v in ver:
            p=directory/v['file']
            f,c,s=p.stem.split('-')
            if stage=='confirm':assert int(c)==lm['choices'][f]
            d=record(f'lm/{stage}/{p.stem}',p,stage,'lm','frozen replay + SHA256',family=f,cell=int(c),seed=int(s))
            assert d['sha256']==v['sha256']
    # Descriptive point estimates only. No resampling and no model or checkpoint selection here.
    test,lg,hg=la.masks('test')
    main={}
    for fam,cell in lm['choices'].items():
        group=[];cost=[]
        for seed in L.CONFIRM_SEEDS:
            with np.load(R/'lm/confirm'/f'{fam}-{cell:02d}-{seed}.npz',allow_pickle=False) as z:
                k=np.flatnonzero(z['marks'][:,0]==4096).item()
                a=z['scores'][k].astype('f8')
                group.append([a[:,0].mean(),a[:,1].mean(),a[:,2].mean(),a[lg,0].mean(),a[hg,0].mean()])
                cost.append(z['marks'][k,[1,3]])
        mean=np.mean(group,0)
        vals=np.exp(mean);vals[1]=mean[1]
        main[fam]=dict(family=fam,cell=cell,runs=len(group),paid_blocks=float(np.mean(cost,0)[0]),
                       steps=float(np.mean(cost,0)[1]),**dict(zip(['ppl','accuracy','tail_ppl','long_ppl','hard_ppl'],vals)))
    for f,x in main.items():
        for ref in dict.fromkeys([lm['strong'],'thin','full']):
            b=main[ref]
            x['worst_vs_'+ref]=max((1-x[k]/b[k] if k=='accuracy' else x[k]/b[k]-1)
                         for k in ['ppl','accuracy','tail_ppl','long_ppl','hard_ppl'])
    plans=(('causal',P.FAMILIES,P.config,588841),('effects',E.ARMS,E.config,3011472),
           ('marginal',M.ARMS,M.config,5509178))
    for name,fams,config,order_seed in plans:
        loc='causal'+('' if name=='causal' else '/'+name)
        pool=R/loc/'tune'
        entries=[(f,c,s) for s in P.SEED_DEV for c in range(P.CELLS) for f in fams]
        expected={f'{f}-{c:02d}-{s}.npz' for f,c,s in entries}
        assert {p.name for p in pool.glob('*.npz')}<=expected
        for idx,j in enumerate(np.random.default_rng(order_seed).permutation(len(entries))):
            f,c,s=entries[j]
            p=pool/f'{f}-{c:02d}-{s}.npz'
            key=f'{name}/tune/{p.stem}'
            item=dict(family=f,cell=c,seed=s,order=idx,config=list(config(f,c)))
            if not p.exists():
                todo.append(dict(id=key,path=p.relative_to(src).as_posix(),kind=name,stage='tune',**item))
                continue
            with np.load(p,allow_pickle=False) as z:
                mark,ep,st,sc,h=(z[k] for k in ['marks','episodes','updates','scores','history'])
                assert z['settings'].tolist()==['tune',f,str(c),str(s),*map(str,config(f,c))]
                assert all(np.isfinite(v).all() for v in [mark,ep,st,sc,h])
                assert mark.shape==(1,15) and sc.shape==(1,dev.N,4) and ep.shape[1]==15 and st.shape[1]==14
                m=mark[0];a=sc[0]
                assert 0<=P.MAIN*UNIT-m[1]<flops(np.array([512],dtype=np.int64))[0] and m[0]==P.MAIN
                assert int(m[3])==len(st) and m[2]==len(ep) and m[1]==ep[:,4].sum()==st[:,3].sum()
                assert np.array_equal(st[:,1],st[:,3].cumsum()) and np.array_equal(st[:,2],st[:,4].cumsum())
                ix=ep[:,0].astype(int)
                assert ix.min()>=0 and ix.max()<train.n and np.array_equal(ep[:,1],train.K[ix])
                assert np.all((ep[:,2]>=1)&(ep[:,2]<=ep[:,1]))
                assert np.array_equal(ep[:,3],np.minimum(train.L[ix],ep[:,2]*64))
                assert np.array_equal(ep[:,4],flops(ep[:,3].astype('i8')))
                assert np.all(ep[:,5]>0) and np.all((ep[:,6]>=0)&(ep[:,6]<=1+1e-8))
                assert np.all(ep[:,7:][np.arange(8)>=ep[:,2,None]]==0)
                vals=np.array([a[:,0].mean(),a[:,1].mean(),a[:,2].mean(),a[long,0].mean(),a[hard,0].mean()],float)
                assert np.max(abs(m[10:]-vals))<1e-7 and abs(m[9]-(.4*vals[0]+.15*(vals[2:].sum()-np.log(vals[1]))))<1e-12
                if name=='effects':assert h.shape==(len(st),3)
                if name=='marginal':assert not h.size
                summary.append(dict(id=key,train_s=m[5],evaluation_s=m[8],units=m[1]/UNIT,steps=len(st),
                                    tokens=ep[:,3].sum(),eval_rows=len(a),batches=st[:,6].sum()))
                if f not in anchors:
                    n=int(st[0,4])
                    anchors[f]=dict(id=key,kind=name,**item,loss=st[0,8],lr=st[0,7],
                        selection=ep[:n,:7].tolist(),coefficients=ep[:n,7:].tolist())
            record(key,p,'tune',name,'arrays+costs+settings+dev marks+SHA256',**item)
    home=R/'calibration';lock=load(home/'lock.json')
    assert all(sha(src/k)==v for k,v in lock['deps'].items())
    for st,n in [('develop',64),('confirm',512)]:
        verify=rows(home/f'verification-{st}.csv')
        seen=set()
        for x in verify:
            f,c,t=x['family'],int(x['config']),int(x['level'])
            p=home/st/f'{f}-{c}-{t}.npz'
            assert p not in seen and abs(float(x['gather_err']))<1e-10 and abs(float(x['moment_err']))<1e-10
            seen.add(p)
            with np.load(p,allow_pickle=False) as z:
                assert z['objective'].shape==(n,8,41) and z['derivative'].shape==(n,8)
                assert z['eta_index'].shape==((12,n,8) if st=='develop' else (n,8))
                assert all(np.isfinite(z[k]).all() for k in z.files)
            record(f'calibration/{st}/{p.stem}',p,st,'calibration','analytic audit + arrays + SHA256',
                   family=f,config=c,level=t,streams=n,seed_root=911251)
        assert seen=={p for p in (home/st).glob('*.npz') if p.name!='ranks.npz'}
    scopes=['lm/tune','lm/confirm','causal/tune','causal/effects/tune','causal/marginal/tune',
            'calibration/develop','calibration/confirm']
    failed=[p.relative_to(src).as_posix() for d in scopes for p in (R/d).iterdir()
            if p.name.startswith('failed-') or p.suffix=='.part']
    count=Counter((r['kind']+'/'+r['stage']) for r in done)
    assert len(done)==2297 and len(todo)==1045 and len(anchors)==15
    assert not failed and len(set(r['id'] for r in done+todo))==len(done)+len(todo)
    assert len({r['path'] for r in done+todo})==len(done)+len(todo)
    assert (R/'lm/locked.json').is_file()
    # Interleave three already randomized lists at their original fractional positions.
    pending=[]
    for i,label in enumerate(['causal','effects','marginal']):
        g=[q for q in todo if q['kind']==label]
        pending.extend(((j+.5)/len(g),i,q) for j,q in enumerate(g))
    todo=[q for _,_,q in sorted(pending)]
    slots=[dict(seed=s,kind=k,slots=m,resolve='locked.json:choices') for s in P.SEED_TEST
           for k,m in [('causal',13),('effects',2),('marginal',2)]]
    assert sum(r['slots'] for r in slots)==408
    smoke={k:len(list((R/k/'smoke').glob('*.npz'))) for k in ['lm','causal','causal/effects','causal/marginal']}
    misc=[f.relative_to(src).as_posix() for f in (src/'audit').glob('*.log') if b'Traceback' in f.read_bytes()]
    tasks=[
      ['tune512',1045,1045,'CUDA','explicit jobs, incomplete only'],
      ['confirm512',408,408,'CUDA','24 seeds, 17 unique choices after selection'],
      ['testinit',1,1,'CPU','locked test2 initialization'],
      ['initial_exact',1,1,'CPU','predeclared first-maximum equivalence check'],
      ['cal_holdout',1,1,'CUDA','frozen model test2, no fitting'],
      ['scatter',3,3,'CUDA+CPU','causal, initial, reset64'],
      ['time64',52,52,'serial CPU','4 paired seeds x 13'],
      ['time512',204,204,'serial CPU','12 paired seeds x 17, one interleaved schedule'],
      ['timecal',24,24,'serial CPU','12 paired orders x 2'],
      ['catalog_tune',24,24,'serial CPU','2 seeds x 2 arms x 6 execution layouts'],
      ['catalog_census',1,1,'serial CPU','shared reference, once'],
      ['catalog_pairs',64,96,'serial CPU','16 seeds x 4–6 deduplicated layouts'],
      ['prior_tune',24,24,'serial CPU','2 seeds x 2 arms x 6 execution layouts'],
      ['prior_pairs',64,96,'serial CPU','16 seeds x 4–6 deduplicated layouts']]
    numbers=[sum(z[j] for z in tasks) for j in (1,2)]
    assert numbers==[1916,1980]
    audit=dest/'local_audit';audit.mkdir(parents=True,exist_ok=True)
    emit(dest/'completed_tasks.json',dict(schema=1,counts=dict(count),total=len(done),
       terminal_failed=failed,other_diagnostic_logs_with_tracebacks=sorted(misc),
       separate_smoke_outputs=smoke,historical_training_excluded=[144,30],
       policy='No successful artifact may be overwritten. Source logs, previous failures and negative results retained.',
       tasks=done))
    emit(dest/'pending_tasks.json',dict(schema=1,scope='Frozen protocol only. Postprocessing, verification, bootstrap and reports are stages, not additional fits.',
       units_min_max=numbers,n_training_fits=1453,n_tune=1045,n_confirm=408,
       groups=[dict(group=t[0],minimum=t[1],maximum=t[2],backend=t[3],unit=t[4]) for t in tasks],
       sealed='test2',guards=['causal/locked','effects/locked','marginal/locked','calibration/lock'],
       timing_seeds=dict(lm=list(range(1301,1305)),causal=list(P.SEED_TIME),calibration=list(range(12)),
                  catalog_tune=[4201,4202],catalog=list(range(4301,4317))),
       confirm_slots=slots,tune_jobs=todo))
    emit(audit/'cpu_first_steps.json',anchors)
    emit(audit/'source_environment.json',dict(os=platform.platform(),python=sys.version,libs={k:meta.version(k) for k in ('torch','numpy','sentencepiece')},cpu='AMD Ryzen 7 255',threads=1))
    write(audit/'causal_existing.csv',summary)
    write(audit/'lm_fixed4096.csv',list(main.values()))
    print(count,'remaining',Counter(q['kind'] for q in todo),'formal units',numbers,'logs with tracebacks',len(misc))
    print('confirmed independent runs',len(L.CONFIRM_SEEDS),lm['primary'],main[lm['primary']],lm['strong'],main[lm['strong']])
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--source',type=Path,default=HERE/'project/frontier')
    a.add_argument('--out',type=Path,required=True)
    opts=a.parse_args();opts.out.mkdir(parents=True,exist_ok=True)
    scan(opts.source.resolve(),opts.out.resolve())
