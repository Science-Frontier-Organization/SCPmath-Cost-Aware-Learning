"""Local read-only validation of raw files, test chronology, counters, policies and strata."""
from archive import *
from design import *
import numpy as np,collections,datetime as dt
def compare(r,v,eps=2.e-7):
    assert np.allclose(r,v,rtol=eps,atol=eps,equal_nan=False),(r,v)
def check_trial(job,d,choice,raw,sig):
    stage,dom,L,arm,c,seed=job
    assert raw['job']==list(job) and raw['K']==d['K'] and raw['protocol']==d['protocol']
    assert raw['lock']==sig
    if stage=='test':
        assert raw['workers']==1 and raw['env']==parse(OUT/'timer_env.json')
        assert choice['pick'][dom][arm]==c
    env=raw['env']
    assert env['fp']=='highest' and not env['tf32'] and env['deterministic']
    assert env['math_sdp'] and not env['flash_sdp'] and not env['efficient_sdp']
    a=Plan(arm,L,c,seed)
    trace=raw['trace']
    draws=np.array([s[-1] for s in trace],dtype='i8')
    n=len(trace);batch=a.batch
    assert draws.shape==(n,batch,3)
    rng=a.rng.random((n,batch,3))
    compare(draws[:,:,2],np.floor(rng[:,:,2]*BINS['train']),0.)
    hist=raw['history']
    cuts=[0]+[r['n']//batch for r in hist]+[n]
    assert sorted(cuts)==cuts and max(cuts)==n
    complete_per_step=(draws[:,:,1]==G[draws[:,:,0]]).sum(1)
    def simulated(w,q,u,v):
        g=(rng[u:v,:,0]>=P[0]*w[0]).astype(int)
        h=((rng[u:v,:,1,None]<np.asarray(q)[g]) & (BLOCKS<G[g,None])).sum(-1)
        compare(g,draws[u:v,:,0],0.)
        compare(h,draws[u:v,:,1],0.)
    simulated(a.w,a.q,cuts[0],cuts[1])
    for j,r in enumerate(hist):
        z=cuts[j+1]
        assert a.adapt and r['complete']==sum(complete_per_step[:z]) and r['complete']>=12
        assert z-cuts[j]>=12
        simulated(r['w'],r['q'],z,cuts[j+2])
    sizes=draws[:,:,1]*(L//8)
    charges={'flops':flop(sizes).sum(1),'tokens':sizes.sum(1),'causal_flops':flop(sizes,False).sum(1)}
    charges.update(dict(zip(['seconds','sampling','calibration','proxy_seconds','input_cpu_submit','cuda_span'],
                            np.array([s[:-1] for s in trace]).T)))
    caps=thresholds(L,d['K'])
    assert set(raw['marks'])==({'F100'} if stage=='dev' else set(caps))
    z=raw['marks']['F100']['steps']
    law=raw['rule'];last=[q for q in hist if q['n']<=z*batch]
    compare(law['w'],last[-1]['w'] if last else a.w)
    compare(law['q'],last[-1]['q'] if last else a.q)
    compare(law['beta'],last[-1]['b'] if last else a.beta)
    assert law['n']==z*batch
    with np.load(path(job),allow_pickle=False) as f:
        assert f['params'].shape==(61920,)
        for label,mark in raw['marks'].items():
            j=mark['steps']
            t,cap=caps[label]
            assert mark['unit']==t and mark['cap']==cap and mark[t]<=cap<mark[t]+mark['next_charge']
            if j<n:assert charges[t][j]==mark['next_charge']
            for k,v in charges.items():compare(v[:j].sum(),mark[k],1.e-9)
            compare(raw['setup']+mark['seconds']+mark['terminal_plan'],mark['train_total'],1.e-9)
            y=f['rows_'+str(j)].astype('f8')
            assert y.shape[:2]==(2,BINS[stage]) and np.isfinite(y).all()
            compare([mark[k] for k in ['ce','accuracy','tail_ce','tail_acc','long_ce','long_acc']],
                    list(y[:,:,:4].mean((0,1)))+list(y[1,:,:2].mean(0)))
    return float(raw['experiment_seconds'])
def when(s):return dt.datetime.fromisoformat(s).timestamp()
def verify(lengths,final=True):
    protocol=check_code();r={};nfit=0
    if final:
        seal=parse(OUT/'sealed.json')
        assert seal['protocol']==protocol
        inv=inventory();inv.pop('sealed.json')
        assert inv==seal['files']
    for L in lengths:
        dpath=OUT/'design'/f'{L}.json';lock=OUT/'selection'/f'{L}.json'
        d,s,z=map(parse,[dpath,lock,OUT/'complete'/f'{L}.json'])
        assert d['protocol']==protocol==z['protocol'] and d['L']==L
        assert d['arms']==list(ARMS) and d['dev']==list(DEVELOP) and d['test']==list(PAIRED[:d['n']])
        assert parse(OUT/'parity'/f'{L}.json')['ok']
        assert z['design']==s['base']==hfile(dpath) and z['choice']==hfile(lock)
        strict=[parse(f) for f in (OUT/'admission').glob(f'{L}-*.json')]
        assert strict and all(g['strict'] for g in strict)
        jobs=[];dev=[];timed=[];identity={};costs=collections.defaultdict(float)
        for dom in DOMAINS:
            score={}
            for arm in ARMS:
                table=[]
                for cell in CELLS:
                    vals=[]
                    for seed in DEVELOP:
                        j=('dev',dom,L,arm,cell,seed)
                        raw=meta(path(j))
                        assert s['dev_hashes'][key(j)]==z['jobs'][key(j)]
                        vals.append(raw['marks']['F100']['ce'])
                        jobs.append(j)
                    table.append(np.mean(vals))
                compare(table,s['scores'][dom][arm])
                assert s['pick'][dom][arm]==np.argmin(table)
                score[arm]=min(table)
                jobs.extend([('test',dom,L,arm,s['pick'][dom][arm],k) for k in d['test']])
            assert s['reference'][dom]==min((a for a in ARMS if a!='joint'),key=score.get)
            jobs.extend([('grad',dom,L,seed) for seed in d['test'][:2]])
        assert len(jobs)==len(z['jobs'])==len(set(jobs))
        for job in jobs:
            p=path(job);h=hfile(p);raw=meta(p)
            assert z['jobs'][key(job)]==h
            a=parse(p.with_suffix('.json'))
            assert a['h']==h and a['job']==list(job) and a['n']==p.stat().st_size
            sig=z['design'] if job[0]=='dev' else z['choice']
            assert a['lock']==sig and a['protocol']==protocol
            if job[0]!='grad':
                costs[job[0]]+=check_trial(job,d,s,raw,sig)
                for label,source in [('train','train_meta'),(job[0],'eval_meta')]:
                    b=sha(code(raw[source]))
                    assert identity.setdefault((job[1],label),b)==b
                if job[0]=='dev':dev.append(when(raw['stop']))
                else:timed.append((when(raw['start']),when(raw['stop'])))
            else:
                assert raw['job']==list(job) and raw['lock']==sig
                for kind in ['exact','proxy']:
                    assert set(raw[kind]['methods'])==set(ARMS)
                    for arm in set(ARMS)-{'flat','fixed'}:
                        assert raw[kind]['methods'][arm]['relative_bias']<1.e-7
            nfit+=1
        timed.sort()
        assert max(dev)<timed[0][0] and all(b<=c for (_,b),(c,_) in zip(timed,timed[1:]))
        assert min(when(g['utc']) for g in strict)<timed[0][0]
        r[L]=dict(K=d['K'],seeds=d['n'],dev=len(dev),test=len(timed),grad=4,
            sum_worker_seconds=dict(costs),first=timed[0][0],last=timed[-1][1],selection=s['reference'])
        print(L,len(jobs),'verified',flush=True)
    if final:
        assert nfit==len(list((OUT/'fits').rglob('*.npz')))
        assert not list(OUT.rglob('*.part'))
    return dict(frozen=protocol,seal=hfile(OUT/'sealed.json') if final else None,
                jobs=nfit,levels=r,failures=len(list((OUT/'failures').glob('*.json'))))
