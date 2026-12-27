"""Policy, locks, scheduling, strong baselines, replay and independent sweeps."""
from archive import *
import argparse,fcntl,subprocess,traceback,threading,multiprocessing as mp
def label(L):return OUT/'design'/f'{L}.json'
def pickfile(L):return OUT/'selection'/f'{L}.json'
def check_probe(L):
    r=parse(OUT/'probe'/str(L)/'choice.json')
    assert r['protocol']==check_code() and parse(OUT/'parity'/f'{L}.json')['ok']
    return r
def plan(L,K,n,workers):
    from design import LENGTHS,ARMS,DEVELOP,PAIRED,CELLS,DOMAINS
    assert L in LENGTHS and n in (8,12,16,20,24) and K in (48,64,96,128,160,192,256)
    if L>512:
        before=L//2
        assert (OUT/'complete'/f'{before}.json').exists()
        prior=parse(label(before))
        assert prior['K']==K
        if L<=4096:assert prior['n']==n
    choice=check_probe(L)
    picks=choice['choice']
    if not workers:workers=picks
    assert workers in [r['count'] for r in choice['rows']] and workers<=picks
    d=dict(L=L,K=K,n=n,workers=workers,confirm_workers=1,protocol=check_code(),
           choice=hfile(OUT/'probe'/str(L)/'choice.json'),domains=DOMAINS,arms=ARMS,
           dev=DEVELOP,test=PAIRED[:n],cells=list(CELLS))
    atom(label(L),d)
    return parse(label(L))
def enumerate_jobs(settings,stage,selection=None):
    import numpy as np
    L=settings['L'];todo=[]
    if stage=='grad':
        return [('grad',dom,L,s) for dom in settings['domains'] for s in settings['test'][:2]]
    for seed in settings[stage]:
        rng=np.random.default_rng([6133,L,seed])
        for d in rng.permutation(settings['domains']).tolist():
            tasks=[(stage,d,L,a,c,seed) for a in settings['arms']
              for c in (settings['cells'] if stage=='dev' else [selection['pick'][d][a]])]
            rng.shuffle(tasks);todo.extend(tasks)
    assert len(todo)==len(set(todo))
    return todo
def choose(s):
    import numpy as np
    L=s['L']
    jobs=enumerate_jobs(s,'dev')
    risk={};pick={};ref={};hashes={}
    for job in jobs:
        assert done(job,hfile(label(L)),s['protocol'])
        raw=meta(path(job))
        assert raw['K']==s['K']
        keyname=key(job)
        hashes[keyname]=hfile(path(job))
    for domain in s['domains']:
        risk[domain]={};pick[domain]={}
        for arm in s['arms']:
            scores=[]
            for c in s['cells']:
                z=[meta(path(('dev',domain,L,arm,c,seed)))['marks']['F100']['ce'] for seed in s['dev']]
                scores.append(float(np.mean(z)))
            risk[domain][arm]=scores;pick[domain][arm]=int(np.argmin(scores))
        ref[domain]=min((a for a in s['arms'] if a!='joint'),key=lambda a:min(risk[domain][a]))
    out=dict(base=hfile(label(L)),dev_hashes=hashes,pick=pick,reference=ref,scores=risk)
    atom(pickfile(L),out)
    return parse(pickfile(L))
def worker(rank,count,jobs,settings,selection,protocol,lock):
    pin(rank)
    import model as m
    m.setup();L=settings['L']
    identity=m.env()
    prior=parse(OUT/'parity'/f'{L}.json')['env']
    for field in prior:
        if field!='mask':assert identity[field]==prior[field],field
    if jobs[0][0]=='test':
        assert count==1
        atom(OUT/'timer_env.json',identity)
    # Warm libraries and model with 3 deterministic updates on paid training data only.
    bank=m.data('book',L,'train')[0]
    pl=m.Plan('thin',L,1,51002+rank)
    net=m.model(L,51003+rank,'cuda')
    opt=m.optimizer(net,pl)
    for _ in range(3):m.update(net,opt,bank,pl,pl.draw(),'cuda')
    m.sync('cuda')
    del net,opt
    m.torch.cuda.empty_cache()
    for job in jobs:
        if done(job,lock,protocol):continue
        check(900 if L>=8192 else 600)
        f=path(job)
        f.parent.mkdir(parents=True,exist_ok=True)
        with f.with_suffix('.lock').open('a') as fd:
            fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
            if done(job,lock,protocol):continue
            start=utc();t=time.perf_counter()
            try:
                if job[0]=='grad':
                    from gradients import run
                    r,data=run(job,selection)
                else:
                    r,data=m.train(job,settings['K'])
                r.update(start=start,stop=utc(),experiment_seconds=time.perf_counter()-t,workers=count,
                    rank=rank,env=identity,lock=lock,protocol=protocol)
                commit(job,r,data)
                print(utc(),'committed',key(job),round(r['experiment_seconds'],3),flush=True)
            except Exception:
                atom(OUT/'failures'/f'{time.time_ns()}-{os.getpid()}.json',dict(job=job,utc=utc(),
                      trace=traceback.format_exc(),rank=rank,start=start))
                raise
def run_stage(settings,stage,selection):
    L=settings['L'];protocol=settings['protocol']
    assert protocol==check_code()
    jobs=enumerate_jobs(settings,stage,selection)
    lock=hfile(label(L) if stage=='dev' else pickfile(L))
    def todo():return [j for j in jobs if not done(j,lock,protocol)]
    proc=mp.get_context('spawn')
    for attempt in range(2):
        pending=todo()
        if not pending:break
        slots=min(len(pending),settings['workers'] if stage=='dev' else 1)
        if attempt and stage=='dev':slots=1
        root=OUT/'queues'/(stage+'-'+str(L))
        atom(root/f'{time.time_ns()}.json',dict(created=utc(),jobs=pending,lock=lock,n=slots))
        print(utc(),stage,L,len(pending),'pending',slots,'workers',flush=True)
        procs=[proc.Process(target=worker,args=(j,slots,pending[j::slots],settings,selection,protocol,lock))
               for j in range(slots)]
        for p in procs:p.start()
        for p in procs:p.join()
        if any(p.exitcode==75 for p in procs):raise SystemExit(75)
        if all(p.exitcode==0 for p in procs):break
        check(900)
        time.sleep(5)
    assert not todo(),'incomplete '+stage
def sweep(args):
    from guard import ready
    for L in args.lengths:
        check(1200)
        d=plan(L,args.K,args.n,args.workers)
        run_stage(d,'dev',None)
        s=choose(d)
        print(utc(),'frozen',L,hfile(pickfile(L)),flush=True)
        task=OUT/'complete'/f'{L}.json'
        if not task.exists():
            gate=ready(True)
            atom(OUT/'admission'/f'{L}-{time.time_ns()}.json',gate)
        run_stage(d,'test',s)
        run_stage(d,'grad',s)
        jobs=[j for stage in ['dev','test','grad'] for j in enumerate_jobs(d,stage,s)]
        atom(task,dict(protocol=d['protocol'],design=hfile(label(L)),choice=hfile(pickfile(L)),
            jobs={key(j):hfile(path(j)) for j in jobs}))
        print(utc(),'complete',L,len(jobs),flush=True)
def monitor(stop,group,serial):
    from guard import gpu
    rank=0
    # No periodic device queries during the strict single-worker sweep.
    while not stop.wait(8):
        rank+=1
        if serial:continue
        try:
            ram=next(s for s in Path('/proc/meminfo').read_text().splitlines() if s.startswith('MemAvailable:'))
            atom(OUT/'telemetry'/group/f'{rank:05}.json',dict(utc=utc(),gpu=gpu(),mem=ram,remaining=left()))
        except Exception:print('monitor',traceback.format_exc(),flush=True)
def main():
    from guard import ready,gpu
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=['probe','run','seal'])
    parser.add_argument('lengths',nargs='*',type=int)
    parser.add_argument('--K',type=int)
    parser.add_argument('--n',type=int)
    parser.add_argument('--workers',type=int,default=0)
    args=parser.parse_args()
    OUT.mkdir(exist_ok=True,parents=True)
    single=(OUT/'.control.lock').open('a')
    fcntl.flock(single,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if not __debug__:raise RuntimeError('assertions required')
    protocol=check_code()
    restore_existing()
    if (OUT/'sealed.json').exists():
        a=inventory();a.pop('sealed.json')
        assert a==parse(OUT/'sealed.json')['files']
        print('sealed, no dispatch',flush=True);return
    stop=threading.Event();errors=[]
    def publish():
        try:mirror(stop)
        except Exception:errors.append(traceback.format_exc())
    t=threading.Thread(target=publish);t.start()
    group=str(time.time_ns())
    audit=OUT/'sessions'/group
    try:
        if args.mode=='seal':
            assert args.lengths and all((OUT/'complete'/f'{L}.json').exists() for L in args.lengths)
            assert {int(f.stem) for f in (OUT/'design').glob('*.json')}==set(args.lengths)
            atom(OUT/'sealed.json',dict(utc=utc(),files=inventory(),protocol=protocol))
        else:
            gate=ready(args.mode=='run')
            atom(audit/'start.json',dict(gate=gate,args=vars(args),protocol=protocol))
            m=threading.Thread(target=monitor,args=(stop,group,args.mode=='run'),daemon=True);m.start()
            if args.mode=='probe':
                from benchmark import run
                run(args.lengths)
            else:sweep(args)
            atom(audit/'done.json',dict(utc=utc(),gpu=gpu(),seconds_left=left()))
    except BaseException:
        atom(audit/'error.json',dict(utc=utc(),trace=traceback.format_exc()))
        raise
    finally:
        stop.set();t.join()
        if errors:raise IOError(errors[0])
    print(utc(),'verified archive',args.mode,group,flush=True)
if __name__=='__main__':main()
