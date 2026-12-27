"""Calibration uses only training examples. Each comparison is independently archived."""
from archive import OUT,atom,parse,utc,check,pin,check_code
from pathlib import Path
import os,sys,time,subprocess,traceback,statistics
def parity(L):
    import model as m
    from design import Plan
    import numpy as np
    m.setup()
    x,meta=m.data('book',L,'train')
    def one(dev):
        net=m.model(L,65121,dev)
        plan=Plan('effects',L,0,519)
        opt=m.optimizer(net,plan)
        b=x[1][:1].to(device=dev,dtype=m.torch.long)
        v=m.vector(net)
        ce,lp=m.loss(net,b)
        half,_=m.loss(net,b[:,:L//2+1])
        trunc=(ce[:,:L//2]-half).abs().max().item()
        ce.mean().backward()
        grad=m.grads(net)
        alive=plan.gamma(1,5)
        m.update(net,opt,x,plan,[(1,5,0,alive)],dev)
        change=m.vector(net)-v
        return dict(forward=ce.detach().cpu().numpy(),prefix=trunc,gradient=grad.cpu().numpy(),
           rr_gradient=m.grads(net).cpu().numpy(),update=change.cpu().numpy())
    def compare(a,b):
        a=a.astype('f8').ravel();b=b.astype('f8').ravel()
        return dict(maximum=np.max(abs(a-b)),relative=np.linalg.norm(a-b)/np.linalg.norm(a),
                    cosine=a@b/(np.linalg.norm(a)*np.linalg.norm(b)))
    a=one('cpu');b=one('cuda')
    delta={k:compare(a[k],b[k]) for k in a if k!='prefix'}
    ok=max(a['prefix'],b['prefix'])<1.e-4 and all(d['relative']<(.003 if k=='update' else 1.e-4)
           and d['cosine']>.99999 for k,d in delta.items())
    r=dict(L=L,env=m.env(),meta=meta,checks=delta,prefix=[a['prefix'],b['prefix']],ok=bool(ok),utc=utc())
    atom(OUT/'parity'/f'{L}.json',r)
    assert ok,r
def calibration(L,count,j,barrier):
    pin(j)
    import model as m
    m.setup()
    # Warm only training rows. No tuning or test quality is consumed here.
    bank,_=m.data('book',L,'train')
    pl=m.Plan('thin',L,1,304+j)
    net=m.model(L,777+j,'cuda')
    opt=m.optimizer(net,pl)
    for _ in range(3):m.update(net,opt,bank,pl,pl.draw(),'cuda')
    m.sync('cuda')
    del net,opt
    m.torch.cuda.empty_cache()
    cases=(('full',2),('thin',1),('fixed',0),('joint',3))
    barrier.wait(timeout=210)
    start=time.time()
    rows=[]
    for arm,cell in cases:
        r,_=m.train(('probe','book',L,arm,cell,51562+10*count+j),24)
        z=r['marks']['F100']
        rows.append(dict(arm=arm,seconds=z['train_total'],steps=z['steps'],tokens=z['tokens'],flops=z['flops'],
            proxy=z['proxy_seconds'],calibration=z['calibration'],sampling=z['sampling'],
            score16=r['eval_seconds'],peak=r['peak'],reserved=r['reserved']))
    stop=time.time()
    top=OUT/'probe'/str(L)/str(count)
    atom(top/f'{j}.json',dict(start=start,stop=stop,worker=j,count=count,L=L,rows=rows,env=m.env()))
def pool(L,count):
    import multiprocessing as mp
    ctx=mp.get_context('spawn')
    base=OUT/'probe'/str(L)/str(count)
    if (base/'summary.json').exists():return parse(base/'summary.json')
    if not all((base/f'{i}.json').exists() for i in range(count)):
        assert not list(base.glob('*.json')),'incomplete concurrency block, review preserved parts'
        check()
        barrier=ctx.Barrier(count)
        procs=[ctx.Process(target=calibration,args=(L,count,j,barrier)) for j in range(count)]
        for p in procs:p.start()
        for p in procs:p.join()
        assert all(p.exitcode==0 for p in procs),[p.exitcode for p in procs]
    rows=[parse(base/f'{j}.json') for j in range(count)]
    duration=max(x['stop'] for x in rows)-min(x['start'] for x in rows)
    tests=[s for r in rows for s in r['rows']]
    v=dict(L=L,count=count,elapsed=duration,trial_per_sec=len(tests)/duration,
        tokens_per_sec=sum(x['tokens'] for x in tests)/duration,
        peak=max(x['peak'] for x in tests),reserved=max(x['reserved'] for x in tests),
        starts_spread=max(r['start'] for r in rows)-min(r['start'] for r in rows),utc=utc())
    atom(base/'summary.json',v)
    print(utc(),v,flush=True)
    return v
def resources():
    out=subprocess.check_output(['nvidia-smi','--query-gpu=memory.total,memory.free','--format=csv,noheader,nounits'],text=True).strip()
    total,free=map(int,out.split(','))
    ram=int(next(s for s in Path('/proc/meminfo').read_text().splitlines() if s.startswith('MemAvailable:')).split()[1])
    return total*2**20,free*2**20,ram*1024
def run(lengths):
    protocol=check_code()
    for L in lengths:
        check()
        f=OUT/'parity'/f'{L}.json'
        if not f.exists():subprocess.run([sys.executable,'-B','-u',__file__,'parity',str(L)],check=True)
        assert parse(f)['ok']
        single=pool(L,1)
        rows=[single];skips=[]
        for n in [2,4,8]:
            total,free,ram=resources()
            need=(single['reserved']+805306368)*n
            if need>min(.80*total,.87*free) or ram<3*2**30*n+6*2**30:
                skips.append(dict(n=n,required=need,resources=[total,free,ram]))
            else:rows.append(pool(L,n))
        choice=min(v['count'] for v in rows if v['trial_per_sec']>=.95*max(r['trial_per_sec'] for r in rows))
        out=OUT/'probe'/str(L)/'choice.json'
        if not out.exists():atom(out,dict(choice=choice,rows=rows,skips=skips,protocol=protocol))
    print(utc(),'probe completed',lengths,flush=True)
if __name__=='__main__':
    assert sys.argv[1]=='parity'
    pin(0);parity(int(sys.argv[2]))
