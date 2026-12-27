"""Descriptive companion tables for the locked primary and secondary results."""
from archive import OUT,SRC,meta,path,parse,dt,hfile,atom
from evidence import DOMAINS,PAIRED,ARMS,COSTS,MARGINS,write_csv
from statistics import median,mean
import numpy as np,json
def rates(lengths):
    tab=[];trials=[];corpus=[];perf=[]
    for L in lengths:
        s=parse(OUT/'selection'/f'{L}.json')
        d=parse(OUT/'design'/f'{L}.json')
        p=parse(OUT/'parity'/f'{L}.json')
        a=parse(OUT/'probe'/str(L)/'choice.json')
        for row in a['rows']:
            tab.append(dict(**row,chosen=row['count']==a['choice'],actual_workers=d['workers'],skipped=False,
                  **{f'error_{k}':r['relative'] for k,r in p['checks'].items()}))
        tab.extend(dict(L=L,count=r['n'],skipped=True,required=r['required'],free=r['resources'][1])
                   for r in a['skips'])
        for dom in DOMAINS:
            for arm in ARMS:
                cell=s['pick'][dom][arm]
                raw=[meta(path(('test',dom,L,arm,cell,x))) for x in d['test']]
                for ix,loss in enumerate(s['scores'][dom][arm]):
                    trials.append(dict(L=L,domain=dom,arm=arm,cell=ix,dev_ce=loss,selected=ix==cell,
                                      reference=s['reference'][dom]==arm))
                for u in raw:
                    m=u['marks']['F100']
                    perf.append(dict(L=L,domain=dom,arm=arm,seed=u['job'][-1],
                          total=m['train_total'],model_init=u['setup'],sampling=m['sampling'],
                          terminal_plan=m['terminal_plan'],fit=m['calibration'],predict=m['proxy_seconds'],
                          input_cpu=m['input_cpu_submit'],tokens_per_second=m['tokens']/m['train_total'],
                          cuda_span=m['cuda_span'],peak_MiB=u['train_peak']/2**20,
                          reserve_MiB=u['reserved']/2**20,eval=u['eval_seconds'],run_wall=u['experiment_seconds']))
            sample=raw[0]
            for split,m in [('train',sample['train_meta']),('test',sample['eval_meta'])]:
                for u in m:
                    r=dict(L=L,domain=dom,split=split,effective=u['t'],rows=u['n'],sha=u['sha256'])
                    if dom=='keys':r.update(min_delay=u['source']['distance'][0],max_delay=u['source']['distance'][1])
                    else:r.update(books=' '.join(map(str,sorted({t[0] for t in u['source']}))))
                    corpus.append(r)
    return tab,trials,corpus,perf
def aggregates(out,lengths,pts,net,grads,diag):
    tab,trials,corpus,perf=rates(lengths)
    for file,rows in zip(['performance','development','data','overhead'],[tab,trials,corpus,perf]):
        write_csv(out,file+'.csv',rows)
    details=[]
    for dom in DOMAINS:
        for L in lengths:
            comp=[p for p in pts if p['domain']==dom and p['L']==L]
            for tag in ('F100','T100','Tshared'):
                base={q['arm']:q for q in comp if q['tag']==tag}
                a=base['joint']
                for arm,r in base.items():
                    if arm=='joint':continue
                    details.append(dict(domain=dom,L=L,tag=tag,comparison=arm,reference=arm==a['reference'],
                        ppl_change=a['ppl']/r['ppl']-1,tail_change=a['tail_ppl']/r['tail_ppl']-1,
                        long_change=a['long_ppl']/r['long_ppl']-1,
                        accuracy_change=a['accuracy']/r['accuracy']-1,more_tokens=a['tokens']/r['tokens']-1,
                        time_change=a['train_total']/r['train_total']-1))
    write_csv(out,'joint_vs.csv',details)
    log=[json.loads(x) for x in (SRC/'transfers.jsonl').read_text().splitlines() if x.strip()]
    lag=sorted(dt.datetime.fromisoformat(q['local']).timestamp()-q['mtime'] for q in log if q.get('k','').endswith('.npz'))
    a=[q['audited'] for q in log if 'audited'in q]
    errors=[q for q in log if q.get('bad') or q.get('error')]
    gates=[parse(p) for p in (OUT/'sessions').glob('*/start.json')]
    done=[parse(p) for p in (OUT/'sessions').glob('*/done.json')]
    prior=next(r for r in gates if r.get('args',{}).get('mode')=='probe' and 512 in r['args']['lengths'])
    start=prior['gate']['utc']
    stop=max(r['utc'] for r in done)
    span=(dt.datetime.fromisoformat(stop)-dt.datetime.fromisoformat(start)).total_seconds()
    rate=dict(since=start,last=stop,elapsed_hours=span/3600,price_cny=1.87*span/3600,
       until=prior['gate']['soft_limit'],prior_closed=prior['gate']['prior']['prior_pairs']['closed'],
       npz=len(lag),median=median(lag),p95=lag[int(.95*len(lag))],max=max(lag),audits=len(a),errors=errors)
    atom(out/'transport.json',rate)
    return details,tab,trials,corpus,perf,rate
