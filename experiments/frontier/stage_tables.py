"""Descriptive tables from finished experiments. No arm selection, refitting, or inference."""
from pathlib import Path
import argparse, csv, hashlib, json
import numpy as np
if not __debug__: raise RuntimeError("Run with assertions enabled")
ROOT=Path(__file__).resolve().parent
D=ROOT/'results'
inputs={}
def rows(name):
    path=D/name
    inputs[name]=hashlib.sha256(path.read_bytes()).hexdigest()
    with path.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))
def export(dest,name,data):
    with (dest/name).open('x',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]))
        w.writeheader()
        w.writerows(data)
def summarize(dest):
    sys=rows('synth/systems.csv')
    keys=[(r['cost'],r['signal'],r['noise'],float(r['delta'])) for r in sys]
    assert len(sys)==len(set(keys))==500
    assert all(abs(float(v['variance'])*10-float(v['unit_eff']))<1e-10 for v in sys)
    assert all(abs(float(v['save_nested_vs_strat'])-float(t['save_nested_vs_strat']))<1e-10 for v in sys
               for t in sys if (v['cost'],v['noise'],v['delta'])==(t['cost'],t['noise'],t['delta']))
    fields=['save_wait_raw','save_full_proposal','save_cont_vs_proposal','save_ideal_vs_proposal','save_nested_vs_strat']
    counts=[]
    for cost in 'ABCD':
        g=[v for v in sys if v['cost']==cost]
        assert len(g)==125
        for k in fields:
            a=np.array([float(v[k]) for v in g])
            assert a.min()>-1e-8
            counts.append(dict(cost=cost,condition=k,cases=len(a),positive=int(sum(a>1e-8)),
              cost_cv=g[0]['cost_cv'],dearest_cost_fraction=g[0]['last_cost_share'],
              min=a.min(),median=np.median(a),max=a.max()))
    cut=rows('synth/cross/matched.csv')
    assert len(cut)==200
    cross=[]
    for budget in ('40960','163840'):
        for tag in ['all','A','B','C','D']:
            cases=[t for t in cut if t['baseline']==budget and (tag=='all' or t['cost']==tag)]
            assert len(cases)==(100 if tag=='all' else 25)
            lo=sum(float(t['margin_lo'])>0 for t in cases)
            hi=sum(float(t['margin_hi'])<0 for t in cases)
            cross.append(dict(cap=budget,cost=tag,cases=len(cases),confirmed=lo,loss=hi,undecided=len(cases)-lo-hi,
               **{'cut_'+str(pct):sum(float(t['margin_lo_cut'] or -1)>=pct for t in cases) for pct in (1,2,3,5,10,20,40)}))
    fixed=[t for t in cut if t['baseline']=='40960' and t['delta']=='0.8']
    assert len(fixed)==20
    g64=rows('hold64/test.csv')
    g512=rows('causal/holdout/contrasts.csv')
    displayed=[]
    for x in g64:
        if x['h']=='6' and x['test'].startswith('save_vs_'):
            displayed.append(dict(context=64,method='h6_q682',baseline=x['test'][8:],
                     **{k:x[k] for k in ('state','metric','estimate','lo','hi')}))
    for x in g512:
        if x['method']=='joint_100':
            displayed.append(dict(context=512,method='joint_100',baseline=x['reference'],
                     **{k:x[k] for k in ('state','metric','estimate','lo','hi')}))
    assert len(displayed)==136
    ex=rows('synth/exact.csv')
    assert len(ex)%500==0
    for x in ex:
        assert abs(float(x['trace_var'])/int(x['n'])+float(x['bias_sq'])-float(x['mse']))<1e-9
    tab=rows('grad/methods.csv')
    for x in tab:
        assert abs(float(x['variance'])/int(x['rounds'])+float(x['bias_sq'])-float(x['mse4096']))<1e-9
    assert len(tab)==544
    dest.mkdir(parents=True,exist_ok=False)
    for name,rr in [('population.csv',counts),('paid.csv',cross),('slice80.csv',fixed),('gradient.csv',displayed)]:
        export(dest,name,rr)
    desc=dict(synthetic_rows=len(ex),grad_rows=len(tab),margin_rows=len(cut),tolerance=1.e-8,inputs=inputs)
    with (dest/'audit.json').open('x',encoding='utf8') as f:json.dump(desc,f,indent=2)
    print(len(ex),len(tab),cross[0],cross[5])
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--out',type=Path,default=D/'stage'/'static')
    summarize(a.parse_args().out)
