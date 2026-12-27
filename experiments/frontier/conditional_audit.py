"""With-replacement stratification uses the empirical-population covariance, denominator N.
Keep the first sample-variance sensitivity tables, and reprice every realization of the pilot.
"""
from utils import table,write_table,read_json,write_json,hash_of
from conditional_real import SEQ,STATES,Segments,BASE,OUT,METRICS,analyze
import numpy as np
HERE=OUT/'population'
CAPS=(1024,2048,4096,8192,16384,32768,65536)
def exact(prices,rel):
    def f(cap):return 1.-float(np.mean(rel/(1.-prices/cap)))
    if np.mean(rel)>=1.:return None
    if prices.max()==0.:return 0.
    a=prices.max()
    b=2*a
    while f(b)<0:b*=2
    for _ in range(56):
        x=.5*(a+b)
        if f(x)>0:b=x
        else:a=x
    assert abs(f(b))<1.e-10
    return b
def main():
    HERE.mkdir(exist_ok=True)
    d=Segments('test')
    stats=[];rules=[];allp=[]
    old=table(OUT/'forecast.csv')
    lock=read_json(SEQ/'grad'/'pilot_lock.json')
    for st in STATES:
        file=OUT/'pilotfit_causal.npz' if st=='causal' else SEQ/'grad'/('pilotfit_0.npz' if st=='initial' else 'pilotfit_4096.npz')
        if st!='causal':assert hash_of(file)==lock['files'][file.name]
        with np.load(file) as a:fit=dict(a)
        with np.load(BASE/f'scatter_{st}.npz') as z:truth=dict(z)
        g=truth['all_K_group']
        n=np.bincount(g)
        assert n.min()>1
        truth['all_K_centered']=truth['all_K_centered']*((n-1)/n)[None,:,None,None]
        x,y,z=analyze(st,d,truth,fit)
        stats+=x;rules+=y;allp+=z
    rows=[];fees=[];check=0.
    for sens in old:
        a,b,c=[sens[k] for k in ('state','metric','method')]
        vals=[v for v in rules if (v['state'],v['metric'],v['method'])==(a,b,c)]
        assert len(vals)==int(sens['replications'])
        row=dict(state=a,metric=b,method=c,replications=len(vals))
        for k in vals[0]:
            if k in row or k in ('selected','seed','fee_breakeven'):continue
            row[k]=np.mean([v[k] for v in vals])
        check=max(check,abs(float(sens['vs_optimal_complete'])-row['vs_optimal_complete']))
        price=np.array([v['charge'] for v in vals])
        rel=np.array([1.-v['vs_optimal_complete'] for v in vals])
        row['average_risk_break_even']=exact(price,rel)
        for B in CAPS:
            assert B>price.max()
            gain=1-rel/(1-price/B)
            fees.append(dict(state=a,metric=b,method=c,budget=B,net=gain.mean(),min_net=gain.min(),max_net=gain.max(),
                             n=len(gain),passes=int((gain>0).sum()),se=gain.std(ddof=1)/np.sqrt(len(gain)) if len(gain)>1 else None))
        rows.append(row)
        if b=='identity' and c in ('length_0.5','joint_100','raw_100'):
            print(a,c,np.round([row['vs_optimal_complete'],row['average_risk_break_even'],fees[-5]['net'],fees[-3]['net']],6))
    for file,x in [('true_moments',stats),('individual',rules),('cuts',allp),('forecast',rows),('net',fees)]:
        write_table(HERE/f'{file}.csv',x)
    print('max change',check)
    write_json(HERE/'correction.json',dict(max_change=check,definition='within K with replacement, N denominator',
              break_even='mean of cost-corrected risk across matched actual pilot prices',first=hash_of(OUT/'forecast.csv')))
if __name__=='__main__':main()
