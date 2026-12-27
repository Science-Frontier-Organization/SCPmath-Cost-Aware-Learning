"""How well can known length or a paid logit proxy forecast a useful cut?
Exploratory fixed-parameter, population-with-replacement calculations, not training effects.
"""
import numpy as np,time
from catalog_replicate import get_model,BASE,STATES,serialize
from causal_data import Segments,M,SEQ
from causal_pilot import pilot,SEEDS,CASES,tag
from catalog_eval import Directory,METRICS
from utils import write_json,write_table,read_json,hash_of,best,ratio
OUT=BASE/'signals'
def collect():
    path=OUT/'pilotfit_causal.npz'
    if path.exists():return
    tr=Segments('train').attach()
    net=get_model('causal')
    fits=[]
    for s in SEEDS:
        fits.append(pilot(net,tr,s))
        if len(fits)%4==0:print('predictor pilots',len(fits),flush=True)
    items=['ids','proxy','bills','w','q','beta','S','d','m','fit_sec']
    serialize(path,**{k:np.stack(a) for k,a in zip(items,zip(*fits))},seeds=SEEDS,cases=[tag(*z) for z in CASES])

def options(p,fit):
    d=p.d
    for a in (0.,.5,1.):
        # Token-independent shape, with size information and no gradient readings.
        var=p.mult[:,None]*p.mean(d.valid*(p.rho2/d.L**(1+a))[:,None])
        V=var.sum(1)
        R=np.maximum(0.,V[:,None]-var.cumsum(1))
        yield f'length_{a:g}',0,0.,V,R,p.one
    for name in ('raw_100','joint_100'):
        j=fit['cases'].tolist().index(name)
        for i,t in enumerate(fit['seeds']):
            V=p.proxy*fit['S'][i,j]
            R=p.proxy[:,None]*fit['d'][i,j]
            yield name,int(t),float(fit['bills'][i,0]),V,R,fit['beta'][i,j]
def minimize(s,r):
    if r>=s:return 1.,1.
    return best(s,r,.125)
def analyze(label,d,truth,fit):
    p=Directory(d,truth['all_K_group'])
    p.moments(truth['all_K_centered'])
    assert len(p.N)==8 and np.all(p.K==np.arange(1,9))
    c=p.prices['expected']
    L=c.sum(1)
    s=1-c.cumsum(1)/L[:,None]
    sign=[];decisions=[];pairs=[]
    for metric_idx,metric in enumerate(METRICS):
        V=p.S[metric_idx]
        FF=p.ff[metric_idx]
        GF=p.gf[metric_idx]
        bopt=GF/np.maximum(FF,1.e-25)
        rho=GF/np.sqrt(np.maximum(V[:,None]*FF,1.e-24))
        w=np.sqrt(V*L);w/=w.sum()
        assert V.min()>0
        oracle=np.ones(M)
        for i,h in zip(*np.where(p.live)):
            rem=1.-rho[i,h]**2
            q,rel=minimize(s[i,h],max(0.,rem))
            oracle[i]=min(oracle[i],rel)
            sign.append(dict(state=label,metric=metric,K=i+1,h=h+1,cost_tail=s[i,h],N=p.N[i],
                     true_variance=V[i],beta=bopt[i,h],correlation=rho[i,h],best_residual=rem,
                     raw_residual=p.raw[metric_idx,i,h+1]/V[i],optimal_q=q,best_gain=1-rel,
                     can_help=int(1.-rel>1.e-10),attention_threshold=np.sqrt(1.-s[i,h])))
        for name,seed,fee,predV,predR,beta in options(p,fit):
            m=p.residual(beta)[metric_idx,:,1:]/V[:,None]
            r=predR/predV[:,None]
            alloc=np.sqrt(predV*L);alloc/=alloc.sum()
            cells=np.ones((M,M));actual=np.ones_like(cells)
            tp=tn=fp=fn=helpful=futile=0
            for i,h in zip(*np.where(p.live)):
                u=s[i,h]
                q,cells[i,h]=minimize(u,r[i,h])
                actual[i,h]=ratio(q,u,m[i,h])
                chosen=cells[i,h]<1-1.e-10
                truthpos=m[i,h]<u-1.e-9
                if chosen and truthpos:tp+=1
                if chosen and not truthpos:fp+=1
                if not chosen and truthpos:fn+=1
                if not chosen and not truthpos:tn+=1
                if chosen and actual[i,h]<1-1.e-10:helpful+=1
                if chosen and actual[i,h]>=1-1.e-10:futile+=1
                pairs.append(dict(state=label,metric=metric,method=name,seed=seed,K=i+1,h=h+1,predict_q=q,
                              predict_r=r[i,h],actual_r=m[i,h],predict_margin=u-r[i,h],actual_margin=u-m[i,h],
                              predict_gain=1-cells[i,h],actual_gain=1-actual[i,h],beta=beta[i,h]))
            pick=np.argmin(cells,1)
            I=np.arange(M)
            scale=actual[I,pick]
            prior=cells[I,pick]
            assert np.all(scale>0) and np.all(prior>0)
            # Hold each group's budget share fixed for the paired comparison.
            # Oracle-complete also receives the optimal group shares.
            ratio0=w*w/alloc
            rel=ratio0@scale
            decisions.append(dict(state=label,metric=metric,method=name,seed=seed,charge=fee,
                   correct_trigger=tp,correct_block=tn,false_positive=fp,false_negative=fn,
                   selected_profit=helpful,selected_loss=futile,channels=tp+tn+fp+fn,
                   predicted_saving=1-alloc@prior,actual_same_alloc=1-rel/ratio0.sum(),
                   vs_optimal_complete=1-rel,ideal_linear_limit=1-(w@np.sqrt(oracle))**2,
                   fee_breakeven=(fee/(1-rel) if rel<1. else None),
                   selected='|'.join(map(str,np.where(prior<1.-1.e-10,pick+1,0)))))
    return sign,decisions,pairs
def main():
    OUT.mkdir(exist_ok=True,parents=True)
    collect()
    lock=read_json(SEQ/'grad'/'pilot_lock.json')
    stats=[];rules=[];allp=[]
    d=Segments('test')
    for label in STATES:
        if label=='causal':file=OUT/'pilotfit_causal.npz'
        else:
            file=SEQ/'grad'/('pilotfit_0.npz' if label=='initial' else 'pilotfit_4096.npz')
            assert hash_of(file)==lock['files'][file.name]
        with np.load(file) as a:fit=dict(a)
        with np.load(BASE/f'scatter_{label}.npz') as z:truth=dict(z)
        assert np.array_equal(truth['L'],d.L) and np.allclose(truth['p'],d.targ)
        x,y,z=analyze(label,d,truth,fit)
        stats+=x;rules+=y;allp+=z
    summary=[]
    for label in STATES:
        for metric in METRICS:
            for name in sorted(set(a['method'] for a in rules)):
                vals=[a for a in rules if (a['state'],a['metric'],a['method'])==(label,metric,name)]
                row=dict(state=label,metric=metric,method=name,replications=len(vals))
                for key in vals[0]:
                    if key in row or key in ('selected','seed','fee_breakeven'):continue
                    row[key]=np.mean([a[key] for a in vals])
                row['mean_break_even']=row['charge']/row['vs_optimal_complete'] if row['vs_optimal_complete']>0 else None
                summary.append(row)
                if label=='causal' and metric in ['identity','direction']:
                    print(metric,name,np.round([row[k] for k in ('correct_trigger','false_positive','selected_loss',
                            'predicted_saving','actual_same_alloc','vs_optimal_complete','ideal_linear_limit')],5))
    for file,x in [('true_moments',stats),('individual',rules),('cuts',allp),('forecast',summary)]:
        write_table(OUT/f'{file}.csv',x)
if __name__=='__main__':main()
