"""Adjusted conditional summaries. Preserve all original files. No policy selection on confirmation."""
from binary_integrate import *
import binary_net as net
from binary_moments import exact
from collections import Counter
def one(i,doc,old):
    c,theta,z,u=setting(i)
    pick=doc['picks'][i]
    src=HERE/'confirm'/f'{i:03d}.npz'
    res=PLACE/'conditional'/f'{i:03d}.npz'
    with np.load(src) as data:pil,raw=data['pil'],data['raw']
    with np.load(res) as a:adjusted=a['adjusted'];before=a['before'];stats=a['stats']
    m,v=estimate(pil,raw)
    p=smooth(m,v,pick)
    oh=smooth(m,v,[0]*len(ARMS))
    orig=np.concatenate([p,np.full((len(p),1,5),.5)],1)
    y=evaluate(theta,orig)
    assert np.max(abs(y[:,STRAT].mean(0)-before[:,:4]))<1.e-13
    half=(nll(theta,oh)-nll(theta,theta))@P
    half[:,STRAT]=adjusted[...,4]
    y[:,STRAT]=adjusted[...,:4]
    begin=0;rows=[];moments=[];var=[];fix=[]
    e=nll(theta,theta)
    H=np.array([e@P,e[-1],e@mask(theta)])
    for t in GRID:
        r=reps(t)
        sl=slice(begin,begin+r);begin+=r
        block=y[sl]
        mu=block.mean(0)
        V=np.array([np.cov(v,rowvar=False)/r for v in np.moveaxis(block,-1,0)])
        V[:,-1]=0.;V[:,:,-1]=0.
        moments.append(mu);var.append(V)
        for j,a in enumerate(METHODS):
            o=old[i,t,a]
            paid=float(o['cost_mean'])
            x=mu[j]
            se=np.sqrt(V[0,j,j])
            if j not in STRAT:assert abs(float(o['kl'])-x[0])<1.e-11
            change=x[0]-float(o['kl'])
            rows.append(dict(**rowkey(i,t,a),reps=r,pick=o['pick'],cap=o['cap'],cost_mean=paid,
                nll=H[0]+x[0],ppl=np.exp(H[0]+x[0]),kl=x[0],kl_se=se,tail=H[1]+x[1],hard=H[2]+x[2],acc=x[3],
                scaled=paid*x[0],before=o['kl'],before_se=o['kl_se'],change=change,half_kl=half[sl,j].mean() if j<len(ARMS) else None))
            if t==100 and j<len(ARMS):
                b,s2=exact(pil[sl],raw[sl],j,theta,u,all_moments=False)
                # Known bias: all estimates have zero bias before smoothing except fixed/flat.
                target=(z-theta)*(1.-(raw[sl,j,:,2]+raw[sl,j,:,3])/raw[sl,j,:,0]) if j in (3,4) else np.zeros_like(theta)
                b0=np.broadcast_to(target,b.shape)[0]
                ms=np.mean(b*b+s2,0)
                for ii in range(5):
                    fix.append(dict(**rowkey(i,t,a),context=ii,bias=b0[ii],empirical_cond_bias=b[:,ii].mean(),
                        bias_se=b[:,ii].std(ddof=1)/np.sqrt(r),
                        variance_cond_integrated=ms[ii]-b0[ii]**2,conditional_mse=ms[ii],
                        weighted_gradient_mse=P[ii]**2*ms[ii]))
    assert len(y)==begin
    return np.stack(moments),np.stack(var),H,rows,fix,stats,hash_of(res)

def policies(means,covs):
    # Supplement: no shared selection across environments. Pick each feasible menu from validation only.
    sets=net.POOLS
    scores={(int(r['case']),r['method']):float(r['nll']) for r in table(HERE/'hyper.csv') if r['chosen']=='1'}
    picks=[];contrasts=[];info=[]
    for i in range(100):
        scores[i,'none']=np.log(2.)
        d={name:min(methods,key=lambda a:scores[i,a]) for name,methods in sets.items()}
        picks.append(d);info.append(dict(case=i,**d))
    z=statistics.NormalDist().inv_cdf(1.-.025/(len(SETS)*2*3))
    for name,ids in SETS.items():
        for cx in ('correction','adaptive'):
            for cy in ('direct','simple','extended'):
                xx=[];vv=[]
                for i in ids:
                    sel=[METHODS.index(picks[i][c]) for c in (cx,cy)]
                    xx.append(means[i,GRID.index(100),sel,0])
                    v=covs[i,GRID.index(100),0]
                    vv.append(v[np.ix_(sel,sel)])
                m=np.mean(xx,0)
                var=np.sum(vv,0)/len(ids)**2
                d=np.array([1.,-1.])/m
                s=np.sqrt(max(0.,d@var@d))
                ratio=m[0]/m[1]
                contrasts.append(dict(panel=name,candidates=cx,controls=cy,gain=1.-ratio,low=1.-ratio*np.exp(z*s),
                       high=1.-ratio*np.exp(-z*s),critical=z,regret=m[0],ref=m[1]))
    write_table(ADJUST/'choices.csv',info)
    write_table(ADJUST/'validation_net.csv',contrasts)
def run():
    assert read_json(PLACE/'integration_inputs.json')==source()
    verified=read_json(DIR/'verified.json')
    orig={(int(x['case']),int(x['level']),x['method']):x for x in table(DIR/'summary.csv')}
    doc=read_json(HERE/'lock.json')
    means=[];covs=[];entropy=[];rows=[];bias=[];files={};st=[]
    start=time.perf_counter()
    for i in range(100):
        m,v,e,sub,fix,stats,sha=one(i,doc,orig)
        means.append(m);covs.append(v);entropy.append(e);rows+=sub;bias+=fix
        files[i]=sha;st.append(stats)
        if i%10==9:print('read',i,round(time.perf_counter()-start,2),flush=True)
    means=np.stack(means);covs=np.stack(covs);entropy=np.stack(entropy)
    pairs=[];thresholds=[];panels=[]
    for key,ids in SETS.items():
        p,t,r=compare(key,means[ids].mean(0),covs[ids].sum(0)/len(ids)**2,entropy[ids].mean(0))
        pairs+=p;thresholds+=t;panels+=r
    st=np.stack(st)
    report=dict(script=hash_of('binary_read.py'),integration=hash_of('binary_integrate.py'),
                reconstruction=hash_of(__file__),files=files,original=hash_of(DIR/'verified.json'),
                totals=st[:,:,:3].sum((0,1)),max_pmf_error=st[:,:,3].max(),critical=Z,tests=COMPARISONS)
    assert int(report['totals'][1])==sum(int(r['terms']) for r in table(PLACE/'precheck.csv') if float(r['threshold'])==THRESHOLD)
    save_npz(ADJUST/'moments.npz',means=means,covs=covs,entropy=entropy)
    write_table(ADJUST/'summary.csv',rows)
    write_table(ADJUST/'bias.csv',bias)
    write_table(ADJUST/'panels.csv',panels)
    write_table(ADJUST/'pairs.csv',pairs)
    write_table(ADJUST/'thresholds.csv',thresholds)
    write_json(ADJUST/'verified.json',report)
    net.DIR=ADJUST
    net.result()
    policies(means,covs)
def test():
    doc=read_json(HERE/'lock.json')
    orig={(int(x['case']),int(x['level']),x['method']):x for x in table(DIR/'summary.csv')}
    for i in range(3):
        m,v,e,sub,fix,stats,sha=one(i,doc,orig)
        assert len(fix)==55 and len(sub)==len(GRID)*LEN
        print('check',i,m.shape,stats[:,0],len(fix))
if __name__=='__main__':
    {'test':test,'run':run}[sys.argv[1]]()
