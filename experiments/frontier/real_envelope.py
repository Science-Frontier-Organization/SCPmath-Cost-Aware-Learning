"""Integrate complete comparison menus, inspect covariance and Monte Carlo error.
No draws or training choices depend on these scores.
"""
import numpy as np
from pair_front import methods,point,product_at,Arm,BASE
from allocation import full
from chain import flops,UNIT
from utils import write_table,write_json,table,hash_of
HERE=BASE/'real_marginal'
MC=BASE/'adam'/'marginal'
def frontier(points):
    hull=[]
    for c,r,n in sorted(points):
        if hull and hull[-1][1]<=r:continue
        while len(hull)>1:
            (a,b,_),(x,y,_)=hull[-2:]
            if (y-b)*(c-x)<(r-y)*(x-a):break
            hull.pop()
        hull.append((c,r,n))
    x,y,_=zip(*hull)
    assert min(np.diff(x))>0 and max(np.diff(y))<0
    return hull
def compare(h,c,r):
    x,y,_=zip(*h)
    x=np.array(x);y=np.array(y)
    assert x.min()<=c<=x.max() and y.min()<=r
    record={}
    for label,g,l in [('price',x,c),('error',-y,-r)]:
        if g[0]>=l:
            i=j=0;f=0.
        else:
            j=np.searchsorted(g,l);i=j-1
            f=(l-g[i])/(g[j]-g[i])
        a,b=h[i],h[j]
        base=(1.-f)*np.array(a[:2])+f*np.array(b[:2])
        record.update({label+'_a':a[2],label+'_b':b[2],label+'_pB':f,label+'_cost':base[0],label+'_risk':base[1]})
        record['matched_'+label]=1.-(r/base[1] if label=='price' else c/base[0])
    return record
def refs():
    with np.load(HERE/'gram.npz') as d:
        L,mu,widths,norm,second,means,gram,keys=[d[x] for x in ('L','mu','widths','norm','second','means','gram','names')]
    out={}
    for k,name in enumerate(keys.tolist()):
        c=flops(L)/UNIT; g=gram[k];i=np.where(widths>0)[0];wt=mu[i]
        t=np.bincount(i,g@wt)
        b=means[k].sum((1,2));s=second[k].sum((1,2))
        u=norm[k]
        v=s-b
        assert abs(t@mu-u)<1.e-10 and v.min()>-1.e-8
        raw=full(mu,u,s,c,0*c)[-1]
        center=(mu@np.sqrt(np.maximum(s-2*t+u,0.)*c))**2
        residual=(mu@np.sqrt(v.clip(0)*c))**2
        uniform=(mu@s-u)*(mu@c)
        out[name]=dict(metric=name,uniform=uniform,zero=raw,common=center,residual=residual,
          oracle=min(raw,center),within=mu@v/(mu@s-u),between=1.-mu@v/(mu@s-u))
    return out
def main():
    exact=table(HERE/'prices.csv')
    refs0=refs()
    mc=table(MC/'estimates.csv')
    sim=table(MC/'envelope.csv')
    menu=[];rows=[];check=[];overlap=[]
    for st,metric,cand,complete in methods():
        if st!='causal' or metric not in refs0:continue
        ref=refs0[metric]
        book={}
        for a in complete+cand:
            for n in range(a.start,641):
                t=point(a,n)
                k=(a.name,'raw' if a.method=='zero' else a.method,n)
                book[k]=(t.p,t.y,a.name not in ('effects_512','effects_1024'))
        for a in exact:
            if a['metric']!=metric:continue
            k=(a['family'],a['lam'],int(a['n']))
            book[k]=(float(a['price']),float(a['mse']),a['family']=='marginal_full')
        def text(key):return '/'.join(map(str,key))
        tested=[(a['family'],a['method'],int(a['n'])) for a in mc]
        assert len(set(tested))==len(tested)==180 and all(k in book for k in tested)
        pools={'studied':tested,'extended':list(book),'uniform':[k for k in book if k[0]=='uniform']}
        cmp={}
        for name,keys in pools.items():
            controls=[(*book[k][:2],text(k)) for k in keys if book[k][2]]
            h=frontier(controls)
            cmp[name]=h
            for j,(c,r,label) in enumerate(h):
                menu.append(dict(metric=metric,menu=name,node=j,cost=c,mse=r,rule=label))
        for a in exact:
            if a['metric']!=metric or a['family']!='marginal':continue
            c,r,n=float(a['price']),float(a['mse']),int(a['n'])
            for name,h in cmp.items():
                if name=='studied' and n>16:continue
                z=compare(h,c,r)
                rows.append(dict(metric=metric,pool=name,lam=int(a['lam']),n=n,cost=c,mse=r,product=c*r,
                  within_share=float(a['within'])/r,vs_uniform=1.-c*r/ref['uniform'],vs_length_zero=1.-c*r/ref['zero'],
                  vs_length_common=1.-c*r/ref['common'],vs_length_residual=1.-c*r/ref['residual'],**z))
        if metric!='identity':continue
        for a in mc:
            k=(a['family'],a['method'],int(a['n']))
            c,r,complete=book[k]
            assert abs(c-float(a['expected']))<1.e-8
            se=float(a['grad_se'])
            check.append(dict(index=a['index'],key=text(k),expected=c,exact=r,sim=a['grad'],se=se,z=(float(a['grad'])-r)/se))
            if complete:continue
            z=compare(cmp['studied'],c,r)
            obs=next(t for t in sim if t['candidate']==a['index'] and t['pool']=='all' and t['metric']=='gradient')
            for x,y in [('matched_price','error'),('matched_error','price')]:
                lo,mid,hi=[float(obs[y+'_'+label]) for label in ('lo','mid','hi')]
                overlap.append(dict(key=text(k),object=y,exact=z[x],mc=mid,lo=lo,hi=hi,covered=lo<=z[x]<=hi))
    print('covered',sum(x['covered'] for x in overlap),len(overlap),'max z',max(abs(x['z']) for x in check))
    print('oracle',refs0)
    for r in rows:
        if r['pool']=='extended' and r['lam']==512:
            print(r['metric'],r['n'],np.round([100*r[k] for k in ('matched_price','matched_error','vs_uniform','vs_length_zero','within_share')],4))
    for name,records in [('front',rows),('single',list(refs0.values())),('menu',menu),('check',check),('coverage',overlap)]:
        write_table(HERE/f'{name}.csv',records)
    write_json(HERE/'checked.json',dict(coverage=sum(x['covered'] for x in overlap),claims=len(overlap),
        MC=max(abs(x['z']) for x in check),panels=len(check),prices=hash_of(HERE/'prices.csv'),
        previous=hash_of(MC/'envelope.csv'),script=hash_of(__file__)))
if __name__=='__main__':main()
