"""Independent, bottom-up posterior calculation and the two no-recall information patterns.
Uses Decimal log, no integer bounds functions and no original solver functions.
"""
from utils import OUT,ROOT,read_json,write_json,write_table,table,hash_of
from decimal import Decimal as D,getcontext
from math import comb
from fractions import Fraction as F
from functools import lru_cache
import time,numpy as np,sys
getcontext().prec=55
SOURCE=OUT/'quality'/'decision'
DEST=SOURCE/'online'
SLOP=D('1e-40')
ZERO=D(0);ONE=D(1)
@lru_cache(None)
def entropy(p):
    return -p*p.ln()-(ONE-p)*(ONE-p).ln()
def mix(p,a,b):
    v=ONE-p
    return tuple(x*p+y*v for x,y in zip(a,b))
def minpair(*opts):
    r=[]
    for i in (0,3):
        v=min(u[i] for u in opts)
        choices=[u for u in opts if u[i]<=v+D('1e-48')]
        s=min(choices,key=lambda u:u[i+1]+9*u[i+2])
        r.extend(s[i:i+3])
    return tuple(r)
@lru_cache(None)
def rising(v,n):
    out=1
    for i in range(n):out*=v+100*i
    return out
def integrate_hidden(s,k,l,a,h,b,g):
    # Four Dirichlet cells X1Y1,X1Y0,X0Y1,X0Y0. Sum over possible outcomes of all missing Y.
    # The common Dirichlet normalizer cancels at a fixed n.
    numer=den=0
    for i in range(k-a+1):
        for j in range(l-b+1):
            y1=h+i;y0=g+j
            v=comb(k-a,i)*comb(l-b,j)
            for alpha,c in zip(s,(y1,k-y1,y0,l-y0)):v*=rising(alpha,c)
            numer+=v*(200+100*(y1+y0))
            den+=v*(700+100*(k+l))
    return D(numer)/D(den)
def policy(alpha,beta,rows,cap,scale):
    t0=time.perf_counter()
    prior=(2*alpha,200-2*alpha,5*beta,500-5*beta)
    cells=(prior[0],prior[2],prior[1],prior[3])
    a,b,c,d=map(lambda k:D(k)/100,cells)
    roots={};decisions={};start=0
    with np.load(SOURCE/f'trace_{alpha}_{beta}.npz') as f:
        states=f['states'].astype(int).tolist()
        assert len(states)==len({tuple(s[:7]) for s in states})
    order=sorted(states,key=lambda r:r[6])
    checked=0;exact=0;largest=ZERO
    for k,l,m,h,q,g,cash,jb,jl,tb,tl in order:
        i=(k,l,m,h,q,g,cash)
        px=(a+b+k)/(7+k+l)
        uy=(a+h)/(a+b+m)
        vy=(c+g)/(c+d+q)
        prob=px*uy+(1-px)*vy
        if cash==0 and k+l<=6:
            assert abs(integrate_hidden(cells,k,l,m,h,q,g)-prob)<SLOP
            exact+=1
        n=D(k+l);labels=D(m+q)
        stop=(prob*(1-prob),n,labels,entropy(prob),n,labels)
        full={0:stop}
        if cash>=1:
            s1=decisions[k+1,l,m,h,q,g,cash-1]
            s0=decisions[k,l+1,m,h,q,g,cash-1]
            full[1]=mix(px,s1[0],s0[0])
        if cash>=9 and k>m:
            full[2]=mix(uy,decisions[k,l,m+1,h+1,q,g,cash-9][0],decisions[k,l,m+1,h,q,g,cash-9][0])
        if cash>=9 and l>q:
            full[3]=mix(vy,decisions[k,l,m,h,q+1,g+1,cash-9][0],decisions[k,l,m,h,q+1,g,cash-9][0])
        fv=minpair(*full.values())
        for z,sel in [(0,jb),(3,jl)]:
            err=abs(fv[z]-full[sel][z])
            assert err<SLOP,(alpha,beta,i,z,sel,err)
            largest=max(err,largest);checked+=1
        # Choosing cold or complete before the next draw, based on earlier purchases only.
        av=bv=stop
        if cash>=1:
            av=minpair(av,mix(px,s1[1],s0[1]))
            after1,after0=s1[2],s0[2]
            if cash>=10:
                r11=decisions[k+1,l,m+1,h+1,q,g,cash-10]
                r10=decisions[k+1,l,m+1,h,q,g,cash-10]
                r01=decisions[k,l+1,m,h,q+1,g+1,cash-10]
                r00=decisions[k,l+1,m,h,q+1,g,cash-10]
                av=minpair(av,mix(px,mix(uy,r11[1],r10[1]),mix(vy,r01[1],r00[1])))
                after1=minpair(after1,mix(uy,r11[2],r10[2]))
                after0=minpair(after0,mix(vy,r01[2],r00[2]))
            bv=minpair(stop,mix(px,after1,after0))
        for j in (0,3):
            assert fv[j]<=bv[j]+SLOP and bv[j]<=av[j]+SLOP
        decisions[i]=(fv,av,bv)
        if k+l==0:roots[cash]=decisions[i]
    assert sorted(roots)==list(range(cap+1))
    paths=[];traces={}
    for fee in range(cap+1):
        subs={}
        for key in ('full','prefix','fixed','after_x','sequential'):
            row=rows[fee,key]
            bounds=[]
            for j,col in [(0,'brier'),(3,'nll')]:
                lo=D(row[col+'_lo'])/scale;hi=D(row[col+'_hi'])/scale
                if key=='sequential':
                    got=roots[fee][0][j]
                    assert lo-SLOP<=got<=hi+SLOP,(fee,j,got,lo,hi)
                bounds.append((lo+hi)/2)
            subs[key]=tuple(bounds)
        for k,name in enumerate(('sequential','precommit','immediate')):
            s=roots[fee][k]
            subs[name]=s[0],s[3]
            columns={}
            for j,tag in ((0,'brier'),(3,'nll')):
                y,x,cost=s[j+2],s[j+1],s[j+1]+9*s[j+2]
                assert cost<=fee+SLOP
                columns.update({tag:str(s[j]),tag+'_x':float(x),tag+'_y':float(y),tag+'_paid':float(cost)})
            paths.append(dict(alpha=alpha,beta=beta,price=fee,method=name,**columns))
        for j in (0,1):
            # Original intervals are narrow relative to this tolerance.
            assert subs['precommit'][j]<=subs['fixed'][j]+D('1e-23')
        traces[fee]=subs
    report=dict(alpha=alpha,beta=beta,states=len(order),checked=checked,latent_check=exact,worst_gap=str(largest),
              seconds=time.perf_counter()-t0,source=hash_of(SOURCE/f'trace_{alpha}_{beta}.npz'))
    print(alpha,beta,'states',report['states'],'elapsed',round(report['seconds'],2),flush=True)
    entropy.cache_clear()
    return traces,paths,report
def compare(traces,noise,alpha,beta):
    out=[]
    for metric in ['mse','kl','ppl']:
        j=0 if metric=='mse' else 1
        ref=traces[40]['full'][j]
        for t in (0,1,3,5):
            gate=ref+(ONE+D(t)/100).ln() if metric=='ppl' else ref+(ref-noise[j])*D(t)/100
            row=dict(alpha=alpha,beta=beta,metric=metric,tolerance=t)
            for method in traces[0]:
                n=next((k for k in traces if traces[k][method][j]<=gate+D('1e-23')),None)
                row[method]=n
            out.append(row)
    return out
def run(test=False):
    meta=read_json(SOURCE/'verified.json')
    assert meta['script']==hash_of('decision_exact.py')
    records=table(SOURCE/'risks.csv')
    noise=[D(F(s).numerator)/F(s).denominator for s in meta['noise']]
    audit=[];rows=[];front=[]
    for a,b in ([(90,30)] if test else meta['channels']):
        old={(int(r['price']),r['method']):r for r in records if int(r['alpha'])==a and int(r['beta'])==b}
        trace,t,chk=policy(a,b,old,40,D(meta['scale']))
        rows+=t;audit.append(chk)
        cost=compare(trace,noise,a,b)
        print([r for r in cost if r['metric']=='kl' and r['tolerance']==0],flush=True)
        front+=cost
    if test:return
    assert sum(v['states'] for v in audit)==meta['states']
    previous=table(SOURCE/'fees.csv')
    for u in previous:
        v=next(q for q in front if (q['alpha'],q['beta'],q['metric'],q['tolerance'])==
           (int(u['alpha']),int(u['beta']),u['metric'],int(u['tolerance'])))
        assert v[u['method']]==(int(u['supported']) if u['supported'] else None)
    write_table(DEST/'checks.csv',audit)
    write_table(DEST/'policies.csv',rows)
    write_table(DEST/'front.csv',front)
    write_json(DEST/'verified.json',dict(source=hash_of(__file__),protocol=hash_of(ROOT/'docs'/'不可回访决策约定.md'),
             checks=sum(v['checked'] for v in audit),states=meta['states'],latent_sums=sum(v['latent_check'] for v in audit),
             original_costs=len(previous),max_error=str(max(D(v['worst_gap']) for v in audit))))
if __name__=='__main__':run(sys.argv[1]=='test')
