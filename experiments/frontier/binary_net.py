"""Selection-robust differences and grid cost envelope for binary_read.py."""
from binary_read import *
POOLS={'direct':('prop','full','full_pilot'),'simple':('prop','full','full_pilot','fixed','flat','none'),
       'extended':('prop','full','full_pilot','fixed','flat','none','ipw','post'),
       'correction':('ipw','post','residual','active','shared'),
       'adaptive':('residual','active','shared'),'bound':('oracle',)}
def parse(row):
    return [float(row[tag]) if row[tag] else math.inf for tag in ('possible','point','supported')]
def result():
    verified=read_json(DIR/'verified.json')
    assert verified['script']==hash_of('binary_read.py')
    contrasts=table(DIR/'pairs.csv')
    tv=table(DIR/'thresholds.csv')
    pairs={(r['panel'],r['arm'],r['ref']):r for r in contrasts}
    front={(r['panel'],r['arm'],r['metric'],float(r['tol'])):r for r in tv}
    nets=[];traces=[]
    for panel in SETS:
        for xnames in ['adaptive','correction','bound']:
            for ynames in ['direct','simple','extended']:
                x=POOLS[xnames];y=POOLS[ynames]
                def arg(s):
                    return min(s,key=lambda a:float(pairs[panel,a,'full']['regret']))
                j,k=arg(x),arg(y)
                gap=pairs[panel,j,k]
                def bound(col):
                    return max(min(float(pairs[panel,a,b][col]) for b in y) for a in x)
                lo,hi=bound('low'),bound('high')
                assert abs(bound('gain')-float(gap['gain']))<1.e-12 and lo<=float(gap['gain'])+1.e-12 and hi>=float(gap['gain'])-1.e-12
                info=dict(panel=panel,candidates=xnames,controls=ynames)
                nets.append(dict(**info,winner=j,control=k,ratio_gain=gap['gain'],low=lo,high=hi))
                for metric in ('PPL_acc','excess'):
                    for tol in TOL:
                        def cost(s):
                            rows=[parse(front[panel,a,metric,tol]) for a in s]
                            j=min(range(len(s)),key=lambda q:rows[q][1])
                            return np.min(rows,0),s[j] if np.isfinite(rows[j][1]) else None
                        (a,b,c),am=cost(x)
                        (u,v,w),bm=cost(y)
                        def clean(x):return float(x) if np.isfinite(x) else None
                        def save(x,y):
                            return clean(1.-x/y) if y>0 and np.isfinite(y) else None
                        traces.append(dict(**info,metric=metric,tol=tol,candidate=am,control=bm,
                             min_possible=clean(a),min_point=clean(b),min_supported=clean(c),
                             ref_possible=clean(u),ref_point=clean(v),ref_supported=clean(w),
                             saving=save(b,v),lower=save(c,u),upper=save(a,w),
                             identifiable=int(np.isfinite(c) and u>0 and c<u and np.isfinite(u))))
    write_table(DIR/'net.csv',nets);write_table(DIR/'grid.csv',traces)
    print('rows',len(nets),len(traces))
    for r in nets:
        if r['candidates']=='adaptive' and r['controls']=='extended' and r['panel'] in ('all','r0','r1','r2','r3','r4'):
            print(r['panel'],r['winner'],r['control'],np.round(np.array([float(r[x]) for x in ('ratio_gain','low','high')])*100.,3))
    for c in POOLS:
        q=[r for r in nets if r['candidates']=='adaptive' and r['controls']==c and r['panel'].startswith('C')]
        if q:print(c,sum(r['low']>0 for r in q),sum(r['high']<0 for r in q),sum(float(r['ratio_gain'])>0 for r in q))
if __name__=='__main__':result()
