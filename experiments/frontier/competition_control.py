"""Strong controls. Difference between an oracle and a full rule with the same information."""
from tighten import one,exact
from utils import table,write_table
import numpy as np
def main():
    controls={};rows=[]
    for tag in 'ABCD':
        for g in (1.,1.05,1.1,1.2,1.25,1.35,1.5):
            key=tag,g
            z=one(tag,1.,g)
            assert z['k']==z['m']
            controls[key]=z
    for x in table('synth/integer_competition.csv'):
        g=float(x['variance_width']);d=float(x['delta_max'])
        tag=x['cost_family']
        k,m,lam=[list(map(f,x[s].split('|'))) for s,f in [('k',int),('m',int),('lam',float)]]
        r=exact(tag,d,g,k,m,lam)
        f=controls[tag,g]
        assert r['exact_cost']==x['exact_cost'] and float(x['saving_ub'])==r['saving_ub']
        # Add the complete-only feasible rule to the nested family.
        achievable=min(1.-r['saving_lb'],1.-f['saving_lb'])
        lb=1-achievable/(1-f['saving_ub'])
        ub=1-(1.-r['saving_ub'])/(1.-f['saving_lb'])
        a=dict(cost_family=tag,variance_width=g,delta_max=d,margin_oracle_lb=1-achievable,
               margin_oracle_ub=r['saving_ub'],net_lb=max(0.,lb),net_ub=ub)
        if g==1.1 and d==.8:print(a)
        rows.append(a)
    write_table('synth/unknown_full_integer.csv',list(controls.values()))
    write_table('synth/robust_same_information.csv',rows)
if __name__=='__main__':main()
