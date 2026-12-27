"""Audit any failure in the added quadratic diagnostic, before interpreting the primary table."""
import sys,traceback
from binary_parts import *
def inspectcase(i,key):
    picks=read_json(HERE/'lock.json')['picks']
    lookup={(int(s['case']),s['method']):s for s in table(DIR/'summary.csv') if s['level']=='100'}
    try:
        parts(i,picks[i],lookup)
    except AssertionError as e:
        t=e.__traceback__
        while t.tb_next:t=t.tb_next
        d=t.tb_frame.f_locals
        print('CHECK',i,CASES[i],d.get('method'),t.tb_lineno,flush=True)
        if 'unit' in d:
            print('ladder',d['ladder'])
            print('contexts',d['unit'][:,:5])
            print('theta',d['th'],'r',d['r'],'h',d['h'])
            print('birth',d['n'].mean(0),'finish',d['k'].mean(0))
            print('se',d['dif'].std()/np.sqrt(len(d['dif'])),'gap',d['dif'].mean())
        if not key:raise
if __name__=='__main__':
    for i in range(int(sys.argv[1]),int(sys.argv[2])):
        inspectcase(i,True)
