"""Rerun the locked readout with the same clipping as the original development head.
The pilot selections, training and outcomes remain read-only. Keep the failed first version.
"""
import binary_guard_report as r
import binary_lab as bl
from binary_integrate import head as positive_only,evaluate
from utils import write_table,write_json,hash_of
import numpy as np
clip=[]
def predict(theta,q,m,pick,half=False):
    # Non-stratified IPW or linear corrections may be outside [0,1] before the fixed smoothing rule.
    y=bl.smooth(q[:,None],m[:,None],[pick])[:,0]
    yh=bl.smooth(q[:,None],m[:,None],[0])[:,0]
    j=len(clip)%len(r.NAMES)
    rows=dict(index=len(clip)//len(r.NAMES),arm=r.NAMES[j],pick=pick,
           raw_violations=int(((q<0.)|(q>1.)).sum()),clipped=int(((y<=1.e-7)|(y>=1.-1.e-7)).sum()),
           half_clipped=int(((yh<=1.e-7)|(yh>=1.-1.e-7)).sum()))
    clip.append(rows)
    z=evaluate(theta,y)
    if half:z=np.column_stack((z,evaluate(theta,yh)[:,0]))
    if j in (*bl.STRAT,11,12):
        assert rows['raw_violations']==rows['clipped']==rows['half_clipped']==0
        assert np.max(abs(z-positive_only(theta,q,m,pick,half)))<1.e-13
    return z
def main():
    assert r.locked()['inputs']==r.inputs()
    r.head=predict
    r.main()
    assert len(clip)==len(r.SCENES)*len(r.NAMES)
    write_table(r.REPORT/'clipping.csv',clip)
    write_json(r.REPORT/'readout.json',dict(parent=hash_of('binary_guard_report.py'),
         corrected=hash_of(__file__),violations=sum(v['raw_violations'] for v in clip),
         clipped=sum(v['clipped'] for v in clip),half=sum(v['half_clipped'] for v in clip)))
if __name__=='__main__':main()
