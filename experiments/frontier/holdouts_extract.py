"""Frozen holdout extractions. Output namespaces separate from all prior experiments."""
from pathlib import Path
from engine import model,load_state,RUN,Stories,tensors,OUT
from causal_data import SEQ,Segments
from utils import hash_of,read_json
from causal_grad import measure
import probe,storygram
def verify_lock():
    p=read_json(SEQ/'grad'/'pilot_lock.json')
    for name,sha in p['files'].items():assert hash_of(SEQ/'grad'/name)==sha
def causal():
    verify_lock()
    te=Segments('extra').attach()
    tr=Segments('train').attach()
    for t in (0,4096):
        _,net=model.models()
        if t:load_state(net,RUN/'snapshots'/f'full-04-800-{t}.npz')
        measure(net,te,tr,t)
def blocks():
    probe.TARGET=storygram.TARGET=OUT/'hold64'
    probe.TARGET.mkdir(parents=True,exist_ok=True)
    te=tensors(Stories('extra'))
    tr=tensors(Stories('train'))
    for t in (0,4096):
        probe.diagnostics(t,te,tr)
        storygram.cross(t,te)
if __name__=='__main__':
    causal()
    blocks()
