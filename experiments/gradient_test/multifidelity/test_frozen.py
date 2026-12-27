"""Score only development-selected and fixed diagnostic steps. No search on test scores."""
import json
import numpy as np
import torch
from train import SEEDS,RUN,RAW,WORK,models,datasets,evaluate,targets
from analysis import log

def evaluate_selected(seeds):
    selection=json.loads((RUN/'frozen.json').read_text())['evaluate']
    _,dev,test=datasets()
    t,s=models()
    tdev=targets(t,dev)
    ttest=targets(t,test)
    if SEEDS[0] in seeds:
        np.save(RUN/'teacher_test.npy',evaluate(t,test,ttest).numpy())
        np.save(RUN/'initial_test.npy',evaluate(s,test,ttest).numpy())
    for method,steps in selection.items():
        for seed in seeds:
            for k in steps:
                where=WORK/f'{method}_{seed}'/f'{k}.pt'
                s.load_state_dict(torch.load(where,weights_only=True,map_location='cpu'))
                scores=evaluate(s,dev,tdev).numpy()
                np.testing.assert_allclose(scores,np.load(RAW/f'{method}_{seed}_{k}_dev.npy'),rtol=0,atol=3e-6)
                assert abs(scores[:,1].mean()-log(method,seed)[k]['dev_ce']) < 3e-6
                arr=evaluate(s,test,ttest).numpy()
                np.save(RAW/f'{method}_{seed}_{k}_test.npy',arr)
        print('checked',method,steps,flush=True)

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('--seeds',nargs='+',type=int,default=SEEDS)
    evaluate_selected(p.parse_args().seeds)
