"""Exact empirical means for the length-normalized biased controls.
Only aggregate gradients required. Includes an independent batch-vs-cell mean check.
"""
from probe import TARGET
from engine import *
def run(t,d):
    p=TARGET/f'bias_{t}.npz'
    if p.exists():return
    _,net=model.models()
    if t:load_state(net,RUN/'snapshots'/f'full-04-800-{t}.npz')
    src=np.load(TARGET/f'probe_{t}.npz')
    scale,axis=src['scale'],src['axis']
    scores=[]
    for h in [0,2,4,6]:
        selected=np.arange(len(d.x)) if not h else np.where(d.j<h)[0]
        net.zero_grad(set_to_none=True)
        bias=np.zeros(512,float)
        for j in range(0,len(selected),40):
            rows=selected[j:j+40]
            length=d.lengths[d.owner[rows]]
            w=(1./((np.minimum(length,h*W) if h else length)*d.N)).astype('f')
            logits=net(d.x[rows])
            y=d.y[rows]
            loss=F.cross_entropy(logits.flatten(0,1),y.flatten(),reduction='none').reshape(-1,W)
            weight=torch.from_numpy(w)
            (loss.sum(1)@weight).backward()
            o=logits.detach().softmax(-1)
            o.scatter_add_(2,y.clamp_min(0).unsqueeze(2),-torch.ones_like(y,dtype=o.dtype).unsqueeze(2))
            o.masked_fill_((y<0).unsqueeze(2),0)
            bias+=(o.sum(1)*weight[:,None]).sum(0).numpy()
        g=torch.cat([v.grad.flatten() for v in net.parameters()]).double().numpy()
        scores.append([g,g*scale,np.array([axis@g]),bias])
    gram=np.array([np.stack(seq)@np.stack(seq).T for seq in zip(*scores)])
    rel=gram[:,0,0]/(src['mean_sum'].sum((1,2))/d.N**2)-1
    assert np.max(np.abs(rel))<1e-4,rel
    serialize(p,cuts=np.array([0,2,4,6]),gram=gram,check=rel)
    print(t,rel,flush=True)
if __name__=='__main__':
    d=tensors(Stories('probe'))
    for t in [0,1024,2048,4096]:run(t,d)
