"""Cross-story full-gradient Grams give exact reweighted means in bootstrap draws."""
from probe import TARGET
from engine import *
def cross(t,d):
    p=TARGET/f'cross_{t}.npz'
    if p.exists():return
    _,net=model.models()
    if t:load_state(net,RUN/'snapshots'/f'full-04-800-{t}.npz')
    src=np.load(TARGET/f'probe_{t}.npz')
    scale=torch.from_numpy(src['scale'])
    mat=torch.empty((d.N,COUNT))
    off=torch.empty((d.N,512))
    for i in range(d.N):
        r=slice(d.starts[i],d.starts[i]+d.counts[i])
        y=d.y[r]
        out=net(d.x[r])
        ce=F.cross_entropy(out.flatten(0,1),y.flatten(),reduction='sum')/int(d.lengths[i])
        mat[i]=torch.cat([v.flatten() for v in torch.autograd.grad(ce,tuple(net.parameters()))])
        b=out.detach().softmax(-1)
        b.scatter_add_(2,y.clamp_min(0).unsqueeze(2),-torch.ones_like(y,dtype=b.dtype).unsqueeze(2))
        b.masked_fill_((y<0).unsqueeze(2),0)
        off[i]=b.sum((0,1))/int(d.lengths[i])
    grams=torch.zeros((4,d.N,d.N),dtype=torch.float64)
    for j in range(0,COUNT,4096):
        g=mat[:,j:j+4096].double()
        r=g*scale[None,j:j+4096]
        grams[0]+=g@g.T
        grams[1]+=r@r.T
    a=torch.from_numpy(src['direction'].sum(1))
    grams[2]=a[:,None]*a[None,:]
    grams[3]=off.double()@off.T.double()
    arr=grams.numpy()
    e=abs(arr.sum((1,2))/src['mean_sum'].sum((1,2))-1)
    pdiag=src['dot'].sum((2,3))
    rel=np.abs(np.diagonal(arr,axis1=1,axis2=2)-pdiag)/np.maximum(1e-10,pdiag)
    assert rel.max()<1.e-4 and e.max()<1.e-4,(rel.max(),e)
    serialize(p,gram=arr,check=e,rel=rel.max())
    print(t,rel.max(),e,flush=True)
if __name__=='__main__':
    d=tensors(Stories('probe'))
    for t in [0,1024,2048,4096]:cross(t,d)
