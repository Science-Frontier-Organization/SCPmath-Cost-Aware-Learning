"""Small Llama-style decoder for the raw stories260K float checkpoint. CPU only."""
from pathlib import Path
import hashlib
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
ASSETS = HERE/'assets'
WEIGHTS = ASSETS/'stories260K/stories260K.bin'
CORPUS = ASSETS/'TinyStories-valid.txt'
TOK = ASSETS/'stories260K/tok512.model'
CHECK = {WEIGHTS:'b0a507e7ad0f626624f17112325e66691f9076d622e1d3274d103d00299f2696',
         CORPUS:'94e431816c4cce81ff71e4408ff8d3bda9a42e8d2663986697c3954288cb38b4',
         TOK:'dfff07d929db979913f166ec94a6f5ecad4c70cfed8eb5c9cbe7e464455e46f5'}


def read(asset):
    data = asset.read_bytes()
    if hashlib.sha256(data).hexdigest() != CHECK[asset]:
        raise ValueError(f'Check source revision: {asset}')
    return data


def examples():
    import sentencepiece as sp
    enc = sp.SentencePieceProcessor(model_proto=read(TOK))
    raw = list(dict.fromkeys(x.strip() for x in read(CORPUS).decode().split('<|endoftext|>') if x.strip()))
    order = np.random.default_rng(7841).permutation(len(raw))
    ids = enc.encode([raw[i] for i in order[:13000]], add_bos=True, num_threads=3)
    seen = set()
    rows = []
    for x in ids:
        if len(x) >= 129 and tuple(x[:129]) not in seen:
            seen.add(tuple(x[:129]))
            rows.append(x[:129])
    assert len(rows)>=11256
    return torch.tensor(rows, dtype=torch.long), enc


def rms(x,weight):
    return x * torch.rsqrt(x.square().mean(-1,keepdim=True)+1e-5) * weight


def rotate(x,cos,sin):
    # Adjacent real and imaginary coordinates of each feature pair.
    even,odd = x[...,::2],x[...,1::2]
    return torch.stack([even*cos-odd*sin, even*sin+odd*cos],-1).flatten(-2)


class SmallLM(nn.Module):
    def __init__(self, keep=(0,1,2,3,4)):
        super().__init__()
        raw=read(WEIGHTS)
        assert tuple(np.frombuffer(raw, dtype='<i4',count=7))==(64,172,5,8,4,512,512)
        vals=torch.from_numpy(np.frombuffer(raw,dtype='<f4',offset=28).copy())
        start=0
        def grab(*dim):
            nonlocal start
            n=int(np.prod(dim))
            z=vals[start:start+n].view(*dim)
            start+=n
            if len(dim)>1 and dim[0]==5:
                z=z[list(keep)]
            return nn.Parameter(z.clone())
        self.emb=grab(512,64)
        self.an=grab(5,64)
        self.wq=grab(5,64,64)
        self.wk=grab(5,32,64)
        self.wv=grab(5,32,64)
        self.wo=grab(5,64,64)
        self.fn=grab(5,64)
        self.w1=grab(5,172,64)
        self.w2=grab(5,64,172)
        self.w3=grab(5,172,64)
        self.norm=grab(64)
        assert len(vals)==start+4096
        self.register_buffer('cos',vals[start:start+2048].view(512,1,4))
        self.register_buffer('sin',vals[start+2048:].view(512,1,4))
        self.n=len(keep)
        assert (self.cos[0]==1).all() and (self.sin[0]==0).all()

    def forward(self,tokens,cache=None,pos=0,last=False):
        b,t=tokens.shape
        x=F.embedding(tokens,self.emb)
        cs,sn=self.cos[pos:pos+t],self.sin[pos:pos+t]
        for i in range(self.n):
            a=rms(x,self.an[i])
            q=rotate(F.linear(a,self.wq[i]).view(b,t,8,8),cs,sn)
            k=rotate(F.linear(a,self.wk[i]).view(b,t,4,8),cs,sn)
            v=F.linear(a,self.wv[i]).view(b,t,4,8)
            if cache is not None:
                cache[i,0,:b,pos:pos+t].copy_(k)
                cache[i,1,:b,pos:pos+t].copy_(v)
                k,v=cache[i,:,:b,:pos+t]
            assert pos==0 or t==1
            k=k.repeat_interleave(2,dim=2)
            v=v.repeat_interleave(2,dim=2)
            a=F.scaled_dot_product_attention(q.transpose(1,2),k.transpose(1,2),v.transpose(1,2),
                                             is_causal=t>1)
            x=x+F.linear(a.transpose(1,2).reshape(b,t,64),self.wo[i])
            h=rms(x,self.fn[i])
            x=x+F.linear(F.silu(F.linear(h,self.w1[i]))*F.linear(h,self.w3[i]),self.w2[i])
        if last:
            x=x[:,-1]
        return F.linear(rms(x,self.norm),self.emb)


def models():
    return SmallLM().requires_grad_(False).eval(), SmallLM((0,2,4))


@torch.inference_mode()
def self_test():
    data,enc=examples()
    teacher,student=models()
    for model in [teacher,student]:
        x=data[:4,:42]
        all_logits=model(x)
        cache=torch.empty(model.n,2,len(x),68,4,8)
        out=model(x[:,:8],cache,0)
        logits=[out]
        for j in range(8,x.shape[1]):
            logits.append(model(x[:,j:j+1],cache,j))
        err=(torch.cat(logits,dim=1)-all_logits).abs().max().item()
        assert err<.001,err
        loss=F.cross_entropy(model(data[:32,:128]).reshape(-1,512),data[:32,1:129].flatten())
        print('layers, params, NLL, KV max abs error:',model.n,sum(p.numel() for p in model.parameters()),loss.item(),err)
    x=[1]
    for _ in range(28):
        x.append(teacher(torch.tensor([x]),last=True).argmax().item())
    print('Greedy check:',enc.decode(x))
    assert enc.decode(x).startswith('Once upon a time')
    print('Unique stories:',len(data))


if __name__=='__main__':
    self_test()
