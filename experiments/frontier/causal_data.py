"""Aligned 512-position causal segments. Every true token, every story has positive mass."""
from corpus import Stories, W,OUT
import numpy as np
from chain import COSTS,flops,UNIT
M=8
SEQ=OUT/'causal'
class Segments:
    def __init__(self,name):
        d=Stories(name)
        self.N=d.N
        self.story_lengths=d.lengths
        self.name=name
        self.stories=d
        begin=np.where(d.j%M==0)[0]
        self.begin=begin
        self.offset=d.j[begin]*W
        self.owner=d.owner[begin]
        self.L=np.minimum(M*W,d.lengths[self.owner]-self.offset)
        self.K=(self.L+W-1)//W
        self.n=len(begin)
        self.targ=self.L/d.lengths[self.owner]/d.N
        self.P=np.bincount(self.K-1,self.targ,minlength=M)
        assert (self.P>=0).all() and np.isclose(self.P.sum(),1)
        self.padded=np.zeros((self.n,M*W+1),np.int16)
        for i,(s,k,v) in enumerate(zip(begin,self.K,self.L)):
            sub=d.blocks[s:s+k]
            assert np.all(sub[:-1,-1]==sub[1:,0])
            self.padded[i,1:k*W+1]=sub[:,1:].ravel()
            self.padded[i,0]=sub[0,0]
        assert (np.bincount(self.owner,self.L)==d.lengths).all()
        assert np.allclose(np.bincount(self.owner,self.targ),1/d.N)
        self.cost=COSTS[self.K]
        self.actual=flops(self.L)
        # Extra fractional work for the final 64-token batch is an implementation choice.
        self.chunk=np.arange(M)
        self.paid=(self.chunk[None,:]<self.K[:,None])*W
        self.valid=(self.L[:,None]-W*self.chunk).clip(0,W)
        assert np.all(self.valid.sum(1)==self.L)
    def increments(self,pad=True):
        z=np.minimum(np.arange(M+1)[None,:]*W,(self.K*W if pad else self.L)[:,None])
        return np.diff(flops(z),axis=1)/UNIT
    def attach(self):
        import torch
        self.x=torch.from_numpy(self.padded[:,:-1].astype(np.int64))
        self.y=torch.from_numpy(self.padded[:,1:].astype(np.int64))
        self.ok=torch.arange(W*M)[None,:]<torch.from_numpy(self.L)[:,None]
        self.tail=self.ok&(torch.from_numpy(self.offset)[:,None]+torch.arange(W*M)[None,:]>=
                            torch.from_numpy(2*self.story_lengths[self.owner]//3)[:,None])
        self.y[~self.ok]=-100
        return self
def main():
    for split in ['train','probe']:
        d=Segments(split)
        print(split,d.N,d.n,d.targ@d.cost/UNIT,d.targ@d.actual/UNIT,d.P,np.bincount(d.K))
        print(np.max(abs(d.increments().sum(1)-d.cost/UNIT)))
if __name__=='__main__':main()
