"""Compact contextual reading classifier. Prediction precedes spoken tone changes."""
import math,re,torch
from torch import nn
from torch.nn import functional as F
class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv=nn.Linear(256,768)
        self.projection=nn.Linear(256,256)
        self.norm=nn.LayerNorm(256,eps=1.e-12)
        self.increase=nn.Linear(256,1024);self.decrease=nn.Linear(1024,256)
        self.final=nn.LayerNorm(256,eps=1.e-12);self.drop=nn.Dropout(.08)
    def forward(self,h,valid):
        b,n,_=h.shape
        q,k,v=self.qkv(h).view(b,n,3,4,64).permute(2,0,3,1,4).unbind(0)
        z=F.scaled_dot_product_attention(q,k,v,attn_mask=valid[:,None,None,:],dropout_p=.06 if self.training else 0.)
        h=self.norm(h+self.drop(self.projection(z.transpose(1,2).reshape(b,n,256))))
        return self.final(h+self.drop(self.decrease(F.gelu(self.increase(h)))))
class Reader(nn.Module):
    def __init__(self,chars,labels):
        super().__init__()
        self.emb=nn.Embedding(chars,256,padding_idx=0)
        self.pos=nn.Embedding(96,256)
        self.norm=nn.LayerNorm(256,eps=1.e-12);self.drop=nn.Dropout(.12)
        self.blocks=nn.ModuleList([Block()for _ in range(6)])
        self.merge=nn.Sequential(nn.Linear(256*3,256),nn.GELU(),nn.LayerNorm(256),nn.Dropout(.18))
        self.choose=nn.Embedding(labels,256,padding_idx=0)
        self.base=nn.Embedding(labels,1,padding_idx=0)
        nn.init.normal_(self.choose.weight,std=.018);nn.init.zeros_(self.base.weight)
    def encode(self,x):
        h=self.drop(self.norm(self.emb(x)+self.pos.weight[None,:x.shape[1]]))
        for layer in self.blocks:h=layer(h,x.ne(0))
        return h
    def forward(self,x,p,candidates):
        h=self.encode(x);batch=torch.arange(len(p),device=x.device)
        l,u,r=[h[batch,p+i]for i in (-1,0,1)]
        z=self.merge(torch.cat((l,u,r),dim=-1))+.5*u
        score=(self.choose(candidates)*z[:,None]).sum(-1)+self.base(candidates).squeeze(-1)
        return score.float().masked_fill(candidates==0,-1.e4)
def tokens(vocab,s,i):
    # A single marked position sees up to 36 left and 36 right characters.
    a=max(0,i-36);b=min(len(s),i+37)
    return [2]+[vocab.get(c.lower(),1)for c in s[a:b]]+[3],i-a+1
def decision(logits):
    top=logits.topk(2,dim=1)
    return top.indices[:,0],top.values[:,0]-top.values[:,1]
