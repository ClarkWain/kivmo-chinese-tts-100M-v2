"""Context-sensitive sentence direction. Acoustic and pronunciation weights stay frozen."""
import math
import torch
from torch import nn
from torch.nn import functional as F
TAGS=('chat','comfort','surprise','serious','kids')

def encode_pair(vocab,left,now):
    a=left[-46:]
    b=now if len(now)<=46 else now[:23]+now[-23:]
    cv=lambda s:[vocab.get(x.lower(),1)for x in s]
    return [2]+cv(a)+[3]+cv(b)+[3],len(a)+1

def inputs(vocab,pairs,device):
    seq,split=zip(*(encode_pair(vocab,l,t)for l,t in pairs))
    size=(max(map(len,seq))+7)//8*8
    return torch.tensor([x+[0]*(size-len(x))for x in seq],device=device),torch.tensor(split,device=device)

class Delta(nn.Module):
    def __init__(self,n,m,r):
        super().__init__()
        self.down=nn.Linear(n,r,bias=False)
        self.up=nn.Linear(r,m,bias=False)
        nn.init.zeros_(self.up.weight)
    def forward(self,x):
        return self.up(self.down(F.dropout(x,.08,self.training)))

class Intent(nn.Module):
    def __init__(self,rank=16):
        super().__init__()
        self.rank=rank
        if rank:
            self.mods=nn.ModuleList([nn.ModuleList([Delta(256,768,rank),Delta(256,256,rank),
                Delta(256,1024,rank),Delta(1024,256,rank)])for j in range(6)])
        self.mix=nn.Parameter(torch.zeros(3))
        self.reduce=nn.Sequential(nn.LayerNorm(256),nn.Linear(256,128),nn.GELU())
        self.head=nn.Sequential(nn.LayerNorm(128*5+1),nn.Dropout(.18),nn.Linear(128*5+1,128),
                    nn.GELU(),nn.LayerNorm(128),nn.Dropout(.20),nn.Linear(128,len(TAGS)))
    def adapt(self,m,delta,h,valid):
        b,t,_=h.shape
        q,k,v=(m.qkv(h)+delta[0](h)).view(b,t,3,4,64).permute(2,0,3,1,4).unbind(0)
        x=F.scaled_dot_product_attention(q,k,v,attn_mask=valid[:,None,None,:])
        x=x.transpose(1,2).reshape(b,t,256)
        h=m.norm(h+m.projection(x)+delta[1](x))
        u=F.gelu(m.increase(h)+delta[2](h))
        return m.final(h+m.decrease(u)+delta[3](u))
    def forward(self,reader,x,split):
        valid=x.ne(0);idx=torch.arange(x.size(1),device=x.device)[None,:]
        left=(idx>0)&(idx<split[:,None])
        now=(idx>split[:,None])&(idx<valid.sum(1,keepdim=True)-1)
        h=reader.norm(reader.emb(x)+reader.pos.weight[None,:x.size(1)])
        layers=[]
        for j,m in enumerate(reader.blocks):
            h=self.adapt(m,self.mods[j],h,valid)if self.rank else m(h,valid)
            if j in (1,3,5):layers.append(h)
        x0=sum(t*a for t,a in zip(layers,self.mix.softmax(0)))
        z=self.reduce(x0)
        def pool(mask):
            return (mask[:,:,None]*z).sum(1)/mask.sum(1,keepdim=True).clamp_min(1)
        a,b=pool(left),pool(now)
        return self.head(torch.cat([a,b,b-a,a*b,z[:,0],left.any(1,keepdim=True).float()],1))
def script(spoken,units,sections):
    starts=[];offset=0
    for w,phones,punc in units:
        i=spoken.find(w,offset)
        if i<0:raise ValueError('文字与发音单元不一致')
        starts.append(i);offset=i+len(w)
    starts.append(len(spoken))
    return [spoken[starts[a]:starts[b]].strip()for a,b in sections(units)]
def pairs(lines):
    return [(''.join(lines[max(0,i-2):i]),s)for i,s in enumerate(lines)]
def decide(probs,threshold):
    score,idx=max((p,-i)for i,p in enumerate(probs));tag=TAGS[-idx]
    fallback=score<threshold
    if fallback:tag='chat'
    strength=1. if tag=='chat'else min(1.12,.65+.47*score)
    return dict(style=tag,strength=round(strength,3),score=round(score,4),fallback=bool(fallback))
@torch.inference_mode()
def automatic(system,spoken,units,sections):
    lines=script(spoken,units,sections)
    work=pairs(lines);cfg=system.intent_config;sem=system.lex.semantic
    out=[]
    for start in range(0,len(work),32):
        xy=inputs(sem.cfg['chars'],work[start:start+32],system.dev)
        scores=system.intent(sem.model,*xy).float()
        if not torch.isfinite(scores).all():raise ArithmeticError('语气判断无效')
        out.extend(decide(p,cfg['threshold'])for p in (scores/cfg['temperature']).softmax(-1).tolist())
    return [dict(text=t,**r)for t,r in zip(lines,out)]
