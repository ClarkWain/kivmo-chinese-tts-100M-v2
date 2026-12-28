"""Voiced support and strength estimated on a native student render. No external pitch extractor."""
import math
from torch import nn
import torch
from torch.nn import functional as F
from source_balance import features,adjust
def smooth(x,k):
    return F.avg_pool1d(x.transpose(1,2),k,1,k//2,count_include_pad=False).transpose(1,2)
def observe(w,ref=None):
    # Maximum normalized correlation across the same 40ms window and lag set as the teacher labels.
    rows=F.pad(w,(480,480)).unfold(1,960,256)
    l=torch.arange(37,220,device=w.device)
    values=[]
    for frames in rows.split(768,dim=1):
        a=frames-frames.mean(-1,keepdim=True)
        sq=a.square().cumsum(-1)
        ac=torch.fft.irfft(torch.fft.rfft(a,n=2048).abs().square(),n=2048)
        nc=ac[...,l]/(sq[...,959-l]*(sq[...,[-1]]-sq[...,l-1])).clamp_min(1e-13).sqrt()
        q=nc.amax(-1).clamp(0,1)
        db=10*torch.log10(sq[...,-1].clamp_min(1.e-10)/960)
        values.append(torch.stack([q,db],-1))
    x=torch.cat(values,1)
    if ref is None:ref=torch.quantile(x[:,:,1],.9,dim=1,keepdim=True)
    return torch.stack([x[:,:,0],x[:,:,1]-ref],2),ref
def neighborhood(x,curve,w):
    observed,ref=observe(w)
    f=features(x,curve)
    level=observed[:,:,1].clamp(-42,8)
    hist=torch.stack([observed[:,:,0],level/12,curve[:,:,3].clamp(-6,6)/4,torch.sigmoid(curve[:,:,3])*(1-observed[:,:,0])],2)
    return torch.cat([f,hist],2),observed,ref
class Sustain(nn.Module):
    def __init__(self):
        super().__init__()
        self.context=nn.Sequential(nn.Linear(23,48),nn.SiLU(),nn.Linear(48,32),nn.SiLU())
        self.mixed=nn.Sequential(nn.Linear(32*6,80),nn.SiLU(),nn.Dropout(.085),nn.Linear(80,48),nn.SiLU())
        self.classes=nn.Linear(48,3)
        self.level=nn.Linear(48,1)
        self.quantity=nn.Sequential(nn.Linear(48+4,32),nn.SiLU(),nn.Linear(32,1))
    def forward(self,f):
        z=self.context(f);pad=F.pad(z.transpose(1,2),(8,8),mode='replicate').transpose(1,2)
        h=self.mixed(torch.cat([z,smooth(z,5),smooth(z,15),smooth(z,35),pad[:,:-16]-z,pad[:,16:]-z],2))
        state=self.classes(h)
        level=5.5*torch.tanh(self.level(h))
        magnitude=self.quantity(torch.cat([h,f[:,:,-4:]],2))
        return state,level,magnitude
    def corrections(self,f):
        scores,level,strength=self(f)
        prob=scores.softmax(-1)
        trust=((prob[:,:,:1]-.26)/.42).clamp(0,1)
        voice=((f[:,:,1:2]-.4)/.5).clamp(0,1)
        active=((f[:,:,20:21]*12+28.)/11.).clamp(0,1)
        allow=trust*voice*active
        risk=((.93-f[:,:,19:20])/.30).clamp(0,1)
        sh=smooth(1.8*strength.sigmoid()*risk*allow,5)
        gain=smooth(level*allow,9)
        return sh.squeeze(-1),gain.squeeze(-1),prob
    def render(self,decoder,x,curve,mode='joint'):
        w=decoder(x)
        if mode=='off':return w
        f,obs,ref=neighborhood(x,curve,w)
        sh,g,prob=self.corrections(f)
        if mode=='energy':sh=torch.zeros_like(sh)
        if mode=='harmonic':g=torch.zeros_like(g)
        if mode=='shifted':sh=sh.roll(8,1);g=g.roll(8,1)
        if bool((sh>.002).any()):
            z=decoder(adjust(x,curve,sh))
        else:z=w
        return amplify(z,g)
def amplify(y,g):
    t=torch.arange(y.size(1),device=y.device)/256.
    i=t.long();j=(i+1).clamp_max(g.size(1)-1)
    delta=torch.lerp(g[:,i],g[:,j],t-i)
    return y*torch.exp(delta*(math.log(10)/20.))
