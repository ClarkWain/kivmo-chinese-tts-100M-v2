"""Harmonic power allocation with one predicted continuous scalar per frame."""
import torch,math
from torch import nn
from torch.nn import functional as F
def components(x,curves):
    hz=(curves[...,0]*.255+5.52).exp().clamp(84,578)
    prob=curves[...,3].sigmoid()
    freq=700.*torch.expm1(math.log1p(12000/700)*torch.arange(1,101,device=x.device)/101)
    r=freq/hz.unsqueeze(-1)
    group=r.round().long().clamp(0,32)
    shape=(math.pi*r).sin().square()
    amp=(x.clamp(-16,5)*2).exp()
    cap=(hz.unsqueeze(-1)/(140+group*23)).square().clamp_max(1.)
    shape=shape*cap*(group>0)*(group*hz.unsqueeze(-1)<2300.)
    return hz,prob,group,amp,shape
def features(x,c):
    hz,p,g,a,s=components(x,c)
    loga=x.amax(-1)
    bins=[]
    for left,right in [(0,10),(10,20),(20,32),(32,45),(45,62),(62,85),(85,100)]:
        z=a[...,left:right];total=z.sum(-1).clamp_min(1e-11)
        bins.extend([(.5*total.log()-loga).clamp(-10,2)*.25,(z*s[...,left:right]).sum(-1)/total])
    return torch.stack([c[...,0],p,loga*.25,c[...,1].clamp(-4,4),c[...,2].clamp(-4,4),*bins],-1)
def adjust(x,c,amount):
    hz,p,g,a,s=components(x,c)
    delta=-s*amount.unsqueeze(-1)
    def power(z):return torch.zeros_like(z).scatter_add(-1,g,z).gather(-1,g).clamp_min(1.e-20)
    correction=.5*(power(a).log()-power(a*(delta*2).exp()).log())
    out=(x+delta+correction).clamp(-16,5)
    return torch.where((s>0)&(amount.unsqueeze(-1)!=0),out,x)
class Balance(nn.Module):
    def __init__(self,local=True):
        super().__init__()
        self.local=local
        if local:
            self.net=nn.Sequential(nn.Linear(19*5,48),nn.SiLU(),nn.Linear(48,24),nn.SiLU(),nn.Linear(24,1))
            nn.init.zeros_(self.net[-1].weight);nn.init.constant_(self.net[-1].bias,-1.2)
        else:self.bias=nn.Parameter(torch.tensor(-1.2))
        self.enabled=True
    def gain(self,f):
        if self.local:
            z=f.transpose(1,2)
            near=F.avg_pool1d(z,5,1,2,count_include_pad=False)
            far=F.avg_pool1d(z,15,1,7,count_include_pad=False)
            pad=F.pad(z,(3,3),mode='replicate')
            w=self.net(torch.cat([z,near,far,pad[:,:,:-6]-z,pad[:,:,6:]-z],1).transpose(1,2)).squeeze(-1)
            w=F.avg_pool1d(w[:,None],5,1,2,count_include_pad=False)[:,0]
        else:w=self.bias
        return (1.9*w.sigmoid()-.4)*f[:,:,1].square()
    def forward(self,x,c):
        if not self.enabled:return x
        return adjust(x,c,self.gain(features(x,c)))
