"""Bounded register displacement and centered shape residual on the original synthesis clock."""
from torch import nn
import math,torch
from torch.nn import functional as F
K=12*.255/math.log(2)
def sample(q,d):
    pos=d.cumsum(1)-d
    t=pos[:,:,None]+(torch.arange(7,device=d.device)+.5)*d[:,:,None]/7.-.5
    t=t.clamp(0,q.size(1)-1)
    i=torch.arange(len(d),device=d.device)[:,None,None]
    return torch.lerp(q[i,t.long()],q[i,t.ceil().long()],(t-t.floor()).unsqueeze(-1))
def avg(x,w):
    return (x*w).sum((1,2),keepdim=True)/w.sum((1,2),keepdim=True).clamp_min(.001)
def bezier(x,u):
    return x[...,0:1]*(1-u)**2+x[...,1:2]*2*u*(1-u)+x[...,2:3]*u.square()
class PhraseField(nn.Module):
    def __init__(self):
        super().__init__()
        self.inp=nn.Sequential(nn.LayerNorm(396),nn.Linear(396,48),nn.SiLU(),nn.Dropout(.15))
        self.local=nn.Sequential(nn.Linear(48+21+10+9+8,64),nn.SiLU())
        self.shape=nn.Sequential(nn.Linear(64*4,80),nn.SiLU(),nn.Dropout(.12),nn.Linear(80,3))
        self.center=nn.Sequential(nn.Linear(64+5,36),nn.SiLU(),nn.Dropout(.12),nn.Linear(36,1))
        self.scale=nn.Sequential(nn.Linear(128,32),nn.SiLU(),nn.Linear(32,2))
        for m in (self.shape,self.center):
            nn.init.zeros_(m[-1].weight);nn.init.zeros_(m[-1].bias)
    def forward(self,z,seq,d,q):
        speech=seq[:,:,0]>=4;mask=speech[:,:,None]
        p=q[:,:,:,0];on=q[:,:,:,3].sigmoid()
        w=mask*on.square()*d[:,:,None].float().clamp(max=42)
        pitch=avg(p,w)
        var=avg((p-pitch).square(),w).clamp_min(.002).sqrt()
        pos=speech.cumsum(1);n=pos[:,-1:].clamp_min(1)
        lead=(seq[:,:,3]==4)&(pos==1)
        stat=torch.stack([d.float().clamp_min(1).log()-2.8,pos/n,(n-pos).clamp(0,6)/6.,(pos==1).float(),lead.float(),(pos==n).float(),
            F.pad((seq[:,:-1,0]==1).float(),(1,0)),(seq[:,:,1]==5).float()],-1)
        feat=torch.cat([self.inp(z),(p-pitch).clamp(-3,3),q[:,:,:,1].clamp(-2,3),on,F.one_hot(seq[:,:,1],10),F.one_hot(seq[:,:,3],9),stat],2)
        h=self.local(feat)*mask
        group=(seq[:,:,0]==1).long().cumsum(1)
        a=(group[:,:,None]==group[:,None,:]).float()*speech[:,None,:]
        pooled=(a@h)/a.sum(2,keepdim=True).clamp_min(1)
        allmean=h.sum(1,keepdim=True)/n[:,:,None]
        head=torch.cat([allmean,pitch,var,avg(q[:,:,:,1],w),lead.any(1).float()[:,None,None],n[:,:,None]/25],2)
        register=2.8*torch.tanh(self.center(head))
        knots=2.4*torch.tanh(self.shape(torch.cat((h,pooled,F.pad(h[:,:-1],(0,0,1,0)),F.pad(h[:,1:],(0,0,0,1))),2)))
        local=bezier(knots,(torch.arange(7,device=z.device)+.5)/7.)
        local=(local-avg(local,w))*mask
        variability=self.scale(torch.cat([h,pooled],2).detach()).sigmoid()
        return register,local,variability,w
    def make(self,z,seq,d,q,seed,mode):
        base,local,var,w=self(z,seq,d,q)
        y=base+local
        if mode=='shape':y=local
        elif mode=='register':y=base.expand_as(local)
        elif mode in ('phrase','independent'):
            gen=torch.Generator().manual_seed((int(seed)+713559)%2**32)
            draw=torch.randn(seq.size(1),generator=gen).to(z.device).clamp(-2.4,2.4)
            if mode=='phrase':
                group=(seq[:,:,0]==1).long().cumsum(1)[0]
                # Neighbor dependence vanishes across a punctuation boundary.
                prev=F.pad(draw[:-1],(1,0));nxt=F.pad(draw[1:],(0,1))
                same=group[1:]==group[:-1]
                draw=draw+.68*var[0,:,1]*(prev*F.pad(same,(1,0))+nxt*F.pad(same,(0,1)))
            noise=draw[None,:,None]*(.35+var[:,:,:1])
            noise=noise-avg(noise,w)
            raw=q[:,:,:,0]*K+y;direction=raw-avg(raw,w)
            noise=noise-direction*avg(noise*direction,w)/avg(direction.square(),w).clamp_min(.01)
            noise=noise-avg(noise,w)
            size=avg(noise.square(),w).sqrt().clamp_min(.01)
            y=y+.72*noise/size
        return y.clamp(-3.,3.)*(seq[:,:,0]>=4)[:,:,None]
def frames(y,d,q):
    n=q.size(1);t=torch.arange(n,device=q.device)
    ix=torch.searchsorted(d[0].cumsum(0),t,right=True).clamp_max(d.size(1)-1)
    pos=(d[0].cumsum(0)-d[0])[ix]
    phi=((t-pos+.5)*7/d[0,ix].clamp_min(1)-.5).clamp(0.,6.)
    a=y[0,ix,phi.long()];b=y[0,ix,phi.ceil().long()]
    delta=torch.lerp(a,b,phi-phi.floor())*q[0,:,3].sigmoid().square()
    delta=F.avg_pool1d(delta[None,None],5,1,2,count_include_pad=False)[0,0]
    return delta/K
