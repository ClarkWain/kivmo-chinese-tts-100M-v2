"""Source-template side information for the full acoustic trajectory. No vocoder modification."""
from gesture_head import Gesture,nn,torch,F
import math
class Harmonic(Gesture):
    def __init__(self,*args):
        super().__init__(*args)
        self.period=nn.Sequential(nn.Linear(200,32,bias=False),nn.Linear(32,384,bias=False))
        nn.init.orthogonal_(self.period[0].weight)
        nn.init.zeros_(self.period[1].weight)
        grid=700.*torch.expm1(math.log1p(12000/700)*torch.arange(102)/101)
        self.register_buffer('freqs',grid[1:-1],persistent=False)
        self.register_buffer('widths',(grid[2:]-grid[:-2])*.5,persistent=False)
        self.forced=None
        self.wrong=False
        self.scale=1.
    def spectrum(self,x):
        f0=(x.float()*.255+5.52).exp().clamp(84,578)[:,:,None]
        ratio=self.freqs/f0
        phase=2*math.pi*ratio
        attenuation=(21.**2+(self.widths*.39).square())*(2*math.pi**2)/f0.square()
        # Smooth band-limited harmonic source with energy falling at unresolved harmonics.
        a=torch.exp(-attenuation)
        return a*phase.cos()+.36*a.pow(4)*(phase*2).cos()
    def condition(self,cond,curves,valid,f0=None,prob=0.):
        x=curves[:,:,0].float()
        voiced=curves[:,:,3].float().sigmoid()
        gate=voiced**1.45*valid
        if f0 is not None:
            # Use measured F0, without changing the student's voicing mask or its planner.
            measured=f0>76.
            direct=(f0.clamp_min(76).log()-5.52)/.255
            take=torch.rand((len(x),1),device=x.device)<prob
            x=torch.where(take&measured,direct,x)
        elif self.forced is not None:x=self.forced
        elif self.wrong:
            # Shift the actual predicted values only among voiced positions.
            x=x.clone()
            for i in range(len(x)):
                m=voiced[i].gt(.5)&valid[i]
                x[i,m]=torch.roll(x[i,m],11)
        tpl=self.spectrum(x)*gate[:,:,None]
        return cond+self.scale*self.period(tpl.reshape(len(x),-1,200)).float()
    def aligned(self,z,d,style,nframes):
        cond,prior,control,valid,a,b=super().aligned(z,d,style,nframes)
        return self.condition(cond,control,valid),prior,control,valid,a,b
