"""kivmo-tts. Reading, duration and expression -> local acoustic events -> conditional flow -> Mel."""
import math
import torch
from torch import nn
import torch.nn.functional as F

def fourier(x,n):
    theta=torch.arange(0,n,2,device=x.device,dtype=torch.float32)*(-math.log(10000.)/n)
    a=x.float()[...,None]*theta.exp()
    return torch.cat((a.cos(),a.sin()),-1)

def rotate(x,c,s):
    a,b=x.chunk(2,-1)
    return torch.cat((a*c-b*s,a*s+b*c),-1)

def rotary(x):
    a=fourier(torch.arange(x.shape[1],device=x.device),64).to(x.dtype)
    return a.chunk(2,-1)
class Context(nn.Module):
    def __init__(self,d,w,drop=0.,ff=0):
        super().__init__()
        self.pre=nn.LayerNorm(d)
        self.qkv=nn.Linear(d,3*d,bias=False)
        self.att=nn.Linear(d,d)
        self.ln=nn.LayerNorm(d)
        self.conv=nn.Conv1d(d,d,w,padding=w//2,groups=d)
        self.ff=nn.Sequential(nn.Linear(d,ff or 3*d),nn.GELU(approximate='tanh'),nn.Dropout(drop),nn.Linear(ff or 3*d,d))
        self.drop=nn.Dropout(drop)
        self.gain=nn.Parameter(torch.full((3,d),.55))
    def forward(self,x,valid,cs,bias=None,g=None):
        b,t,d=x.shape
        m=valid[:,:,None]
        x=x+self.gain[0]*self.conv((x*m).transpose(1,2)).transpose(1,2)
        h=self.pre(x)
        if bias is not None:h=h*(1+g)+bias
        q,k,v=self.qkv(h).view(b,t,3,d//64,64).permute(2,0,3,1,4).unbind(0)
        c,s=(a.to(q.dtype) for a in cs)
        h=F.scaled_dot_product_attention(rotate(q,c,s),rotate(k,c,s),v,attn_mask=valid[:,None,None,:])
        x=x+self.gain[1]*self.drop(self.att(h.transpose(1,2).reshape(b,t,d)))
        h=self.ln(x)
        if bias is not None:h=h+bias
        return (x+self.gain[2]*self.drop(self.ff(h)))*m
class Frame(nn.Module):
    def __init__(self,d,k):
        super().__init__()
        self.n=nn.LayerNorm(d)
        self.c=nn.Conv1d(d,d,k,padding=k//2,groups=d)
        self.ff=nn.Sequential(nn.Linear(d,2*d),nn.GELU(approximate='tanh'),nn.Linear(2*d,d))
    def forward(self,x,m):
        u=self.n(x)*m
        v=self.c(u.transpose(1,2)).transpose(1,2)
        return (x+self.ff(u+v))*m
class Model(nn.Module):
    def __init__(self,n_units,n_words,d=384,flow=384):
        super().__init__()
        self.width=d
        self.phone=nn.Embedding(n_units,d,padding_idx=0)
        self.tone=nn.Embedding(10,d,padding_idx=0)
        self.written=nn.Embedding(n_words,96,padding_idx=0)
        self.project=nn.Linear(96,d,bias=False)
        self.boundary=nn.Embedding(9,d)
        self.slot=nn.Embedding(6,d)
        self.style=nn.Embedding(10,d);self.speed=nn.Embedding(3,d)
        self.color=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,d),nn.SiLU(),nn.Linear(d,d))
        self.text=nn.ModuleList(Context(d,5,.075) for _ in range(6))
        self.textnorm=nn.LayerNorm(d)
        self.bypass=nn.Linear(d,d,bias=False)
        self.length=nn.Sequential(nn.Conv1d(d,d,3,padding=1),nn.SiLU(),nn.Dropout(.12),
                nn.Conv1d(d,192,3,padding=1),nn.SiLU(),nn.Conv1d(192,2,1))
        self.span=nn.Sequential(nn.Linear(32,160),nn.SiLU(),nn.Linear(160,d))
        # Roughly 23.44 Hz. Supervision is placed at the actual 12.5 Hz teacher centres.
        self.coarse=nn.ModuleList(Context(d,7,.03) for _ in range(4))
        self.coarsenorm=nn.LayerNorm(d)
        self.bridge14=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,192))
        self.bridge28=nn.Linear(d,192)
        self.lift=nn.Linear(384,d)
        self.residual=nn.Linear(d,d)
        self.render=nn.ModuleList(Frame(d,k) for k in (9,7,7,5))
        self.prosody=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,128),nn.SiLU(),nn.Linear(128,4))
        self.hint=nn.Sequential(nn.Linear(4,128),nn.SiLU(),nn.Linear(128,d))
        self.prior=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,100))
        self.cond=nn.Linear((d+104)*2,flow)
        self.x=nn.Linear(200,flow)
        self.t=nn.Sequential(nn.Linear(128,flow),nn.SiLU(),nn.Linear(flow,flow*2))
        self.steps=nn.ModuleList(Context(flow,7) for _ in range(10))
        self.gains=nn.Parameter(torch.randn(10,flow)*.05)
        self.out=nn.Sequential(nn.LayerNorm(flow),nn.Linear(flow,200))
        self.subframe=nn.Sequential(nn.Linear(100+flow//2,160),nn.SiLU())
        self.local=nn.Conv1d(160,160,5,padding=2,groups=160)
        self.detail=nn.Linear(160,100)
        self.register_buffer('mean',torch.zeros(100));self.register_buffer('std',torch.ones(100))
        self.register_buffer('dmu',torch.tensor([0.,2.,2.,2.4,2.75,1.8]))
        self.register_buffer('dsigma',torch.tensor([1.,.94,.42,.45,.52,.63]))
    def encode(self,seq,ctrl,local_style=None):
        p,t,g,b,r=seq.unbind(2);m=(p!=0)[:,:,None]
        if self.training:
            # Explicit lexical fallback for characters and English words never seen in training.
            g=torch.where((g>=2)&(torch.rand(g.shape,device=g.device)<.28),1,g)
        style=self.color(self.style(ctrl[:,0])+.65*self.speed(ctrl[:,1]))[:,None] if local_style is None else local_style
        direct=self.phone(p)+.65*self.tone(t)+.27*self.slot(r)
        z=(direct+.34*self.project(self.written(g))+.52*self.boundary(b)+style)*m
        cs=rotary(z)
        for i,layer in enumerate(self.text):
            if i in (2,4):z=z+.22*style*m
            z=layer(z,p!=0,cs)
        z=(self.textnorm(z)+.34*self.bypass(direct)+.38*style)*m
        clock=self.length(z.transpose(1,2)).transpose(1,2).float()
        return z,clock,style
    def classes(self,seq,n_cn):
        x=seq[:,:,0]
        return torch.where(x<4,x,torch.where(x<n_cn,4,5))
    def durations(self,clock,cls,rate=1.):
        d=(clock[:,:,0]*self.dsigma[cls]+self.dmu[cls]).clamp(.05,4.87).exp()
        # Predict short optional boundaries separately from lexical phones.
        gap=(cls==1)
        d=torch.where(gap,1+(d-1)*torch.sigmoid(clock[:,:,1]*1.25),d)
        d=d*torch.where(cls>=4,1.025/rate,1./math.sqrt(rate))
        d=torch.maximum(d.round().long(),torch.where(cls==4,4,1))
        return d*(cls!=0)
    def aligned(self,z,ds,style,nframes):
        assert nframes%4==0
        batch,k,d=z.shape;device=z.device
        ds=ds.float();end=ds.cumsum(1)
        frame=torch.arange(nframes,device=device,dtype=torch.float32)[None].expand(batch,-1).contiguous()
        idx=torch.searchsorted(end,frame,right=True).clamp_max(k-1)
        width=ds.gather(1,idx).clamp_min(1.)
        off=frame+.5-end.gather(1,idx)+width
        phi=(off/width).clamp(0.,1.)
        pos=(frame+.5)/end[:,-1:].clamp_min(1.)
        valid=frame<end[:,-1:];mask=valid[:,:,None]
        shape=torch.stack((phi*2.-1.,(width.log()-2.6)/.64,pos*2.-1.,torch.tanh(off/5),
              torch.tanh((width-off)/5),1/(1+off.abs()),1/(1+(width-off).abs()),idx.float()/30.),-1)
        feat=torch.cat((shape,fourier(phi*10,8),fourier(off.clamp(-20,20),8),fourier((width-off).clamp(-20,20),8)),-1)
        expanded=(z.gather(1,idx[:,:,None].expand(-1,-1,d))+self.span(feat))*mask
        cells=valid.view(batch,-1,4).any(-1)
        h=expanded.view(batch,-1,4,d).mean(2)+.3*style
        cs=rotary(h)
        for i,layer in enumerate(self.coarse):
            h=layer(h,cells,cs)
            if i==1:h14=self.bridge14(h).float()
        h=self.coarsenorm(h)
        h28=self.bridge28(h).float()
        # Explicit low-rate acoustic bottleneck and a local residual path.
        coarse=(self.lift(torch.cat((h14,h28),-1))+.4*self.residual(h))*cells[:,:,None]
        detail=F.interpolate(coarse.transpose(1,2),scale_factor=4,mode='linear',align_corners=False).transpose(1,2)
        point=(expanded+detail+.18*style)*mask
        for i,layer in enumerate(self.render):
            point=layer(point,mask)
            if i==1:
                control=self.prosody(point).float()*mask
                cues=torch.cat((control[:,:,:3].clamp(-4,4),control[:,:,3:].sigmoid()),-1)
                point=(point+.45*self.hint(cues))*mask
        prior=self.prior(point).float()*mask
        cond=self.cond(torch.cat((point,prior,cues),2).view(batch,nframes//2,-1))
        return cond,prior,control,valid,h14,h28
    def velocity(self,y,ratio,cond,valid):
        b,t,f=cond.shape
        m=valid.view(b,t,2).any(-1)
        gain,bias=self.t(fourier(ratio*1000,128)).chunk(2,-1)
        z=self.x(y.reshape(b,t,200))+cond
        cs=rotary(z)
        for i,layer in enumerate(self.steps):
            z=layer(z+cond*self.gains[i],m,cs,bias[:,None],gain[:,None])
        v=self.out(z).reshape(b,t*2,100).float()
        q=self.subframe(torch.cat((v,cond.view(b,t*2,-1)),-1))*valid[:,:,None]
        u=self.local(q.transpose(1,2)).transpose(1,2)
        return (v+self.detail(q+u).float())*valid[:,:,None]
    @torch.inference_mode()
    def sample(self,seq,ctrl,n_cn,seed=9337,steps=20,temp=.68,guidance=1.13,rate=1.):
        assert len(seq)==1
        z,clock,style=self.encode(seq,ctrl)
        d=self.durations(clock,self.classes(seq,n_cn),rate)
        n=int(d.sum());t=(n+3)//4*4
        if not 12<=n<=2800:raise ValueError('分段时长超出范围')
        cond,prior,control,valid,_,_=self.aligned(z,d,style,t)
        gen=torch.Generator(device='cpu').manual_seed(seed)
        y=torch.randn(1,t,100,generator=gen).to(seq.device)*temp*valid[:,:,None]
        pair=torch.cat((cond,torch.zeros_like(cond)))
        for i in range(steps):
            tau=torch.full((2,),i/steps,device=y.device)
            a,b=self.velocity(y.expand(2,-1,-1),tau,pair,valid.expand(2,-1)).chunk(2)
            y=y+(b+guidance*(a-b))/steps
        return ((y[:,:n]*self.std)+self.mean).clamp(-16.,5.),d[0].tolist()
