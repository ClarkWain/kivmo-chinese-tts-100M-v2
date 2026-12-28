"""Small phrase-level register and pitch contour planner for kivmo-tts."""
from q_control import emphasize
from directions import frame_colors
from network import Model,torch,nn,F,fourier,rotary
class Gesture(Model):
    def __init__(self,n_units,n_words):
        super().__init__(n_units,n_words)
        self.project_register=nn.Sequential(nn.LayerNorm(384),nn.Linear(384,80),nn.SiLU())
        self.register_head=nn.Sequential(nn.Linear(240,96),nn.SiLU(),nn.Linear(96,12))
        self.drift=nn.Linear(12,2,bias=False)
        self.prosody_update=nn.Sequential(nn.Linear(16,48),nn.SiLU(),nn.Linear(48,384,bias=False))
        self.tune=nn.Linear(16,4,bias=False)
        self.flow_hint=nn.Linear(32,384,bias=False)
        for layer in (self.drift,self.prosody_update[-1],self.tune,self.flow_hint):nn.init.zeros_(layer.weight)
        self.override=None
    def encode(self,seq,ctrl,local_style=None):
        z,clock,color=super().encode(seq,ctrl,local_style)
        x=seq[:,:,0]
        valid=(x>=4)[:,:,None]
        group=(x==1).long().cumsum(1)
        # scatter_reduce equivalent with a dense mask also works efficiently for short utterances.
        pool=((group[:,None,:]==group[:,:,None])&valid.transpose(1,2)).float()
        pool=pool/pool.sum(-1,keepdim=True).clamp_min(1.)
        feat=self.project_register(z)*valid
        local=pool@feat
        all_mean=feat.sum(1,keepdim=True)/valid.sum(1,keepdim=True).clamp_min(1.)
        raw=self.register_head(torch.cat((feat,local,all_mean.expand_as(feat)),-1)).float()
        g=torch.cat((pool@raw[:,:,:4],raw[:,:,4:]),-1).clamp(-3.,3.)*valid
        if self.training:self.last_g=g
        if self.override is not None:g=self.override(g)
        # Duration depends only on the predicted plan. External silent controls are never required.
        return torch.cat((z,g),-1),clock+self.drift(g).float(),color

    def aligned(self,z,ds,style,nframes):
        g=z[:,:,384:];z=z[:,:,:384]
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
        pitch=g.gather(1,idx[:,:,None].expand(-1,-1,12))
        p0,p1,p2=pitch[:,:,4:7].unbind(2)
        u=(phi*1.5-.25).clamp(0.,1.)
        curve=p0*(1-u).square()+2*u*(1-u)*p1+p2*u.square()
        st=3*pitch[:,:,0]+curve*(4.+1.5*pitch[:,:,1]).clamp(1,9)
        hints=torch.cat((pitch,torch.stack([curve,st/5.,(p2-p0)*(phi-.5),phi-.5],-1)),-1)*mask
        expanded=expanded+self.prosody_update(hints)*mask
        cells=valid.view(batch,-1,4).any(-1)
        coarse_color,frame_color=frame_colors(style,idx,valid)
        h=expanded.view(batch,-1,4,d).mean(2)+.3*coarse_color
        cs=rotary(h)
        for i,layer in enumerate(self.coarse):
            h=layer(h,cells,cs)
            if i==1:h14=self.bridge14(h).float()
        h=self.coarsenorm(h)
        h28=self.bridge28(h).float()
        # Explicit low-rate acoustic bottleneck and a local residual path.
        coarse=(self.lift(torch.cat((h14,h28),-1))+.4*self.residual(h))*cells[:,:,None]
        detail=F.interpolate(coarse.transpose(1,2),scale_factor=4,mode='linear',align_corners=False).transpose(1,2)
        point=(expanded+detail+.18*frame_color)*mask
        for i,layer in enumerate(self.render):
            point=layer(point,mask)
            if i==1:
                control=(self.prosody(point).float()+self.tune(hints).float())*mask
                control=emphasize(control,ds,getattr(self,'focus_words',()),getattr(self,'focus_coeff',()))
                if getattr(self,'views',None) is not None:
                    from r_windows import combine
                    control=combine(control,self.views)
                if hasattr(self,'shift') and self.shift is not None:
                    control=control.clone()
                    control[0,:,0]+=self.shift
                cues=torch.cat((control[:,:,:3].clamp(-4,4),control[:,:,3:].sigmoid()),-1)
                point=(point+.45*self.hint(cues))*mask
        prior=self.prior(point).float()*mask
        cond=self.cond(torch.cat((point,prior,cues),2).view(batch,nframes//2,-1))
        cond=cond+self.flow_hint(hints.view(batch,nframes//2,-1))
        return cond,prior,control,valid,h14,h28
