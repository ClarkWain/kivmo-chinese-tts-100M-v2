"""A standalone text-side relative-register module. No reference waveforms, examples or teacher masks enter forward()."""
import torch
from directions import cut
from torch import nn
import torch.nn.functional as F

def reduction(x,m):
    return (x*m).sum(1,keepdim=True)/m.sum(1,keepdim=True).clamp_min(1)
class Relative(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('mu',torch.zeros(836))
        self.register_buffer('scale',torch.ones(836))
        self.project=nn.Sequential(nn.Dropout(.18),nn.Linear(780,32),nn.LayerNorm(32),nn.SiLU())
        self.local=nn.Sequential(nn.Linear(32+56,40),nn.SiLU(),nn.Dropout(.12))
        self.change=nn.Sequential(nn.Linear(40*4,48),nn.SiLU(),nn.Dropout(.15),nn.Linear(48,1))
        nn.init.zeros_(self.change[-1].weight)
        nn.init.zeros_(self.change[-1].bias)

    def forward(self,x,good,tone,mark):
        z=((x-self.mu)/self.scale).clamp(-5,5)
        h=self.local(torch.cat([self.project(z[:,:,:780]),z[:,:,780:]],-1))
        n=x.shape[1];pos=torch.arange(n,device=x.device);dist=pos[None]-pos[:,None]
        clause=F.pad((mark[:,:-1]>0).long().cumsum(1),(1,0))
        offset=clause[:,None,:]-clause[:,:,None]
        usable=good[:,None,:]
        def pool(mask,channels):
            w=(usable&mask).float()
            return (w@channels)/w.sum(2,keepdim=True).clamp_min(1)
        def extended(which,m):
            local=pool((offset==0)&m,h)
            adj=(offset==which)&usable
            distant=pool(adj,h[:,:,20:])
            return torch.cat((local[:,:,:20],torch.where(adj.any(2,keepdim=True),distant,local[:,:,20:])),2)
        left=extended(-1,(dist<0)&(dist>=-4))
        right=extended(1,(dist>0)&(dist<=4))
        peer=pool((offset==0)&(tone[:,None,:]==tone[:,:,None])&(dist.abs()<=12),h)
        a=self.change(torch.cat([h,h-left,h-right,h-peer],-1)).squeeze(2)
        p=x[:,:,780:785].mean(2)
        p=(p-reduction(p,good))*good
        delta=(a-reduction(a,good))*good
        tilt=(delta*p).sum(1,keepdim=True)/(p.square().sum(1,keepdim=True)+1.5)
        d=1.2*torch.tanh((delta-p*tilt)/1.2)
        d=(d-reduction(d,good))*good
        return d/(d.abs().amax(1,keepdim=True)/1.2).clamp_min(1)

import numpy as np,math
K=12*.255/math.log(2)
PHASE=np.array([.1,.3,.5,.7,.9])
def local_map(d,loc,sizes,k):
    x,y=loc[k],loc[k]+sizes[k]
    return slice(d[x],d[y])
def voice_points(y):
    w=(1/(1+np.exp(-y[:,3].clip(-18,18))))**2
    c=(np.cumsum(w)-.5*w)/max(w.sum(),.00001)
    return w,c
def plan(core,v,row):
    u=v.units(row.get('raw',row['spoken']))[1];bounds=list(core.balanced(u));n=len(u)
    seq,off,sizes,words=core.encode_units(v.lex,u,v.words)
    ctrl=torch.tensor([core.factors(row['style'],row['speed'])],device=v.dev)
    route=row.get('route')
    positions=core.echo_positions(u);focus=core.locate(u)
    net=v.net;net.views=None;net.shift=None
    views=[None]*len(bounds)
    if len(bounds)>1 and not focus:
        from r_windows import plan_views
        views=plan_views(v,u,bounds,ctrl,row['style'],row['rate'],core.balanced,core.ART,route)
    latents=[]
    phase=np.zeros((n,5),'f');surface=np.zeros((n,24),'f');deep=np.zeros((n,780),'f')
    keep=np.zeros(n,bool);parts=[]
    for i,(a,b) in enumerate(bounds):
        l=max(0,a-6);r=min(n,b+6)
        net.views=views[i]
        sq,loc,sz,ws=core.encode_units(v.lex,u[l:r],v.words)
        tok=torch.tensor([sq],device=v.dev)
        net.focus_words=[(loc[x-l],loc[y-1-l]+sz[y-1-l])for x,y in focus if l<=x and y<=r];net.cues=[]
        for j in positions:
            if l+3<=j<r:
                ix=torch.tensor(loc[j-l-3:j-l+1],device=v.dev);net.cues.append((ix,tok[0,ix,1],ctrl[0,0] if route is None else route[3][j],ctrl[0,1]))
        local,ratio=cut(route,u,l,r,sq)
        z,clock,tint=net.encode(tok,ctrl,local)
        latents.append(z)
        cls=net.classes(tok,v.first_en)
        d=net.durations(clock,cls,row['rate'])
        mark=tok[:,:,3]
        scale=torch.where(cls==1,torch.where(mark==4,1.1,torch.where(mark==5,1.22,torch.where(mark==6,1.15,1.))),torch.where(cls>=4,core.ART[row['style']] if ratio is None else ratio,1.))
        run=(d.float()*scale).cumsum(1).round().long()
        d=run.diff(dim=1,prepend=run.new_zeros((1,1))).clamp_min(1)
        d=core.adjust_time(d,net.focus_words,net.focus_coeff)
        d=core.pause_plan.assign(v,l,r,loc,sz,d)
        width=math.ceil(int(d.sum())/4)*4
        _,_,q,_,h14,h28=net.aligned(z,d,tint,width)
        assert width<=4500
        h=torch.cat([h14,h28],2)[0].cpu().numpy();y=q[0].cpu().numpy();emb=z[0].cpu().numpy()
        edges=np.cumsum([0]+d[0].tolist());parts.append((a,b,l,r,edges,loc,sz,y))
        aux=views[i]
        for j in range(a,b):
            k=j-l;sl=local_map(edges,loc,sz,k)
            f=y[sl];w,pos=voice_points(f)
            phase[j]=np.interp(PHASE,pos,f[:,0]*K)
            keep[j]=bool(w.sum()>1.5 and sz[k]==1 and 1<=sq[loc[k]][1]<=5 and not any(x<=j<end for x,end in focus))
            m=loc[k]
            cell=slice(sl.start//4,(sl.stop+3)//4)
            deep[j]=np.r_[emb[m],h[cell].mean(0)]
            alt_delta=0.
            if aux is not None:
                begin=sl.start-aux[0];end=sl.stop-aux[0]
                alternate=aux[1][begin:end].mean().item()
                alt_delta=float((alternate-f[:,0].mean())*K)
            surface[j]=np.r_[phase[j],f[:,1].mean(),f[:,2].mean(),w.mean(),math.log(len(w)),alt_delta,
                              emb[m,384:],j/max(n-1,1),j-a]
    return dict(latents=latents,views=views,units=u,bounds=bounds,phase=phase,surface=surface,hidden=deep,good=keep,parts=parts,
           tone=np.array([p[0][1]for _,p,_ in u]),marks=np.array([p for _,_,p in u]),words=words)
def features(tr,c):
    n=len(tr['tone'])
    return np.column_stack((tr['hidden'],tr['surface'],np.eye(10)[tr['tone'].clip(0,9)],
          np.eye(9)[np.minimum(tr['marks'],8)],np.broadcast_to(np.r_[np.eye(10)[c[0]],np.eye(3)[c[1]]],(n,13)))).astype('f')
def shifts(trace,changes,device):
    out=[]
    for a,b,l,r,edges,loc,sz,y in trace['parts']:
        shift=np.zeros(len(y),'f')
        for i in range(l,r):
            sl=local_map(edges,loc,sz,i-l)
            mass,pos=voice_points(y[sl])
            curve=changes[i]
            raw=np.interp(pos,PHASE,curve)
            raw+=curve.mean()-float(np.average(raw,weights=mass+1.e-8))
            shift[sl]=raw.clip(-3.,3.)/K
        out.append(torch.tensor(shift,device=device))
    return out

def propose(core,v,text,style,speed,rate,route=None):
    r={'raw':text,'spoken':text,'style':style,'speed':speed,'rate':rate,'route':route}
    tr=plan(core,v,r)
    def tensor(x):return torch.as_tensor(x,device=v.dev)[None]
    raw=features(tr,core.factors(style,speed))
    if route is not None:raw[:,-13:-3]=route[2]
    h=v.relative(tensor(raw).half().float(),tensor(tr['good']),tensor(tr['tone']),tensor(tr['marks']))
    changes=np.repeat(h[0].cpu().numpy()[:,None],5,1)
    planned=shifts(tr,changes,v.dev)
    if v.reading!='off':
        from field_apply import joined
        planned=joined(v,tr,planned)
    return planned,tr['views']
