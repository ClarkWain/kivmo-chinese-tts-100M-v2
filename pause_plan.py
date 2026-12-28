"""Document-level boundary scores, one signed four-frame update shared by all views."""
from sequence import encode_units,STYLE
from directions import cut
import math
import torch
from torch import nn
from torch.nn import functional as F
HOP=256/24000
def sites(u):
    # k denotes the last spoken unit before punctuation. Exclude terminal padding.
    return [k for k in range(len(u)-1)if u[k][2]]
def interjection(u,k):
    return int(u[k][0] in '呀啊哇哎咦哦嗯唉嘿哈' and u[k][2]==4 and (k==0 or u[k-1][2] in (1,2,3)))
def positions(u,l,r,off,sizes):
    return [(k,off[k-l]+sizes[k-l])for k in range(l,r-1)if u[k][2]]
def features(system,u,blocks,ctrl,route,rate,art):
    slots=sites(u)
    if not slots:return [],[],None
    v=system.net;dev=system.dev;part={k:[] for k in slots};enc={}
    for a,b in blocks:
        l=max(a-6,0);r=min(len(u),b+6)
        seq,off,sizes,words=encode_units(system.lex,u[l:r],system.words)
        t=torch.tensor([seq],device=dev)
        local,ratio=cut(route,u,l,r,seq)
        z,clock,tint=v.encode(t,ctrl,local)
        typ=v.classes(t,system.first_en);cond=v.durations(clock,typ,rate);marks=t[:,:,3]
        s=art[STYLE[int(ctrl[0,0])]]if ratio is None else ratio
        scale=torch.where(typ==1,torch.where(marks==4,1.10,torch.where(marks==5,1.22,torch.where(marks==6,1.15,1.))),torch.where(typ>=4,s,1.))
        edge=(cond.float()*scale).cumsum(1).round().long()
        width=edge.diff(dim=1,prepend=edge.new_zeros((1,1))).clamp_min(1)[0].tolist()
        for k,j in positions(u,l,r,off,sizes):
            if seq[j][0]!=1:raise ValueError('标点位置与停顿令牌不一致')
            part[k].append((width[j],a,b))
            if a<=k<b:
                enc[k]=(torch.cat([z[0,j-1],z[0,j],z[0,j+1]]),width[j-1],width[j+1])
    shape=[];hidden=[];meta=[]
    allcuts=[-1]+slots+[len(u)-1]
    for idx,k in enumerate(slots):
        before=k-allcuts[idx];after=allcuts[idx+2]-k
        p=u[k][2];state,td,nd=enc[k];hidden.append(state)
        vals=[w for w,a,b in part[k]if a<=k<b or a==k+1]
        if len(vals)not in(1,2):raise RuntimeError('主窗口停顿位置异常')
        n=round(sum(vals)/len(vals));floor=min(q[0]for q in part[k])
        si=int(ctrl[0,0]if route is None else route[3][k])
        speed=int(ctrl[0,1]);hint=interjection(u,k)
        span_left=k-max([-1]+[j for j in slots[:idx]if u[j][2]in (1,2,3)])
        span_right=min([len(u)-1]+[j for j in slots[idx+1:]if u[j][2]in (1,2,3)])-k
        shape.append([n/45.,math.log(max(n,1))/4.,td/28.,nd/28.,float(hint),len(vals)-1,
            min(before,25)/15,min(after,25)/15,min(span_left,50)/30,min(span_right,50)/30,
            min(len(u),120)/100.,k/max(1,len(u)-1),int(idx==0),int(idx+1==len(slots)),
            int(u[k][0]in '吗吧啊呀了呢啦哦哎嘛么呗嗯哇哟'),int(u[k+1][0]in '哎哦咦哈唉啊呀嘿嗯哇'),
            *[int(p==j)for j in range(1,9)],*[int(si==j)for j in range(10)],*[int(speed==j)for j in range(3)]])
        meta.append((n,floor,p,hint,len(vals)==2))
    return slots,meta,torch.cat([torch.as_tensor(shape,device=dev,dtype=torch.float32),torch.stack(hidden)],1)
class PauseNet(nn.Module):
    def __init__(self,context):
        super().__init__();self.context=context
        if context:self.hidden=nn.Sequential(nn.LayerNorm(1188),nn.Dropout(.25),nn.Linear(1188,32),nn.Tanh())
        self.blend=nn.Sequential(nn.Linear(37+32*int(context),64),nn.SiLU(),nn.Dropout(.12),nn.Linear(64,32),nn.SiLU(),nn.Linear(32,4))
    def forward(self,x):
        h=x[:,:37]
        if self.context:h=torch.cat((h,self.hidden(x[:,37:])),1)
        a=self.blend(h)
        return torch.cat([torch.tanh(a[:,:1])*.32,a[:,1:]],1)
def quantize(pred,n,floor):
    steps=round(float(pred)/HOP/4)
    # Negative adjustments leave at least one frame in every overlapping copy.
    return 4*max(-min((floor-1)//4,5,n//8),min(steps,7))
def setup(system,u,blocks,ctrl,route,rate,art):
    system.pause_delta={};system.boundary_trace=[];system.pause_units=u
    if system.timing_mode=='off':return
    if not sites(u):return
    slots,meta,x=features(system,u,blocks,ctrl,route,rate,art)
    pred=system.pause_net(x)
    prob=pred[:,1:].sigmoid().tolist()
    for i,(k,(n,minimum,mark,short,seam),delta)in enumerate(zip(slots,meta,pred[:,0].tolist())):
        extra=40 if system.timing_mode=='fixed'else quantize(delta,n,minimum)
        if extra:system.pause_delta[k]=extra
        system.boundary_trace.append(dict(index=k,base=n,mark=mark,short=short,seam=seam,delta=extra,pred=delta,prob=prob[i]))
def assign(system,l,r,off,sizes,d):
    if not system.pause_delta:return d
    out=d.clone();flat=out.view(-1)
    for k,j in positions(system.pause_units,l,r,off,sizes):
        if k in system.pause_delta:flat[j]+=system.pause_delta[k]
    if int(flat.min())<1:raise ValueError('停顿过短')
    return out
def noise(original,updated,seed):
    # All original spoken frames retain their own random vectors, even after a long pause.
    old=original[0].tolist();new=updated[0].tolist()
    n=sum(old);length=(n+3)//4*4
    raw=torch.randn(1,length,100,generator=torch.Generator().manual_seed(seed))
    if old==new:return raw
    out=[];start=0
    for j,(a,b)in enumerate(zip(old,new)):
        if (b-a)%4:raise ValueError('相位偏移')
        if a==b:out.append(raw[:,start:start+a])
        else:
            k=min(a,b)//2
            out.append(raw[:,start:start+k])
            if b>a:
                extra=torch.Generator().manual_seed((seed+29159413+179*j)%2**32)
                out.append(torch.randn(1,b-a,100,generator=extra))
            out.append(raw[:,start+a-(min(a,b)-k):start+a])
        start+=a
    out.append(raw[:,n:]);y=torch.cat(out,1)
    assert y.shape[1]==(sum(new)+3)//4*4
    return y
