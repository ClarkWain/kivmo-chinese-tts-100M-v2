"""Use two additional views of the text to plan pitch on one fixed speech clock."""
import torch
from directions import cut
import pause_plan
import torch.nn.functional as F
from sequence import encode_units
from gesture_head import Gesture
def plan_views(system,units,blocks,ctrl,style,rate,balanced,art,route=None):
    net=system.net;dev=system.dev
    net.focus_words=[];net.cues=[];net.views=None
    raw,offset,count,_=encode_units(system.lex,units,system.words)
    n=len(raw)
    def span(a,b):return offset[a],offset[b-1]+count[b-1]
    def group(a,b):
        left=max(0,a-6);right=min(len(units),b+6)
        seq,off,sizes,_=encode_units(system.lex,units[left:right],system.words)
        lo,hi=span(left,right)
        if raw[lo:hi]!=seq[1:-1]:raise ValueError('分段读音与全文不一致')
        tok=torch.tensor([seq],device=dev)
        local,ratio=cut(route,units,left,right,seq)
        z,clock,tint=net.encode(tok,ctrl,local)
        cls=net.classes(tok,system.first_en)
        d=net.durations(clock,cls,rate);mark=tok[:,:,3]
        scale=torch.where(cls==1,torch.where(mark==4,1.10,torch.where(mark==5,1.22,torch.where(mark==6,1.15,1.0))),torch.where(cls>=4,art[style] if ratio is None else ratio,1.))
        run=(d.float()*scale).cumsum(1).round().long()
        width=run.diff(dim=1,prepend=run.new_zeros((1,1))).clamp_min(1)[0]
        if (a,b)in blocks:width=pause_plan.assign(system,left,right,off,sizes,width)
        return lo,hi,z,tint,width
    d=torch.zeros(n,dtype=torch.long,device=dev)
    bounds=[]
    for a,b in blocks:
        lo,hi,_,_,width=group(a,b)
        i,j=span(a,b)
        start=i-lo+1
        d[i:j]=width[start:start+j-i]
        if a==0:d[0]=width[0]
        if b<len(units) and raw[j][0]==1:d[j]=width[start+j-i]
        bounds.append((int(width[:start].sum()),i,j))
    if not bool((d[1:-1]>0).all()):raise ValueError('缺少音节时长')
    edges=F.pad(d.cumsum(0),(1,0)).tolist()
    aux=torch.zeros(edges[-1],device=dev)
    for width in (30,54):
        cursor=1
        for a,b in balanced(units,width):
            lo,hi,z,tint,times=group(a,b)
            times[1:-1]=d[lo:hi]
            times[0]+=(edges[lo]-times[0])%4
            length=(int(times.sum())+3)//4*4
            if length>4500:return [None]*len(blocks)
            q=Gesture.aligned(net,z,times[None],tint,length)[2][0,:,0]
            i,j=span(a,b)
            # Match the physical timeline, including a pause after the last retained token.
            if b<len(units) and raw[j][0]==1:j+=1
            if i!=cursor:raise ValueError('音高轨迹不连续')
            cursor=j
            start=int(times[0])+edges[i]-edges[lo];length=edges[j]-edges[i]
            aux[edges[i]:edges[j]]+=q[start:start+length]
        if cursor!=n-1:raise ValueError('音高轨迹不完整')
    return [(start,aux[edges[i]:edges[j]]*.5)for start,i,j in bounds]
def combine(track,view):
    start,alt=view
    k=slice(start,start+len(alt))
    pitch=track[0,k,0]
    if len(pitch)!=len(alt):raise ValueError('音高与时长未对齐')
    wt=track[0,k,3].sigmoid().square()
    wt=wt/wt.sum().clamp_min(.001)
    def span(x):return (wt*(x-(wt*x).sum()).square()).sum().clamp_min(.0001).sqrt()
    mix=(pitch+2*alt)/3
    adjusted=mix+(mix-(wt*mix).sum())*((span(pitch)/span(mix)).clamp(.90,1.10)-1)
    delta=(adjusted-pitch).clamp(-.65,.65)*track[0,k,3].sigmoid()
    delta=F.avg_pool1d(delta[None,None],5,1,2)[0,0]
    out=track.clone();out[0,k,0]+=delta
    return out
