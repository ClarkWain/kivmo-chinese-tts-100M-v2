"""Optional sentence-level direction. No sound concatenation or waveform effects."""
from sequence import STYLE
from torch.nn import functional as F
import torch
import numpy as np
NAMES=['自然','聊天','新闻','朗读','主持','儿童','播报','惊喜','安慰','严肃']
def sections(units):
    start=0;parts=[]
    for j,(_,_,p)in enumerate(units):
        if p in (1,2,3) or j+1==len(units):
            parts.append((start,j+1));start=j+1
    return parts
def parse(item):
    key,_,amount=item.strip().replace('：',':').partition(':')
    key=key.strip().lower()
    if key in NAMES:key=STYLE[NAMES.index(key)]
    if key not in STYLE:raise ValueError('不支持的朗读风格 '+key)
    x=float(amount)if amount.strip()else 1.
    if not 0.<=x<=1.35:raise ValueError('每句的语气强度须在 0 到 1.35 之间')
    if not x or key=='neutral':return 'neutral',1.
    return key,x
def schedule(system,units,style,speed,setting,amount,art):
    if not 0.<=amount<=1.35:raise ValueError('语气强度须在 0 到 1.35 之间')
    if not setting and amount==1.:return style,None
    pieces=sections(units)
    if setting:
        spec=[parse(x)for x in setting.replace('，',',').split(',')]
        if len(spec)!=len(pieces):raise ValueError(f'检测到 {len(pieces)} 句，已填写 {len(spec)} 项，请按句号、问号、叹号逐句指定语气。')
        if amount!=1.:raise ValueError('逐句控制时请给每句单独指定强度')
    else:spec=[parse(style+':'+str(amount))]*len(pieces)
    if len(set(spec))==1 and spec[0][1]==1.:return spec[0][0],None
    net=system.net
    eye=np.eye(len(STYLE));row=np.empty((len(units),len(STYLE)),'f')
    for (a,b),(tag,s)in zip(pieces,spec):row[a:b]=eye[0]+s*(eye[STYLE.index(tag)]-eye[0])
    rates=torch.as_tensor(row@np.array([art[k]for k in STYLE]),device=system.dev,dtype=torch.float32)
    choices=torch.as_tensor(row,device=system.dev)
    speed_vector=net.speed(torch.tensor([speed],device=system.dev))
    colors=net.color(net.style.weight+.65*speed_vector)
    return style,(choices@colors,rates,row,torch.tensor([STYLE.index(k)for (a,b),(k,x)in zip(pieces,spec)for _ in range(a,b)],device=system.dev))
def cut(plan,units,l,r,seq):
    if plan is None:return None,None
    colors,rates=plan[:2]
    ids=[l];gaps=[]
    for j in range(l,r):
        ids.extend([j]*len(units[j][1]))
        if units[j][2] and j+1<r:
            gaps.append(len(ids));ids.append(j)
    ids.append(r-1)
    if len(ids)!=len(seq):raise ValueError('风格与发音长度不同')
    ix=torch.tensor(ids,device=colors.device)
    tint=colors[ix]
    if gaps:
        g=torch.tensor(gaps,device=colors.device)
        tint[g]=.5*(tint[g-1]+tint[g+1])
    return tint[None],rates[ix][None]
def frame_colors(style,idx,valid):
    if style.shape[1]==1:return style,style
    batch,n=idx.shape;d=style.size(-1)
    track=style.gather(1,idx.unsqueeze(2).expand(-1,-1,d))
    # Smooth over about 50 ms either side of the transitions. Leave padded positions out of the means.
    track=F.avg_pool1d(F.pad(track.transpose(1,2),(5,5),mode="replicate"),11,stride=1).transpose(1,2)
    v=valid.view(batch,n//4,4,1)
    small=(track.view(batch,n//4,4,d)*v).sum(2)/v.sum(2).clamp_min(1)
    return small,track
