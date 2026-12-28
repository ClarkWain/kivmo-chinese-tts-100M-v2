"""Find a uniquely replaced question constituent in the immediately following answer."""
import re,torch,math
import torch.nn.functional as F
ASK=re.compile('什么时候|什么时间|什么地方|什么东西|做什么|哪一天|哪一个|哪一位|哪一件|多长时间|哪天|几点|多久|哪里|哪儿|哪位|什么|多少|谁')
def locate(units):
    phrases=[];first=0;found=[]
    for i,(w,p,b) in enumerate(units):
        if b:
            phrases.append((first,i+1,b,''.join(u[0] for u in units[first:i+1])))
            first=i+1
    for (_,_,pun,q),(a,b,end,reply) in zip(phrases,phrases[1:]):
        if pun!=3 or end not in (1,2,4,7):continue
        if not re.fullmatch('[一-龥]+',q+reply) or ASK.search(reply):continue
        if re.search('为什么|怎么|难道|谁知道|谁说|谁能|谁会不|谁也|谁都|何必|是不是|什么都|什么也|什么意思|什么原因|什么样|吗$|不就',q):continue
        slots=list(ASK.finditer(q))
        if len(slots)!=1:continue
        m=slots[0];pre=q[:m.start()];post=q[m.end():]
        if pre=='是' and m[0]=='谁' and not reply.startswith('是'):pre=''
        width=len(reply)-len(pre)-len(post)
        if len(pre)+len(post)<4 or not 1<=width<=6:continue
        if not reply.startswith(pre) or not reply.endswith(post):continue
        if pre and reply.count(pre)!=1 or post and reply.count(post)!=1:continue
        start=a+len(pre)
        if reply[len(pre):len(pre)+width] in ('我不知道','不知道','没有','不是','不一定','不清楚','也许'):continue
        fragment=reply[len(pre):len(pre)+width]
        if re.search('不想|不能|不肯|不愿|不打算|没法|没有|不敢|不知道|不确定|不应该|不准备|不可以|别再|拒绝|算了|未必|没打算|不需要|不一定|并非|从未|不可能|还没|别去|不要|不再|忘了|大概|似乎|好像|不记得|不清楚|肯定不|暂时不|没人|都不|想要|希望|打算|准备|应该|愿意|可能|正在|正要|或许',fragment):continue
        if fragment in ('别','不','没','先','请','再','要','也','都','想','莫','未') or fragment.endswith(('不','没')):continue
        if fragment.startswith(('不','没','别再','请你','请他','请她','愿意','想要','要是','也不','都不','再也','无法','莫非','未必')) and len(fragment)>1:continue
        found.append((start,start+width))
    return found
def adjust_time(d,spans,coeff):
    if not spans or not coeff[2]:return d
    d=d.clone()
    for a,b in spans:
        x=d[0,a:b]
        # Distribute rounding error within the focal word, preserving every other duration.
        edge=(x.float().cumsum(0)*(1.+coeff[2])).round().long()
        x.copy_(edge.diff(prepend=edge.new_zeros(1)).clamp_min(4))
    return d
def emphasize(q,d,spans,coeff):
    if not spans or not (coeff[0] or coeff[1]):return q
    out=q.clone()
    edge=F.pad(d[0].long().cumsum(0),(1,0)).tolist()
    drift=q.new_zeros((1,1,q.size(1)))
    for a,b in spans:
        s=slice(edge[a],edge[b])
        pitch=q[0,s,0];w=q[0,s,3].sigmoid().square()
        center=(w*pitch).sum()/w.sum().clamp_min(.001)
        change=coeff[0]+coeff[1]*(pitch-center)*(12*.255/math.log(2))
        drift[0,0,s]=change.clamp(-2.,3.2)/(12*.255/math.log(2))
    out[:,:,0]+=F.avg_pool1d(drift,5,1,2)[:,0]
    return out
