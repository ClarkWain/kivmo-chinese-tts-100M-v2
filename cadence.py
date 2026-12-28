"""Phrase-final pitch. Applies only to questions without a lexical question cue."""
from harmonics import Harmonic,torch,F
import re,math
K=12*.255/math.log(2)
WH=re.compile(r'谁|怎|为何|为什么|哪|多少|何时|几|什么|是不是|能不能|会不会|有没有|要不要|可不可以|行不行|好不好|还不|是否|有无|能否|难道|岂|凭啥|啥|咋|何处|何必|莫非|请问|[吗呢嘛吧呀啊哇啦么呗哟耶哦哎哈]$|(.)[不没]\1')
def echo_positions(u):
    start=0;result=[]
    for i,(w,phones,p) in enumerate(u):
        if p==3:
            txt=''.join(k[0] for k in u[start:i+1])
            if len(txt)>=5 and not WH.search(txt) and re.fullmatch('[一-龥]+',txt):
                result.append(i)
        if p in (1,2,3):start=i+1
    return result
def descriptors(tones,style,speed,base):
    # base is a [4,5] array in semitones. Use only pre-existing student predictions.
    levels=base.mean(1)
    oh=lambda v,k:F.one_hot(v.long(),k).float()
    return torch.cat([base.new_ones(1),oh(style,10),oh(speed,3),oh(tones[-1],10),oh(tones[-2],10),
        (levels-levels.mean())/4.,(base[:,-1]-base[:,0])/5.,base.mean().reshape(1)/5.])
class Cadence(Harmonic):
    def __init__(self,*a):
        super().__init__(*a)
        self.register_buffer('coef',torch.zeros(43,20))
        self.cues=[]
        self.reverse=False
    def aligned(self,z,d,tint,nframes):
        if not self.cues:return super().aligned(z,d,tint,nframes)
        from gesture_head import Gesture
        cond,prior,curves,valid,a,b=Gesture.aligned(self,z,d,tint,nframes)
        assert len(z)==1
        end=d[0].cumsum(0)
        raw=curves[0,:,0]*K;move=torch.zeros_like(raw)
        for indices,tones,style,speed in self.cues:
            start=end[indices]-d[0,indices];n=d[0,indices]
            loc=(start[:,None]+n[:,None]*(torch.arange(5,device=d.device)+.5)/5.-.5).clamp(0,nframes-1)
            profile=torch.lerp(raw[loc.long()],raw[loc.ceil().long()],loc-loc.floor())
            x=descriptors(tones,style,speed,profile)
            residual=(x@self.coef).view(4,5).clamp(-1.5,3.5)
            if self.reverse:residual=residual.flip([0,1])
            for offset,width,r in zip(start.tolist(),n.tolist(),residual):
                move[offset:offset+width]=F.interpolate(r[None,None],size=width,mode='linear',align_corners=False).flatten()
        change=F.avg_pool1d(move[None,None],5,1,2).flatten()
        plan=curves.clone()
        plan[0,:,0]+=change/K
        return self.condition(cond,plan,valid),prior,plan,valid,a,b
