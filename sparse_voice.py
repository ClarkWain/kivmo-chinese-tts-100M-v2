from sustain import Sustain,smooth,torch,nn,F
class SparseVoice(Sustain):
    def __init__(self):
        super().__init__()
        self.register_buffer('coef',torch.zeros(13))
        self.register_buffer('cut',torch.zeros(2))
    def design(self,f):
        sh,g,prob=super().corrections(f)
        p=prob[:,:,:1];w=prob[:,:,1:2];v=f[:,:,1:2];q=f[:,:,19:20];db=f[:,:,20:21].clamp(-3,1)
        h=torch.cat([torch.ones_like(p),p,w,v,q,db,smooth(p,9),smooth(v,9),smooth(q,9),smooth(db,9),p*db,p*q,g[:,:,None]/5.],2)
        return h,sh,g,prob
    def scores(self,h,beta):
        p=(h@beta).sigmoid()
        sustained=(h[:,:,7]>.73)&(h[:,:,3]>.75)&(h[:,:,5]>-1.68)
        safe=(p>=.55)&sustained
        loss=((.92-h[:,:,4])/.17).clamp(0,1)
        quiet=((-h[:,:,5]*12-2.)/4.).clamp(0,1)
        need=((h[:,:,12]*5.-.55)/1.6).clamp(0,1)
        return torch.stack([loss,quiet*need],2)*p[:,:,None]*safe[:,:,None]
    def corrections(self,f):
        h,sh,g,prob=self.design(f)
        s=self.scores(h,self.coef)
        # Fade into sustained regions and keep zero support outside confident windows.
        mask=(s>self.cut).float()
        taper=smooth(mask,7)*mask
        return sh*taper[:,:,0],g.clamp(0,4.5)*taper[:,:,1],prob
