"""Word reading decisions use characters on both sides, before the acoustic chunks are made."""
from reader import Reader,tokens,decision,torch
class Semantic:
    def __init__(self,cfg,state,device):
        self.device=device;self.cfg=cfg;self.labels=cfg['phones'];self.table=cfg['candidates']
        self.model=Reader(len(cfg['chars']),len(self.labels))
        self.model.load_state_dict(state,strict=True)
        self.model.eval().requires_grad_(False).to(device)
    @torch.inference_mode()
    def analyze(self,s):
        result={};ids=[i for i,c in enumerate(s)if c in self.table]
        for j in range(0,len(ids),96):
            ix=ids[j:j+96]
            xs,positions=zip(*(tokens(self.cfg['chars'],s,i)for i in ix))
            n=max(map(len,xs));choices=[self.table[s[i]]for i in ix]
            inputs=[ [*x,*([0]*(n-len(x)))] for x in xs]
            targets=[v+[0]*(self.cfg['maxk']-len(v))for v in choices]
            tensor=lambda x:torch.as_tensor(x,device=self.device,dtype=torch.long)
            y=self.model(tensor(inputs),tensor(positions),tensor(targets))
            a,b=decision(y)
            for i,opts,index,diff in zip(ix,choices,a.tolist(),b.tolist()):
                result[i]=(self.labels[opts[index]],diff)
        return result
    def apply(self,segment,seq,at,decisions):
        for i,c in enumerate(segment):
            if at+i not in decisions:continue
            pred,gap=decisions[at+i]
            if gap<self.cfg['margin']or seq[i]==pred:continue
            if any(seq[i]==self.labels[t]for t in self.table[c]):seq[i]=pred
