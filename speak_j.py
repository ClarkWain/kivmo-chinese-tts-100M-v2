"""CPU or CUDA inference. No training dependencies, external dictionaries or other model files."""
from pathlib import Path
from directions import schedule,cut,sections
import pause_plan,field_apply,phrase_field
from auto_voice import Intent,automatic
from register_voice import register
import sys
from contour import Relative,propose
import json,lzma,os,argparse,wave,math
import torch,numpy as np
from safetensors import safe_open
from int8_weights import read_weights, default_model
from cadence import Cadence as Model, echo_positions
from lexicon import Lexicon,language_word
from sequence import STYLE,SPEED,encode_units,factors
from normalizer import clean
from q_control import locate,adjust_time
from vocoder import Vocoder,RATE
MAX_BYTES=100000000
def weight(x):return 1 if not language_word(x[0]) else max(1.,len(x[1])*.42)
marks=['','。','!','?',',','、',':',';','—']
def phrases(units,limit=30):
    a=0
    while a<len(units):
        total=0;cut=None
        for i in range(a,len(units)):
            item=units[i];total+=weight(item)
            if item[2] in (1,2,3) and (i+1==len(units) or total>=6):cut=i+1;break
            if item[2] and total>=9:cut=i+1
            if total>=limit:
                if cut is None or total>limit+5:cut=i+1
                break
        if i+1==len(units) and total<limit+3:cut=i+1
        if not cut:cut=i+1
        yield units[a:cut]
        a=cut
class KivmoTTS:
    def __init__(self,bundle,device='cpu'):
        if Path(bundle).stat().st_size>MAX_BYTES:raise ValueError('文件超过一亿字节')
        with safe_open(str(bundle),framework='pt',device='cpu') as f:
            if f.metadata().get('variant') != 'kivmo-chinese-tts-100M-v2':
                raise ValueError('请使用 V2 对应的模型文件。')
            self.config=json.loads(f.metadata()['config'])
            ranks=json.loads(f.metadata().get('factor_ranks','{}'))
            self.lex=Lexicon(f.get_tensor('lex').numpy().tobytes())
            if 'reader_config' in f.keys():
                from context_read import Semantic
                cfg=json.loads(lzma.decompress(f.get_tensor('reader_config').numpy().tobytes()))
                tensors=read_weights(f,'reader.')
                self.lex.semantic=Semantic(cfg,tensors,device)
            self.words=json.loads(lzma.decompress(f.get_tensor('words').numpy().tobytes()))
            self.intent_config=json.loads(f.metadata()['intent_config'])
            self.intent=Intent(self.intent_config['rank'])
            self.intent.load_state_dict(read_weights(f,'intent.'),strict=True)
            self.intent.requires_grad_(False).eval().to(device)
            self.genre_config=json.loads(f.metadata()['genre_config'])
            self.genre=Intent(self.genre_config['rank'])
            self.genre.load_state_dict(read_weights(f,'genre.'),strict=True)
            self.genre.requires_grad_(False).eval().to(device)
            self.timing_mode='learned'
            self.pause_net=pause_plan.PauseNet(f.metadata()['pause_net']=='Z')
            self.pause_net.load_state_dict(read_weights(f,'breath.'),strict=True)
            self.pause_net.requires_grad_(False).eval().to(device)
            self.field=phrase_field.PhraseField()
            self.field.load_state_dict({k[6:]:f.get_tensor(k).float() for k in f.keys() if k.startswith('field.')},strict=True)
            self.field.requires_grad_(False).eval().to(device)
            self.reading='off'
            from sparse_voice import SparseVoice as Sustain
            self.sustain=Sustain()
            self.sustain.load_state_dict({k[8:]:f.get_tensor(k).float() for k in f.keys() if k.startswith('sustain.')},strict=True)
            self.sustain.requires_grad_(False).eval().to(device)
            self.branch='joint'
            self.expression_seed=None
            model=read_weights(f,'tts.')
            voc=read_weights(f,'voc.')
            rel=read_weights(f,'rel.')
        self.relative=Relative()
        self.relative.load_state_dict(rel,strict=True)
        self.relative.eval().to(device)
        self.dev=device;self.first_en=min(i for k,i in self.lex.vocab.items() if k.startswith('e_'))
        self.net=Model(len(self.lex.vocab)+4,max(self.words.values(),default=1)+1)
        from factor_layers import configure
        configure(self.net,ranks,'tts')
        self.net.focus_coeff=self.config.get('focus',[0.,0.,0.])
        self.net.focus_words=[]
        self.net.load_state_dict(model,strict=True);self.net.eval().to(device)
        self.decoder=Vocoder()
        configure(self.decoder,ranks,'voc')
        self.decoder.load_state_dict({k:v.float() for k,v in voc.items()},strict=True)
        self.decoder.eval().to(device)
    def segment(self,text):
        s=clean(text);out=[]
        for group in phrases(self.lex.parse(s,True)):
            t=group
            out.append((t,group[-1][2]))
        return s,out
def balanced(units,width=42):
    a=0;total=len(units)
    while a<total:
        n=0;options=[];j=a
        while j<total:
            n+=weight(units[j]);p=units[j][2]
            j+=1
            if p:
                strength=6 if p in (1,2,3) else 2 if p in (6,7,8) else 0
                options.append((abs(n-.79*width)-strength,j))
            if n>=width:break
        if j==total:cut=j
        elif options:
            good=[o for o in options if o[1]>a+2]
            cut=min(good or options)[1]
        else:cut=j
        if cut<=a:raise ValueError('分句失败')
        yield (a,cut);a=cut
# Modest duration calibration determined on the training-side teacher holdback only.
ART={'kids':1.060,'reading':1.036,'comfort':1.043,'news':1.011,'host':1.014,'neutral':1.017,'chat':1.005,'serious':.989,'notice':.987,'surprise':.978}
class Passage(KivmoTTS):
    def units(self,text):
        spoken=clean(text)
        return spoken,self.lex.parse(spoken,True)
    @torch.inference_mode()
    def generate(self,seq,ctrl,style,rate,seed,opts,local=None,ratio=None,window=None):
        v=self.net;classes=v.classes(seq,self.first_en)
        z,clock,tint=v.encode(seq,ctrl,local)
        d=v.durations(clock,classes,rate)
        mark=seq[:,:,3]
        pause=classes==1;spoken=classes>=4
        # Carry fractional duration rounding across the utterance.
        factor=ART.get(style,1.) if ratio is None else ratio
        scale=torch.where(pause,torch.where(mark==4,1.10,torch.where(mark==5,1.22,torch.where(mark==6,1.15,1.0))),torch.where(spoken,factor,1.0))
        run=(d.float()*scale).cumsum(1).round().long()
        d=run.diff(dim=1,prepend=run.new_zeros((1,1))).clamp_min(1)
        d=adjust_time(d,v.focus_words,v.focus_coeff)
        original=d
        if window is not None:
            d=pause_plan.assign(self,*window,d)
            self.clock_history.append((original[0].tolist(),d[0].tolist()))
        n=int(d.sum());length=(n+3)//4*4
        if not 12<=length<=4500:raise ValueError('请按短句输入')
        if not self.multi and self.reading!='off':
            q=v.aligned(z,d,tint,length)[2]
            v.shift=field_apply.predict(self,z,seq,d,q)
        cond,_,curve,valid,_,_=v.aligned(z,d,tint,length)
        y=pause_plan.noise(original,d,seed).to(seq.device)*opts['temp']*valid[:,:,None]
        pair=torch.cat((cond,torch.zeros_like(cond)))
        steps=int(opts['steps'])
        for i in range(steps):
            tau=torch.full((2,),i/steps,device=y.device)
            a,b=v.velocity(y.expand(2,-1,-1),tau,pair,valid.expand(2,-1)).chunk(2)
            y=(y+(b+opts['guidance']*(a-b))/steps)*valid[:,:,None]
        spectrum=((y[0,:n]*v.std)+v.mean).clamp(-16.,5.)
        return torch.cat([spectrum,curve[0,:n]],1),d[0].tolist()
    @torch.inference_mode()
    def plan_voice(self,text):
        spoken,units=self.units(text)
        return register(self,automatic(self,spoken,units,sections))

    @torch.inference_mode()
    def synth(self,text,style='neutral',speed='normal',seed=85153,rate=1.,delivery=None,strength=1.,**opts):
        if not .65<=rate<=1.5:raise ValueError('rate 超出范围')
        self.field_seed=seed if self.expression_seed is None else self.expression_seed
        self.field_stats=None
        opts=self.config['inference']|opts
        auto=style=='auto' and not delivery
        if style=='auto':style='chat'
        plan=None
        spoken,units=self.units(text);segments=[];pieces=[];prior=None
        if 7<=len(units)<=12 and all(not language_word(v[0]) for v in units):
            opts['temp']*=.5
        if auto:
            if not 0.<=float(strength)<=1.35:raise ValueError('语气强度须在 0 到 1.35 之间')
            plan=register(self,automatic(self,spoken,units,sections))
            for part in plan:
                part['strength']=round(min(1.35,float(strength)*part['strength']),3)
            delivery=','.join(x['style']+':'+str(x['strength']) for x in plan)
            strength=1.
        style,route=schedule(self,units,style,factors(style,speed)[1],delivery,float(strength),ART)
        ctrl=torch.tensor([factors(style,speed)],device=self.dev)
        positions=echo_positions(units);focus=locate(units)
        blocks=list(balanced(units))
        self.clock_history=[]
        self.multi=len(blocks)>1
        pause_plan.setup(self,units,blocks,ctrl,route,rate,ART)
        views=[None]*len(blocks)
        self.net.shift=None
        updates=[None]*len(blocks)
        if len(blocks)>1:
            updates,views=propose(sys.modules[__name__],self,text,style,speed,rate,route)
        for i,(a,b) in enumerate(blocks):
            self.net.views=views[i]
            left=max(a-6,0);right=min(b+6,len(units))
            group=units[left:right]
            seq,off,sizes,words=encode_units(self.lex,group,self.words)
            tokens=torch.tensor([seq],device=self.dev)
            self.net.focus_words=[(off[x-left],off[y-1-left]+sizes[y-1-left]) for x,y in focus if left<=x and y<=right]
            self.net.cues=[]
            for j in positions:
                if left+3<=j<right:
                    ix=torch.tensor(off[j-left-3:j-left+1],device=self.dev)
                    self.net.cues.append((ix,tokens[0,ix,1],ctrl[0,0] if route is None else route[3][j],ctrl[0,1]))
            self.net.shift=updates[i]
            try:
                local,ratio=cut(route,units,left,right,seq)
                mel,d=self.generate(tokens,ctrl,style,rate,(seed+i*7919)%(2**32),opts,local,ratio,(left,right,off,sizes))
            finally:
                self.net.shift=None
            at=np.cumsum([0]+d)
            lo=off[a-left];hi=off[b-left-1]+sizes[b-left-1]
            s=0 if a==0 else int(at[lo]);e=len(mel) if b==len(units) else int(at[hi])
            if prior is not None:
                incoming=mel[int(at[lo-1]):s] if seq[lo-1][0]==1 else mel[:0]
                if len(incoming) and len(prior):
                    n=round((len(incoming)+len(prior))/2)
                    # Bridge within the nonlexical pause, never across speech onsets.
                    p=torch.nn.functional.interpolate(prior.T[None],size=n,mode='linear',align_corners=False)[0].T
                    q=torch.nn.functional.interpolate(incoming.T[None],size=n,mode='linear',align_corners=False)[0].T
                    u=torch.linspace(0,1,n,device=self.dev).reshape(-1,1)
                    pieces.append(torch.lerp(p,q,u*u*(3-2*u)))
            pieces.append(mel[s:e])
            if b<len(units):
                prior=mel[e:int(at[hi+1])] if seq[hi][0]==1 else mel[:0]
            segments.append(dict(words=words[a-left:b-left],frames=d[lo:hi],punct=units[b-1][2]))
        combined=torch.cat(pieces)
        def decode(x):
            if x.size(1)<=3600:return self.decoder(x.contiguous())
            parts=[]
            for a in range(0,x.size(1)-1,2400):
                lo=max(0,a-40);b=min(a+2400,x.size(1)-1);hi=min(x.size(1),b+41)
                wave=self.decoder(x[:,lo:hi].contiguous())
                parts.append(wave[:,(a-lo)*256:(b-lo)*256])
            return torch.cat(parts,1)
        y=self.sustain.render(decode,combined[None,:,:100],combined[None,:,100:],self.branch)[0].cpu().numpy()
        if not np.isfinite(y).all() or abs(y).max()<.003:raise ArithmeticError('输出无效')
        result=dict(spoken=spoken,segments=segments)
        if plan is not None:result['delivery']=plan
        return y*(.91/max(.08,float(abs(y).max()))),result


KivmoTTS=Passage
def write_audio(path,y):
    if Path(path).suffix.lower()!='.wav':raise ValueError('需要 WAV 输出路径')
    if Path(path).exists():raise FileExistsError(path)
    with wave.open(str(path),'wb') as f:
        f.setparams((1,2,RATE,0,'NONE','NONE'))
        f.writeframes((y.clip(-1,1)*32767).round().astype('<i2').tobytes())
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('text',nargs='?')
    group=p.add_mutually_exclusive_group()
    group.add_argument('--model',type=Path,help='Explicit FP16 or INT8 safetensors file')
    group.add_argument('--int8',action='store_true',help='Use kivmo-tts-v2-int8.safetensors')
    p.add_argument('--style',choices=['auto']+list(STYLE),default='auto');p.add_argument('--speed',choices=SPEED,default='normal')
    p.add_argument('--rate',type=float,default=1.);p.add_argument('--seed',type=int,default=85153)
    p.add_argument('--delivery',help='Sentence styles, e.g. chat,surprise:1.15,comfort')
    p.add_argument('--strength',type=float,default=1.,help='Style intensity 0 to 1.35')
    p.add_argument('--device',choices=['cuda','cpu'],default='cpu')
    p.add_argument('--out',type=Path,default=Path('kivmo-tts.wav'))
    a=p.parse_args();torch.set_num_threads(4)
    s=KivmoTTS(a.model or default_model(a.int8),a.device)
    y,info=s.synth(a.text or input('请输入文本\n'),style=a.style,speed=a.speed,rate=a.rate,seed=a.seed,delivery=a.delivery,strength=a.strength)
    for row in info.get('delivery',[]):print(row['style'],row['strength'],row['text'])
    write_audio(a.out,y);print(a.out,len(y)/RATE)
