"""Document style expert. Use a 92-character window around the spoken sentence."""
import torch
from auto_voice import inputs
GENRES=('local','news','host','reading','notice')
def halves(text):
    assert 0<len(text)<=92
    n=(len(text)+1)//2
    return text[:n],text[n:]
def excerpts(lines):
    text=''.join(lines)
    cursor=0;chunks=[]
    for line in lines:
        left=max(0,min(len(text)-92,cursor+len(line)//2-46))
        chunks.append(text[left:left+92]);cursor+=len(line)
    return chunks
@torch.inference_mode()
def register(system,old):
    text=excerpts([x['text']for x in old]);docs=list(dict.fromkeys(text))
    sem=system.lex.semantic;cfg=system.genre_config;records={}
    for a in range(0,len(docs),32):
        items=docs[a:a+32]
        x=inputs(sem.cfg['chars'],list(map(halves,items)),system.dev)
        logits=system.genre(sem.model,*x).float()
        if not torch.isfinite(logits).all():raise ArithmeticError('语域分数无效')
        for t,p in zip(items,(logits/cfg['temperature']).softmax(-1).tolist()):
            idx=max(range(len(p)),key=p.__getitem__)
            records[t]=(GENRES[idx],p[idx])
    out=[]
    for row,t in zip(old,text):
        label,confidence=records[t]
        replace=label!='local' and confidence>=cfg['threshold']
        v=dict(row,genre=label,genre_score=round(confidence,4),override=replace)
        if replace:v.update(style=label,strength=1.,score=round(confidence,4),fallback=False)
        out.append(v)
    return out
