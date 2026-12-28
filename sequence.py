"""Pronunciation tokens, explicit nonlexical gap tokens and punctuation."""
from lexicon import Lexicon,language_word
from domain import STYLES,SPEEDS
STYLE=list(STYLES);SPEED=list(SPEEDS)
def encode(lex,text,graphemes,normalized=False):
    return encode_units(lex,lex.parse(text,normalized),graphemes)
def encode_units(lex,u,graphemes):
    seq=[[2,0,0,0,0]];sizes=[];words=[]
    for w,pron,p in u:
        sizes.append(len(pron));words.append(w)
        for k,(phone,tone) in enumerate(pron):
            pos=1 if len(pron)==1 else 2 if k==0 else 4 if k==len(pron)-1 else 3
            seq.append([lex.vocab[phone],tone,graphemes.get(w,1),p if k==len(pron)-1 else 0,pos])
    seq.append([3,0,0,u[-1][-1],0])
    result=seq[:1];i=1;offsets=[]
    for j,n in enumerate(sizes):
        block=seq[i:i+n];i+=n;p=block[-1][3];offsets.append(len(result))
        result.extend(block)
        if p and j+1<len(words):result.append([1,0,0,p,5])
    result.append(seq[-1])
    return result,offsets,sizes,words
def factors(style,speed):return STYLE.index(style),SPEED.index(speed)
