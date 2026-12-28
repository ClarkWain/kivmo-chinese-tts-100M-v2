"""Mandarin reading + tone, English ARPAbet + stress, written form and explicit pause tags."""
import json,lzma,re,math
from normalizer import clean
LETTER=dict(zip('ABCDEFGHIJKLMNOPQRSTUVWXYZ',[
'EY1','B IY1','S IY1','D IY1','IY1','EH1 F','JH IY1','EY1 CH','AY1','JH EY1','K EY1','EH1 L','EH1 M','EH1 N','OW1','P IY1','K Y UW1','AA1 R','EH1 S','T IY1','Y UW1','V IY1','D AH1 B AH0 L Y UW0','EH1 K S','W AY1','Z IY1']))
MANUAL_EN={'wifi':'W AY1 F AY2','iphone':'AY1 F OW2 N','ipad':'AY1 P AE2 D','bluetooth':'B L UW1 T UW2 TH','android':'AE1 N D R OY2 D','chatgpt':'CH AE1 T JH IY1 P IY1 T IY1','openai':'OW1 P AH0 N EY1 AY1','python':'P AY1 TH AA0 N','github':'G IH1 T HH AH2 B','google':'G UW1 G AH0 L','tiktok':'T IH1 K T AA2 K','youtube':'Y UW1 T UW2 B','wechat':'W IY1 CH AE2 T','wechatpay':'W IY1 CH AE2 T P EY1','windows':'W IH1 N D OW0 Z','macbook':'M AE1 K B UH2 K','airpods':'EH1 R P AA2 D Z','download':'D AW1 N L OW2 D','javascript':'JH AA1 V AH0 S K R IH2 P T','chat':'CH AE1 T','online':'AA1 N L AY2 N','browser':'B R AW1 Z ER0','spotify':'S P AA1 T IH0 F AY2','whatsapp':'W AH1 T S AE2 P','emoji':'IH0 M OW1 JH IY0','linux':'L IH1 N AH0 K S','okay':'OW2 K EY1','app':'AE1 P','nasa':'N AE1 S AH0'}
LEX={
'行长':'hang2 zhang3','银行':'yin2 hang2','行业':'hang2 ye4','一行人':'yi1 xing2 ren2','不行':'bu4 xing2','我得':'wo3 dei3','你得':'ni3 dei3','他得':'ta1 dei3','她得':'ta1 dei3','还得':'hai2 dei3','得去':'dei3 qu4','得到':'de2 dao4','值得':'zhi2 de2','觉得':'jue2 de5','得知':'de2 zhi1','所得':'suo3 de2','累得':'lei4 de5','还给':'huan2 gei3','还书':'huan2 shu1','归还':'gui1 huan2','还是':'hai2 shi5','还有':'hai2 you3','还要':'hai2 yao4','还没':'hai2 mei2','还在':'hai2 zai4','没带':'mei2 dai4','没来':'mei2 lai2','没事':'mei2 shi4','了不起':'liao3 bu5 qi3','了解':'liao3 jie3','睡着':'shui4 zhao2','看着':'kan4 zhe5','跟着':'gen1 zhe5','开着':'kai1 zhe5','站着':'zhan4 zhe5','走着':'zou3 zhe5','着急':'zhao2 ji2','着火':'zhao2 huo3','着陆':'zhuo2 lu4','着手':'zhuo2 shou3','看得见':'kan4 de5 jian4','看不见':'kan4 bu5 jian4','目的地':'mu4 di4 di4','明白':'ming2 bai5','因为':'yin1 wei4','为了':'wei4 le5','为什么':'wei4 shen2 me5','只要':'zhi3 yao4','一只':'yi1 zhi1','两只':'liang3 zhi1','一曲':'yi1 qu3','一会儿':'yi1 hui4 er5','一场雨':'yi1 chang2 yu3','几乎':'ji1 hu1','会计':'kuai4 ji4','音乐':'yin1 yue4','乐器':'yue4 qi4','乐队':'yue4 dui4','长大':'zhang3 da4','长城':'chang2 cheng2','长江':'chang2 jiang1','长安':'chang2 an1','长时间':'chang2 shi2 jian1','校长':'xiao4 zhang3','班长':'ban1 zhang3','生长':'sheng1 zhang3','重新':'chong2 xin1','重复':'chong2 fu4','重庆':'chong2 qing4','重要':'zhong4 yao4','重量':'zhong4 liang4','处理':'chu3 li3','角色':'jue2 se4','什么':'shen2 me5','怎么':'zen3 me5','摄氏度':'she4 shi4 du4','概率':'gai4 lv4','频率':'pin2 lv4','利率':'li4 lv4','效率':'xiao4 lv4','率领':'shuai4 ling3','单于':'chan2 yu2','单先生':'shan4 xian1 sheng5','厦门':'xia4 men2','柏林':'bo2 lin2','朝阳区':'chao2 yang2 qu1','南京市':'nan2 jing1 shi4','南京市长江大桥':'nan2 jing1 shi4 chang2 jiang1 da4 qiao2','一模一样':'yi1 mu2 yi1 yang4','模型':'mo2 xing2','似的':'shi4 de5','鱼饵':'yu2 er3','一旦':'yi1 dan4','音乐会':'yin1 yue4 hui4','校对':'jiao4 dui4','检查':'jian3 cha2','便宜':'pian2 yi5','给予':'ji3 yu3','血压':'xue4 ya1','咳嗽':'ke2 sou5','薄雾':'bo2 wu4','扁舟':'pian1 zhou1','闹钟':'nao4 zhong1','红绿灯':'hong2 lv4 deng1'}
LEX.update({'拧开':'ning3 kai1','拧紧':'ning3 jin3','拧干':'ning2 gan1','还回去':'huan2 hui2 qu4','还回来':'huan2 hui2 lai2','还钱':'huan2 qian2','行李':'xing2 li5','看不清':'kan4 bu5 qing1','走得':'zou3 de5','还车':'huan2 che1'})
SPECIAL={'了':'le5','的':'de5','着':'zhe5','得':'de5','过':'guo4','地':'di4','吗':'ma5','呢':'ne5','啊':'a5','吧':'ba5','呀':'ya5','么':'me5','哦':'o2','嗯':'en4','还':'hai2','没':'mei2','和':'he2','为':'wei4','一':'yi1','不':'bu4','都':'dou1','长':'chang2','谁':'shei2','给':'gei3','这':'zhe4','哪':'na3','龘':'da2','挪':'nuo2','饵':'er3'}
PUN={'，':4,'！':2,'？':3,'：':6,'；':7,'。':1,'.':1,'!':2,'?':3,',':4,'、':5,':':6,';':7,'—':8}
PAT=re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?|[\u3400-\u9fff\U00020000-\U000323af]+|[，。！？：；.!?,、:;—]")
def language_word(w):return w[:1].isascii() and w[0].isalpha()
def arpa(p):
    stress=int(p[-1])+6 if p[-1].isdigit() else 9
    return 'e_'+p.rstrip('012'),stress
class Lexicon:
    def __init__(self,raw):
        v=json.loads(lzma.decompress(raw))
        if isinstance(v['cn'],list):
            for k in ('cn','phrases'):v[k]=dict(zip(*v[k]))
            phones,words,prons=v['en']
            v['en']={w:' '.join(phones[ord(c)-48] for c in p) for w,p in zip(words,prons)}
        self.single=v['cn'];self.single.update(SPECIAL)
        self.words=v['phrases'];self.en=v['en'];self.en.update(MANUAL_EN)
        self.words.update({w:x.split() for w,x in LEX.items()})
        self.lens={}
        for w in self.words:self.lens.setdefault(w[0],set()).add(len(w))
        self.lens={k:sorted(vals,reverse=True) for k,vals in self.lens.items()}
        assert all(len(k)==len(v) for k,v in self.words.items())
        phones={'e_'+t.rstrip('012') for s in self.en.values() for t in s.split()}
        stems={'c_'+p[:-1] for p in self.single.values()}|{'c_'+p[:-1] for s in self.words.values() for p in s}
        self.vocab={s:i+4 for i,s in enumerate(sorted(phones|stems))}
        self.words.update({'天哪':['tian1','na5'],'概率为':['gai4','lv4','wei2'],'称为':['cheng1','wei2'],'成为':['cheng2','wei2'],
            '为期':['wei2','qi1'],'以为':['yi3','wei2'],'作为':['zuo4','wei2'],'总计为':['zong3','ji4','wei2'],'设为':['she4','wei2'],
            '命名为':['ming4','ming2','wei2'],'共有':['gong4','you3'],'温度为':['wen1','du4','wei2'],'气温为':['qi4','wen1','wei2']})
        self.family={c+c:[p,p[:-1]+'5'] for c,p in {'姐': 'jie3', '爸': 'ba4', '妈': 'ma1', '哥': 'ge1', '弟': 'di4', '妹': 'mei4', '爷': 'ye2', '奶': 'nai3', '叔': 'shu1', '伯': 'bo2', '姑': 'gu1', '婶': 'shen3', '舅': 'jiu4', '嫂': 'sao3', '姥': 'lao3', '婆': 'po2', '公': 'gong1', '爹': 'die1'}.items()}
        for w in self.words:self.lens.setdefault(w[0],[]).append(len(w)) if len(w) not in self.lens.get(w[0],[]) else None
        for k in self.lens:self.lens[k].sort(reverse=True)
    def chinese(self,s,offset=0,decisions=None,raw=False):
        # Reserve complete kinship terms before longest-match lookup. Do not split a longer
        # repeated run, punctuation, or a boundary between two unrelated words.
        reserved={}
        for i in range(len(s)-1):
            key=s[i:i+2]
            if key not in self.family:continue
            if (key=='婆婆' and s.startswith('婆婆妈妈',i)) or (key=='妈妈' and s[:i].endswith('婆婆')):continue
            if key=='妈妈' and s.startswith('妈妈咪',i):continue
            if (i and s[i-1]==key[0]) or (i+2<len(s) and s[i+2]==key[0]):
                if i and s[i-1]==key[0]:continue
                if s.startswith(key*2,i) and (i+4==len(s) or s[i+4]!=key[0]):
                    reserved[i]=self.family[key]*2
                    continue
                if not s.startswith(('姐姐姐夫','妹妹妹夫','奶奶奶茶','奶奶奶粉'),i):continue
            if key=='奶奶' and s[:i].endswith(('牛','酸','羊','鲜','纯牛','椰','豆')) and s[i+2:].startswith(('茶','昔','粉','酪','油','糖','盖')):continue
            if key=='公公' and s[:i].endswith(('外','老','办','职','相')) and s[i+2:].startswith(('司','园','共','路','里','交','平','寓','布','务','文','告','开','益')):continue
            reserved[i]=self.family[key]
        seq=[];pos=0
        while pos<len(s):
            g=reserved.get(pos)
            if not g:
                for n in self.lens.get(s[pos],[]):
                    if pos+n<=len(s) and not any(j in reserved for j in range(pos+1,pos+n)):
                        g=self.words.get(s[pos:pos+n])
                        if g:break
            if not g:
                if s[pos] not in self.single:raise ValueError('字典未收录 '+s[pos])
                g=[self.single[s[pos]]]
            seq.extend(g);pos+=len(g)
        for i,v in enumerate(seq):
            if not v[-1].isdigit():raise ValueError('无声调 '+s[i])
            if not i or i==len(s)-1:continue
            if s[i]=='一' and s[i-1]==s[i+1]:seq[i]='yi5'
        # Resolve syntactic context before tone sandhi. Keep phone inventory fixed.
        for i,c in enumerate(s):
            if c not in '得地长了':continue
            left=s[:i];right=s[i+1:]
            if c=='得':
                modal=left.endswith(('我','你','他','她','还','我们','你们','他们','她们','都','就','可'))
                if right.startswith('到') and not right.startswith(('到处','到底','到时')) and not left.endswith(('免','懒','显','记','懂','觉')):
                    if modal and re.match(r'到(?:公司|单位|家里|学校|现场|医院|机场|车站|北京|上海|那儿|这里|那里|哪里|哪儿|店里|办公室|楼下|门口|外面)',right):
                        seq[i]='dei3'
                    elif not left.endswith(('看','听','找','闻','买','拿','做','吃','摸','够','用','猜','想','见','办','抓','来','料','感受','想象')):
                        seq[i]='de2'
                elif right.startswith('了') and not right.startswith(('了解','了结','了断')):
                    if modal or not left or re.match(r'了(?:感冒|病|冠|奖|分|第一|第二|第三|满分|一场)',right):
                        seq[i]='de2'
                elif modal and right.startswith(('去','赶','再','走','看','想','先','快','马上','早点','了解','认真','注意','准备','回去','离开','完成','承认','小心')):
                    seq[i]='dei3'
                elif right.startswith(('分类','分开','分清','分辨','分头','分批','分工')) and not left.endswith(('懂','觉','显','记','忙','免','看')):
                    seq[i]='dei3'
                elif right.startswith(('知','奖','分','益','救','胜','手','意','票','出结论')) and not left.endswith(('觉','记','懂','免','看','显','说','分','忙','累','玩','急','懒','跑','笑','舍')):
                    seq[i]='de2'
            elif c=='了' and (left=='不得' or left.endswith(('得不得','可不得','真不得','太不得','那还不得','是不得'))) and not right.startswith(('解','结')):
                seq[i]='liao3'
            elif c=='地' and left and right:
                noun=right.startswith(('址','图','点','区','方','面','理','震','铁','板','球','势','带','段','形','盘','标','位')) or left.endswith(('核心','中心','内心')) or left.endswith('心') and right.startswith(('是','善','纯','不坏','很善'))
                if noun:seq[i]='di4'
                elif left.endswith(('兴奋','有效','高兴','激动','开心','温柔','轻声','小声','大声','小心','飞快','缓慢','悄悄','慢慢','静静','轻轻','急忙','着急','认真','仔细','用力','悄声','使劲','好好','满怀期待','安静','平静','紧张','坚定','幸福','突然','不断','热情','耐心','焦急','急切','深深','微笑着','不由自主','情不自禁','迫不及待')) or left[-1] in '慢快轻静悄声劲急柔细心兴好真':
                    seq[i]='de5'
            elif c=='长' and not left.endswith(('延','拉','很','更','多','特','加','太','最','漫','路','擅','见')):
                if right.startswith(('高了','高啦','高一点','高一些','个子','出','胖','肉','牙','个儿','身体')) or right=='高' or re.match(r'得(?:很|真|可|太|更|挺|特别|非常|这么|那么|有点|有些|越来越|不)?(?:高|快|慢|大|胖|瘦|好|像|帅|漂亮|美|可爱|壮|结实|茂盛|真快|不错|多快|怎么样|如何)',right):
                    seq[i]='zhang3'
                elif right.startswith('着') and not left.endswith(('班','校','队','局','市','省','厂','社','院','会','园','家','站','部')):
                    seq[i]='zhang3'
        from v_read import refine
        refine(s,seq)
        from ak_read import revise
        revise(s,seq)
        if decisions is not None:
            self.semantic.apply(s,seq,offset,decisions)
        if raw:return seq
        # Contextual tones share the same syllable across characters.
        def tone(k):return int(seq[k][-1])
        out=[]
        for i,(c,v) in enumerate(zip(s,seq)):
            t=tone(i)
            if i+1<len(s):
                nt=tone(i+1)
                if c=='不' and t==4 and nt==4:t=2
                if c=='一' and t==1 and (not i or s[i-1] not in '第零一二三四五六七八九十百千万亿点幺') and s[i+1] not in '年号零一二三四五六七八九十百千万亿点幺':
                    t=2 if nt==4 else 4 if nt in (1,2,3) else 1
                if t==3 and nt==3:t=2
            out.append(('c_'+v[:-1],t))
        return out
    def english(self,w):
        low=w.lower()
        spelling=w.isupper() and w not in ('NASA','WIFI') or len(w)==1 or low not in self.en
        if spelling:
            p=' '.join(LETTER[c] for c in w.upper() if c.isalpha())
        else:p=self.en[low]
        return [arpa(x) for x in p.split()]
    def parse(self,text,normalized=False):
        s=text if normalized else clean(text)
        units=[]
        decisions=self.semantic.analyze(s) if getattr(self,'semantic',None) is not None else None
        for match in PAT.finditer(s):
            k=match.group(0)
            if k in PUN:
                if units:units[-1][2]=PUN[k]
            elif language_word(k):
                if 2<=len(k)<=4 and k.isalpha() and k.isupper() and k not in ('NASA','WIFI'):
                    units.extend([c,self.english(c),0] for c in k)
                else:units.append([k,self.english(k),0])
            else:
                for char,syll in zip(k,self.chinese(k,match.start(),decisions)):units.append([char,[syll],0])
        if not units:raise ValueError('没有有效读音')
        if not units[-1][2]:units[-1][2]=1
        for i,(word,phones,punc) in enumerate(units):
            if word=='a' and i+1<len(units) and language_word(units[i+1][0]) and not punc:
                units[i][1]=[('e_AH',6)]
        return units
    def encode(self,text,graphemes,normalized=False):
        u=self.parse(text,normalized)
        # token, tone/stress, learned written symbol, following punctuation, word position
        seq=[[2,0,0,0,0]];sizes=[]
        for w,pron,p in u:
            sizes.append(len(pron))
            for k,(phone,tone) in enumerate(pron):
                pos=1 if len(pron)==1 else 2 if k==0 else 4 if k==len(pron)-1 else 3
                seq.append([self.vocab[phone],tone,graphemes.get(w,1),p if k==len(pron)-1 else 0,pos])
        seq.append([3,0,0,u[-1][-1],0])
        return seq,sizes,[x[0] for x in u]
