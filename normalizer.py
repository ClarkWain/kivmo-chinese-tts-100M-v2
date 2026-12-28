"""Offline text-to-spoken form. Expand supported numeric, unit and formula conventions before tokenization."""
import unicodedata,re,datetime
DIG='零一二三四五六七八九'
def digits(s):return ''.join(DIG[int(c)] for c in s)
def cardinal(s):
    s=str(s)
    if len(s)>12 or (s.startswith('0') and len(s)>1):return digits(s)
    n=int(s)
    if not n:return '零'
    out='';gap=False
    for g in (2,1,0):
        v=(n//10000**g)%10000
        if not v:
            if out:gap=True
            continue
        if out and (v<1000 or gap):out+='零'
        gap=False
        for i in (3,2,1,0):
            q=(v//(10**i))%10
            if q:
                if gap:out+='零'
                if not (not out and q==1 and i==1):out+=DIG[q]
                out+=('','十','百','千')[i];gap=False
            elif v>=10**i:gap=True
        out+=('','万','亿')[g];gap=False
    return out
def number(s):
    if s[0] in '+-':return ('负' if s[0]=='-' else '正')+number(s[1:])
    a,_,b=s.partition('.')
    return cardinal(a)+('点'+digits(b) if b else '')
def date(m):
    a,b,c=m[1],m[3],m[4]
    datetime.date(int(a),int(b),int(c))
    return digits(a)+'年'+cardinal(int(b))+'月'+cardinal(int(c))+'日'
def clock(m):
    a,b,c=m[1],m[2],m[3]
    if int(a)>23 or int(b)>59 or (c and int(c)>59):raise ValueError('时间超出范围')
    def unit(s):return '零' if s=='00' else cardinal(s)
    return cardinal(int(a))+'点'+(unit(b)+'分'+unit(c)+'秒' if c else '整' if b=='00' else unit(b)+'分')
def fraction(a,b):
    if not int(b):raise ValueError('分母不能为零')
    return cardinal(b)+'分之'+cardinal(a)
UNITS={'km/h':'千米每小时','m/s^2':'米每平方秒','m/s':'米每秒','km^2':'平方千米','cm^2':'平方厘米','m^2':'平方米','m^3':'立方米','cm^3':'立方厘米','mm':'毫米','km':'公里','cm':'厘米','mg':'毫克','kg':'千克','mL':'毫升','ml':'毫升','kHz':'千赫兹','MHz':'兆赫兹','GHz':'吉赫兹','Hz':'赫兹','kW':'千瓦','ms':'毫秒','°C':'摄氏度','°F':'华氏度','°':'度','W':'瓦','V':'伏','m':'米','g':'克','L':'升','s':'秒'}
OPER={'≥':'大于等于','≤':'小于等于','≠':'不等于','≈':'约等于','>':'大于','<':'小于','=':'等于','+':'加','-':'减','×':'乘以','*':'乘以','÷':'除以','/':'除以','±':'正负','π':'派','∞':'无穷大','α':'阿尔法','β':'贝塔','γ':'伽马','θ':'西塔','Δ':'德尔塔','∑':'求和'}
NUM=r'[0-9]+(?:\.[0-9]+)?'
ITEM=r'(?:[A-Za-z]|[0-9]+(?:\.[0-9]+)?)'
from bb_forms import supers,expand,EXTRA
UNITS.update(EXTRA)
def clean(s):
    if not isinstance(s,str) or not s.strip():raise ValueError('请输入文本')
    s=supers(s)
    s=s.replace('²','^2').replace('³','^3').replace('…','—')
    s=unicodedata.normalize('NFKC',s).replace('〇','零').replace('−','-').replace('⋅','×').replace('∗','*')
    s=re.sub(r'\\(?:times|cdot)\b','×',s);s=re.sub(r'\\div\b','÷',s)
    s=re.sub(r'\\pi\b','π',s);s=re.sub(r'\\(?:le|leq)\b','≤',s);s=re.sub(r'\\(?:ge|geq)\b','≥',s)
    s=re.sub(r'\\sqrt\{([^{}]+)\}',r'根号 \1 ',s)
    s=re.sub(r'\\frac\{([^{}]+)\}\{([^{}]+)\}',lambda m:' '+m[2]+' 分之 '+m[1]+' ',s)
    s=re.sub(r'\^\{(\d+)\}',r'^\1',s)
    s=re.sub(r'\$([^$\n]+)\$',r'\1',s) if s.strip().startswith('$') and s.strip().endswith('$') else s
    from bs_context import disambiguate,calendar_ranges
    s=disambiguate(s,cardinal,digits,number)
    s=expand(s,number,UNITS)
    s=re.sub(r'(?<!\d)(\d{4})([/-])(\d{1,2})\2(\d{1,2})(?!\d)',date,s)
    s=re.sub(r'(?<!\d)(\d{4})(?=年)',lambda m:digits(m[1]),s)
    s=calendar_ranges(s)
    stamp=r'\d{1,2}:[0-5]\d(?::[0-5]\d)?'
    s=re.sub(r'(?<![\d:])('+stamp+r')\s*[-~—–]\s*(?='+stamp+r'(?![\d:]))',r'\1到',s)
    s=re.sub(r'(?<![A-Za-z0-9.])([456])G(?![A-Za-z0-9=+\-*/^])',lambda m:digits(m[1])+' G',s)
    s=re.sub(r'(?<![A-Za-z0-9.])([23])D(?![A-Za-z0-9=+\-*/^])',lambda m:digits(m[1])+' D',s)
    s=re.sub(r'(?<![A-Za-z0-9])H2O(2?)(?![A-Za-z0-9])',lambda m:'H 二 O'+(' 二' if m[1] else ''),s)
    s=re.sub(r'(?<!\d)(\d{1,2}):([0-5]\d)(?::([0-5]\d))?(?!\d)',clock,s)
    s=re.sub(r'([0-9]+):([0-9]+)',r'\1比\2',s)
    s=re.sub(r'(?<=\d),(?=\d{3}(?:\D|$))','',s)
    s=re.sub(r'(?i)\bwi[\- ]?fi\b',' WiFi ',s,flags=0)
    s=re.sub(r'(?i)wi-fi',' WiFi ',s)
    s=re.sub(r'(?i)(?<![A-Za-z])e-mail(?![A-Za-z])',' email ',s)
    s=re.sub(r'(?<![A-Za-z])C\+\+(?![a-zA-Z])',' C plus plus ',s)
    s=re.sub(r'(?<![A-Za-z])C#(?![a-zA-Z])',' C sharp ',s)
    s=re.sub(r'(?:人民币)?[￥¥]\s*('+NUM+')',lambda m:number(m[1])+'元',s)
    s=re.sub(r'\$\s*('+NUM+')',lambda m:number(m[1])+'美元',s)
    s=re.sub(r'(?:百分之|千分之)('+NUM+r')(?=[%‰])',r'\1',s)
    s=re.sub(r'(?<!\d)(1[3-9]\d[- ]?\d{4}[- ]?\d{4})(?!\d)',lambda m:digits(re.sub('[^0-9]','',m[1])).replace('一','幺'),s)
    s=re.sub(r'(验证码|尾号|编号|密码|房间号|学号|工号|订单号|邮编|邮政编码|航班号|车牌号)([为是: ]*)(\d{2,})',lambda m:m[1]+m[2]+digits(m[3]),s)
    s=re.sub(r'(?<!\d)(\d{1,3}(?:\.\d{1,3}){2,3})(?!\d)',lambda m:'点'.join(digits(g) for g in m[1].split('.')),s)
    s=re.sub(r'(?<=\d)[~—–至](?=-?\d)','到',s)
    s=re.sub(r'(?<=\d)\s*-\s*(?=\d+(?:\.\d+)?\s*(?:岁|人|天|分钟|小时|元|度|°|个|公里|年|页|号|米|月|点))','到',s)
    s=re.sub(r'(?<![0-9./])(\d+)\s*/\s*(\d+)(?![0-9./])',lambda m:fraction(m[1],m[2]),s)
    s=re.sub(r'(?<![0-9A-Za-z])(-?)('+NUM+r')\s*([%‰])',lambda m:('负' if m[1] else '')+('百分之' if m[3]=='%' else '千分之')+number(m[2]),s)
    units='|'.join(map(re.escape,sorted(UNITS,key=len,reverse=True)))
    s=re.sub(r'(?<![0-9A-Za-z])(-?)('+NUM+r')\s*('+units+r')(?![a-zA-Z])',lambda m:('零下' if m[1] and m[3]=='°C' else '负' if m[1] else '')+number(m[2])+UNITS[m[3]],s)
    s=re.sub(r'([a-zA-Z0-9π)])\s*\^\s*(\d+)',lambda m:m[1]+('的平方' if m[2]=='2' else '的立方' if m[2]=='3' else '的'+cardinal(m[2])+'次方'),s)
    s=re.sub(r'√\s*('+ITEM+')',r'根号 \1 ',s)
    s=re.sub(r'(?<![a-zA-Z])([Ee])\s*=\s*mc的平方',r'\1 等于 m 乘以 c 的平方',s)
    s=re.sub(r'(?<![A-Za-z])([A-Z])(?=[A-Z]{1,6}(?![A-Za-z]))',r'\1',s)
    s=re.sub(r'(?<![a-zA-Z])([A-Za-z]{1,3})(\d+)(?![a-zA-Z])',lambda m:m[1]+' '+digits(m[2]),s)
    s=s.replace('>=','≥').replace('<=','≤').replace('!=','≠')
    s=re.sub(r'(^|[=>(<,。:!?为是到约 ])- *(?=[0-9a-zA-Z])',r'\1负',s.replace(' - ','-'))
    s=re.sub(r'(?<=\d)(?=[A-Za-z](?![A-Za-z]))','乘以 ',s)
    s=re.sub(NUM,lambda m:number(m[0]),s)
    s=re.sub(r'\(([^()]*[+\-*/=×÷][^()]*)\)',r'左括号 \1 右括号',s)
    s=''.join((' '+OPER[c]+' ') if c in OPER else c for c in s)
    s=s.replace('℃','摄氏度').replace('°C','摄氏度').replace('°F','华氏度')
    s=s.replace('’',"'").replace('‘',"'")
    s=re.sub(r'[“”「」『』《》〈〉()【】"\[\]]','',s)
    s=re.sub(r"(?<![A-Za-z])'|'(?![A-Za-z])",'',s)
    s=re.sub(r'\.{2,}','—',s)
    s=re.sub(r'(?<=[A-Za-z])\.(?=[A-Za-z])',' 点 ',s)
    s=s.replace('\r','').replace('\n','。').replace('&','和').replace('@','艾特')
    s=re.sub(r'([。!?,;:])。+',r'\1',s)
    s=re.sub(r'\s+',' ',s).strip()
    s=re.sub(r'(?<=[\u3400-\u9fff]) +(?=[\u3400-\u9fff])','',s)
    s=re.sub(r' +(?=[,.:;?!。—、])','',s)
    extra=''.join(dict.fromkeys(x for x in s if not ('\u3400'<=x<='\u9fff' or '\U00020000'<=x<='\U000323af' or x in "。,!?.:;—、 '" or x.isascii() and x.isalpha())))
    if extra:raise ValueError('未识别的符号，请明确读法 '+extra)
    if not re.search(r"[\u3400-\u9fffA-Za-z\U00020000-\U000323af]",s):raise ValueError('没有可读内容')
    return s
