"""Context-sensitive reading of ordinary numerical announcements. Input is NFKC-normalized."""
import re
def disambiguate(s,cardinal,digits,number):
    # Evaluate explicit discourse cues only. A colon in a time-of-day stays a clock.
    if ':' in s:
        tail=r'\s*(?:已经|最终|目前|现在|暂时|一度|再次|刚刚|将|需要|请|约|仅|大约)?(?:为|是|按|达|等于|约为|控制在|保持在|设为|调成|调整为|定格在|变成|变为|来到|扩大到|缩小到|改写为|锁定在|打成|以|约|达到|写作|采用|设置成|设成|改为|改成|调为|调至|调到|改到|改至|换成|换为|调整到|调整成|设定为|设定成|设置为|调整至|更改为|切换为|切换到|保持|固定为|暂定为|选为|选用|写成|显示为|显示|扩大为|追成|追至|扳成|扳为|打到|为止|到了|有|共计|合计)?(?:了)?\s*[:为是]?\s*$'
        ratio=r'(?:比例|配比|比值|比率|之比|宽高比|纵横比|长宽比|屏幕比|画幅比|画面比例|宽屏|画幅|宽高|长宽|缩放比|比例尺|赔率|比分|分数比|得分比|赛果|大比分|局分|纵横比例|对比度|配料比|打成|战成|追至|扳成|扳到|追成|打出了|打出|分差|缩尺|水粉比)'
        duration=r'(?:总时长|时长|全长|耗时|用时|计时器显示|计时显示|持续了|历时|跑了|费时|倒计时|累计时间|阅读耗时|播放时长|播放了|已播放|播放进度|剩余时间|录制时间累计)'
        def colon(m):
            pre=m.string[max(0,m.start()-26):m.start()]
            post=m.string[m.end():m.end()+18].lstrip()
            fields=re.split(r'\s*:\s*',m[0])
            if len(fields)==3 and all(re.fullmatch('[0-5][0-9]',v) for v in fields[1:]) and re.search(duration+tail,pre):
                h,b,c=map(int,fields)
                return (cardinal(h)+'小时' if h else '')+(cardinal(b)+('分' if c else '分钟') if b else '')+(cardinal(c)+'秒' if c or not(h or b) else '')
            if re.search(r'(?:早上|上午|下午|傍晚|晚上|凌晨|中午|北京时间|今晚|今晚的|今日|在|开赛时间|开始时间|开赛|时间为)\s*$',pre) and not re.search(ratio+tail,pre):return m[0]
            mixing=pre.rstrip().endswith(('按','按着','按照','以')) and post.startswith(('混合','调配','配制','搭配','稀释','调制','配成','放大','缩小','调和','配料'))
            if mixing or re.search(ratio+tail,pre)or re.match(r'(?:的)?(?:比例|配比|比值|画幅|宽高比|纵横比|比分|战胜|击败|击退|拿下|获胜|领先|落后|险胜|惜败|取胜|扳平|战平|胜出|完胜|逆转|告负|胜于|淘汰对手|不敌|败给|负于|打平)',post):
                return '比'.join(cardinal(int(x))for x in fields)
            return m[0]
        s=re.sub(r'(?<![A-Za-z0-9.])(?<![0-9]:)\d{1,10}(?:[ \t]*:[ \t]*\d{1,10}){1,2}(?![\d:]|\.\d)',colon,s)
    # Keep one currency unit if a symbol and its written unit are both supplied.
    if '¥' in s or '$' in s:
        def price(m):
            unit='美元' if m[1]=='$' else '元'
            amount=m[2].replace(',','')
            return number(re.sub(r'\.0{1,2}$','',amount))+unit

        for symbol,end in [(r'(?:人民币\s*)?(¥)','元'),(r'(\$)','美元')]:
            s=re.sub(symbol+r'\s*((?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)\s*'+end,price,s)
    if '室' in s or '房' in s:
        s=re.sub(r'(?<![第0-9a-zA-Z.])(\d{3,5})\s*(?=室(?!内温度|内面积)|号房(?:间)?(?!价|产))',lambda m:digits(m[1]),s)
    # Suffix letters only where transport or seating is explicit. Leave electrical measurements and algebra alone.
    if re.search(r'\d\s*[A-Z]',s):
        def seat(m):
            pre=m.string[max(0,m.start()-13):m.start()]
            post=m.string[m.end():].lstrip()
            kind=re.search(r'(?:检票口|登机口|站台|月台|座位(?:号)?|座号|车厢|车票上写着|座席号)(?:编号)?(?:在|是|为|改为|变为|调整到|换到|改到|换成|号)?[ :]*$',pre)
            if kind or re.match(r'(?:号)?(?:检票口|登机口|站台|月台|座位|座席|号座)',post):
                return cardinal(m[1])+' '+m[2]+' '
            return m[0]
        s=re.sub(r'(?<![0-9a-zA-Z.])(\d{1,3})[ \t]*([A-Z])(?![a-zA-Z0-9+*/^=])',seat,s)
    return s
def calendar_ranges(s):
    # Process after ISO dates have been recognised. Chinese date forms are still numeric here.
    s=re.sub(r'(?<=[日号])[ \t]*[-~—–][ \t]*(?=(?:[零一二三四五六七八九0-9]{4}年|次年|翌年)?(?:[零一二三四五六七八九十0-9]{1,3}月)?[零一二三四五六七八九十0-9]{1,3}[日号])','到',s)
    s=re.sub(r'(?<=月)(\d{1,2})[ \t]*[-~—–][ \t]*(?=\d{1,2}[日号])',r'\1到',s)
    return s
