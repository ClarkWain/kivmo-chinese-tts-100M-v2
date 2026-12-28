"""Additional textual forms. No inference-time examples or outside vocabulary."""
import datetime,re
SUPER='⁰¹²³⁴⁵⁶⁷⁸⁹'
DIGMAP=str.maketrans(SUPER+'⁻⁺','0123456789-+')
EXTRA={'kWh':'千瓦时','kW·h':'千瓦时','Wh':'瓦时','mAh':'毫安时','mA':'毫安',
       'kPa':'千帕','MPa':'兆帕','Pa':'帕','μm':'微米','μg':'微克','nm':'纳米',
       'L/s':'升每秒','mL/s':'毫升每秒','m^3/s':'立方米每秒','mg/L':'毫克每升',
       'g/L':'克每升','μg/m^3':'微克每立方米','kg/m^3':'千克每立方米',
       'km/s':'千米每秒','cm/s':'厘米每秒','dB':'分贝',
       'Mbps':'兆比特每秒','Gbps':'吉比特每秒','kbps':'千比特每秒','Kbps':'千比特每秒',
       'MB/s':'兆字节每秒','GB/s':'吉字节每秒','KB/s':'千字节每秒','kB/s':'千字节每秒',
       'Mb/s':'兆比特每秒','Gb/s':'吉比特每秒','kb/s':'千比特每秒'}
def supers(s):
    def power(m):
        exp=m[1].translate(DIGMAP)
        return '^'+exp
    s=re.sub(r'(?<=[A-Za-z0-9π)])ⁿ','的 n 次方',s)
    return re.sub(r'(?<=[a-zA-Z0-9π)])([⁻⁺]?['+SUPER+r']+)',power,s)
def expand(s,number,units):
    def calendar(m):
        try:datetime.date(int(m[1] or '2000'),int(m[2]),int(m[3]))
        except ValueError:return m[0]
        return (m[1]+'年'if m[1]else '')+str(int(m[2]))+'月'+str(int(m[3]))+m[4]
    s=re.sub(r'(?<!\d)(?:(\d{4})年)?(\d{1,2})月(\d{1,2})([日号])',calendar,s)
    s=re.sub(r'(?i)(?<![A-Za-z])USB[-‐‑](A|B|C)(?![A-Za-z])',lambda m:' USB '+m[1].upper()+' ',s)
    val=r'\d+(?:\.\d+)?'
    names='|'.join(map(re.escape,sorted(units,key=len,reverse=True)))
    tail=r'(?=\s*(?:(?:'+names+r')(?![a-zA-Z])|[^a-zA-Z0-9\s]|$))'
    # Signed E notation only. IDs with an alphanumeric prefix remain untouched.
    s=re.sub(r'(?<![A-Za-z0-9.])('+val+r')[eE]([+-]\d{1,3})(?!\.\d)'+tail,
        lambda m:m[1]+'×10^'+str(int(m[2])),s)
    s=re.sub(r'\^\s*(?:\{\s*([+-]?\d+)\s*\}|\(\s*([+-]?\d+)\s*\))',lambda m:'^'+(m[1]or m[2]),s)
    s=re.sub(r'(?<=[A-Za-z0-9π)])\^\s*([+-])\s*(\d+)',lambda m:'的'+('负'if m[1]=='-'else '')+number(str(int(m[2])))+'次方',s)
    s=re.sub(r'(?<=[0-9A-Za-zπ)])\^\s*\{?(-?)n\}?(?![a-zA-Z])',lambda m:'的'+('负'if m[1]else '')+' n 次方',s)
    s=re.sub(r'(?<![A-Za-z0-9])10\^(\d+)\s*('+names+r')(?![a-zA-Z])',lambda m:'十的'+number(str(int(m[1])))+'次方'+units[m[2]],s)
    s=re.sub(r'(?<=次方)\s*('+names+r')(?![a-zA-Z])',lambda m:units[m[1]],s)
    from bb2_guard import guard_units
    s=guard_units(s,names)
    # Keep algebraic "2A" as multiplication unless there is a current/electrical cue.
    def current(m):
        ctx=m.string[max(m.start()-18,0):m.start()]
        if not re.search('电流|充电|安培|电源|限流|电池|输出电|额定电|输入电',ctx) and not re.match('充电器|电源|电流|适配器',m.string[m.end():]):return m[0]
        return m[1]+'安培'
    s=re.sub(r'(?<![A-Za-z\d.])('+val+r')\s*A(?![A-Za-z0-9=+\-*/^])',current,s)
    # Qualifying both endpoints with the identical unit makes the interval explicit.
    bounds=r'(?<![A-Za-z0-9.^*/=×÷+\-])'
    end=r'(?![A-Za-z0-9^=+*/×÷])'
    sep=r'\s*(?:~|～|至|到|—|–|-)\s*'
    def two(m):
        a,u,b=m[1],m[2],m[3]
        return a+u+'到'+b+u
    s=re.sub(bounds+'(-?'+val+r')\s*('+names+r'|%|‰)'+sep+'(-?'+val+r')\s*\2'+end,two,s)
    def one(m):
        a,b,u=m[1],m[2],m[3]
        if u in ('%','‰'):return a+u+'到'+b+u
        if a.startswith('-'):
            a=('零下'if u=='°C'else '负')+a[1:]
        return a+'到'+b+u
    # Protect full arithmetic expressions. Match a range only when a unit follows the right endpoint.
    def tagged(m):
        if re.search(r'(?:计算|算式|减法|相减|差值|减去)\s*$',m.string[max(0,m.start()-6):m.start()]):return m[0]
        return one(m)
    s=re.sub(bounds+'(-?'+val+')'+sep+'(-?'+val+r')\s*('+names+r'|%|‰)'+end,tagged,s)
    return s

# Unit ratios from unambiguous SI length/volume and time suffixes.
for _sym,_unit in [('mm','毫米'),('cm','厘米'),('m','米'),('km','千米'),('μm','微米'),('mL','毫升'),('L','升'),('m^3','立方米')]:
    for _den,_span in [('s','秒'),('min','分钟'),('h','小时')]:
        EXTRA[_sym+'/'+_den]=_unit+'每'+_span
    if _sym in ('mm','cm','m'):EXTRA[_sym+'/s^2']=_unit+'每平方秒'
for _sym,_unit in [('μg','微克'),('mg','毫克'),('g','克'),('kg','千克')]:
    for _den,_span in [('L','升'),('m^3','立方米'),('cm^3','立方厘米')]:
        EXTRA[_sym+'/'+_den]=_unit+'每'+_span
