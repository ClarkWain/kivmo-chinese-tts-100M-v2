"""Disambiguate explicit subtraction and measurements before generic range expansion."""
import re
def guard_units(s,names):
    val=r'-?[0-9]+(?:\.[0-9]+)?'
    chinese='分钟|小时|秒钟|千米|公里|米|厘米|毫米|岁|天|元|度|个|人|页|摄氏度|毫升|千克|克'
    unit='(?:'+names+'|%|‰|A|'+chinese+')'
    pat=r'(?<![A-Za-z0-9.^])('+val+r')\s*('+unit+r')?\s*([-~–—至到])\s*('+val+r')\s*('+unit+r')(?![a-zA-Z0-9^])'
    def pair(m):
        a,u,sep,b,v=m.groups();u=u or ''
        pre=re.split('[,。!?;]',m.string[:m.start()])[-1].rstrip()[-20:]
        post=m.string[m.end():].lstrip()
        arithmetic=bool(re.search(r'(?:计算|算式|减法|相减|差值|求差|求|算算|算一下|减去|算出|算一算|先算|再算|[=+*/×÷])\s*$',pre)or
                        re.match(r'(?:的)?(?:等于|相减|差值|差是|差为|差有|做减法|得几|结果|是多少|[=+*/×÷])',post))
        if u and u==v and not arithmetic and len(a)+len(b)<40 and float(a)>float(b):
            arithmetic=not re.search('从|范围|区间|气温|温度|变动|降到|介于|之间|从高到低|预计',pre+post[:3])
        if 'A' in (u,v):
            if not re.search('电流|充电|安培|电源|限流|电池',pre)or v!='A' or u not in ('','A'):return m[0]
            u='安培' if u else '';v='安培'
            return a+u+('减'if sep=='-'and arithmetic else '到')+b+v
        if sep=='-' and arithmetic:
            if a.startswith('-')and not u:a='负'+a[1:]
            return a+u+'减'+b+v
        return m[0]
    return re.sub(pat,pair,s)
