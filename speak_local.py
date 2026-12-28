from speak_j import KivmoTTS,write_audio,STYLE,SPEED,Path,torch,RATE
from datetime import datetime
from directions import sections
from int8_weights import default_model
import argparse
torch.set_num_threads(4)
base=Path(__file__).resolve().parent
parser=argparse.ArgumentParser()
parser.add_argument('--int8',action='store_true')
weights=default_model(parser.parse_args().int8)
names=['自然','聊天','新闻','朗读','主持','儿童故事','播报','惊喜','安慰','严肃']
print(f"{weights.name} · V2 · 普通话单音色 · 本机朗读。按回车使用默认值，空文本退出。")
model=KivmoTTS(weights)
while True:
    text=input("输入文本 > ").strip()
    if not text:break
    print('10 自动语气（默认）  '+"  ".join(f"{i} {s}" for i,s in enumerate(names)))
    try:
        style=int(input("风格，默认 10 自动 > ") or 10)
        speed=int(input("0 正常   1 慢速   2 快速 > ") or 0)
        if style not in range(len(STYLE)+1) or speed not in range(len(SPEED)):raise ValueError("请使用列出的编号")
        _,units=model.units(text)
        phrases=sections(units)
        for n,(a,b) in enumerate(phrases):print(n+1,''.join(x[0]for x in units[a:b]))
        print('风格名称可用中文。按回车采用所选风格，直接输入 1.15 可整体加强语气。')
        if len(phrases)>1:print('也可逐句填写，例如 聊天,惊喜:1.15,安慰。数量须与上方句数相同。')
        spec=input('语气设置 > ').strip().replace('儿童故事','儿童')
        try:strength=float(spec or 1.);delivery=None
        except ValueError:strength=1.;delivery=spec
        y,meta=model.synth(text,'auto' if style==10 else STYLE[style],SPEED[speed],delivery=delivery,strength=strength)
        for x in meta.get('delivery',[]):
            reason='（把握低，沿用聊天）'if x['fallback']else ''
            print(names[STYLE.index(x['style'])]+reason, x['strength'], x['text'])
        dest=base/("kivmo-tts-"+datetime.now().strftime("%Y%m%d-%H%M%S-%f")+".wav")
        write_audio(dest,y)
        print(meta['spoken'], "  ",round(len(y)/RATE,2),"秒，已保存至",dest)
    except (ValueError,ArithmeticError) as exc:print(exc)
