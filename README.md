# Kivmo Chinese TTS 100M · V2

**[▶ 连续试听 10 段 · 1 分 16 秒](https://cdn.jsdelivr.net/gh/ClarkWain/kivmo-chinese-tts-100M-v2@audio/samples/all.mp3)**　·　[下载权重](https://huggingface.co/eieihihi/kivmo-chinese-tts-100M-v2/tree/main)　·　[推理代码](https://github.com/ClarkWain/kivmo-chinese-tts-100M-v2)　·　[查看 V1](https://github.com/ClarkWain/kivmo-chinese-tts-100M)

中文语音合成模型，单一普通话女声，支持 CPU 和 CUDA。输入文字即可生成 24 kHz 单声道 WAV。下载权重与依赖后可以离线运行，无需参考录音或教师模型。

V2 基于 R24S 发布。原版权重 **96.52 MB**，INT8 量化版 **49.57 MB**。名称中的 100M 表示原版权重控制在 100 MB 以内，运行内存和依赖另计。

## 试听

[▶ 姐姐和爸爸](https://cdn.jsdelivr.net/gh/ClarkWain/kivmo-chinese-tts-100M-v2@audio/samples/family.wav)　·　[▶ 透明的小青蛙](https://cdn.jsdelivr.net/gh/ClarkWain/kivmo-chinese-tts-100M-v2@audio/samples/frog.wav)　·　[▶ 旧书店里的车票](https://cdn.jsdelivr.net/gh/ClarkWain/kivmo-chinese-tts-100M-v2@audio/samples/bookshop.wav)

点击 ▶ 直接听原版或 INT8 版。两列用相同的文字、语速、风格与种子。样音均由 V2 学生模型生成，部分原版样音做过整段音量匹配。合辑按表格顺序播放原版，相邻两段间隔 0.75 秒。

| 场景 | 原版 | INT8 | 输入文字 |
| --- | --- | --- | --- |
| 日常对话 | [▶ 3.11 秒](https://cdn.jsdelivr.net/gh/ClarkWain/kivmo-chinese-tts-100M-v2@audio/samples/family.wav) | [▶ 3.13 秒](https://cdn.jsdelivr.net/gh/ClarkWain/kivmo-chinese-tts-100M-v2@audio/samples/int8/family.wav) | 姐姐，你把爸爸的老花镜收哪儿去了？ |
| 雨点落下来 | [▶ 4.81 秒](https://cdn.jsdelivr.net/gh/ClarkWain/kivmo-chinese-tts-100M-v2@audio/samples/rain.wav) | [▶ 4.83 秒](https://cdn.jsdelivr.net/gh/ClarkWain/kivmo-chinese-tts-100M-v2@audio/samples/int8/rain.wav) | 雨点从遮阳棚上一滴滴落下来，刚好落在我的鞋尖上。 |
| 惊喜发现 | [▶ 7.34 秒](https://cdn.jsdelivr.net/gh/ClarkWain/kivmo-chinese-tts-100M-v2@audio/samples/frog.wav) | [▶ 7.37 秒](https://cdn.jsdelivr.net/gh/ClarkWain/kivmo-chinese-tts-100M-v2@audio/samples/int8/frog.wav) | 哇，刚开始我还以为是水滴，凑近了才看清，叶子上趴着一只透明的小青蛙！ |
| 温柔安慰 | [▶ 6.74 秒](https://cdn.jsdelivr.net/gh/ClarkWain/kivmo-chinese-tts-100M-v2@audio/samples/comfort.wav) | [▶ 6.78 秒](https://cdn.jsdelivr.net/gh/ClarkWain/kivmo-chinese-tts-100M-v2@audio/samples/int8/comfort.wav) | 刚才还担心得睡不着，这会儿总算有消息了。好啦，咱们回家吧。 |
| 儿童故事 | [▶ 9.42 秒](https://cdn.jsdelivr.net/gh/ClarkWain/kivmo-chinese-tts-100M-v2@audio/samples/story.wav) | [▶ 9.41 秒](https://cdn.jsdelivr.net/gh/ClarkWain/kivmo-chinese-tts-100M-v2@audio/samples/int8/story.wav) | 小弟弟拍拍肚皮说，哥哥，我还能再吃半块吗？小狼笑了，把最后一块饼掰成了两半。 |
| 中英混读 | [▶ 4.66 秒](https://cdn.jsdelivr.net/gh/ClarkWain/kivmo-chinese-tts-100M-v2@audio/samples/mixed.wav) | [▶ 4.67 秒](https://cdn.jsdelivr.net/gh/ClarkWain/kivmo-chinese-tts-100M-v2@audio/samples/int8/mixed.wav) | 你先把那份PDF发给小许，WiFi密码我待会儿写给他。 |
| 天气预报 | [▶ 5.48 秒](https://cdn.jsdelivr.net/gh/ClarkWain/kivmo-chinese-tts-100M-v2@audio/samples/weather.wav) | [▶ 5.49 秒](https://cdn.jsdelivr.net/gh/ClarkWain/kivmo-chinese-tts-100M-v2@audio/samples/int8/weather.wav) | 受冷空气影响，明天清晨的最低气温将降至零下三摄氏度。 |
| 车站广播 | [▶ 4.99 秒](https://cdn.jsdelivr.net/gh/ClarkWain/kivmo-chinese-tts-100M-v2@audio/samples/train.wav) | [▶ 4.99 秒](https://cdn.jsdelivr.net/gh/ClarkWain/kivmo-chinese-tts-100M-v2@audio/samples/int8/train.wav) | 乘坐G728次列车的旅客请注意，检票口已调整至B6。 |
| 冰面 | [▶ 2.58 秒](https://cdn.jsdelivr.net/gh/ClarkWain/kivmo-chinese-tts-100M-v2@audio/samples/ice.wav) | [▶ 2.59 秒](https://cdn.jsdelivr.net/gh/ClarkWain/kivmo-chinese-tts-100M-v2@audio/samples/int8/ice.wav) | 哇，冰面竟然在嗡嗡响！ |
| 旧书店里的车票 | [▶ 20.23 秒](https://cdn.jsdelivr.net/gh/ClarkWain/kivmo-chinese-tts-100M-v2@audio/samples/bookshop.wav) | [▶ 20.31 秒](https://cdn.jsdelivr.net/gh/ClarkWain/kivmo-chinese-tts-100M-v2@audio/samples/int8/bookshop.wav) | 那家旧书店快关门的时候，我在一本地图里发现了一张车票。背面有一行小字，写着，到了海边，记得给我打个电话。我认出了那笔迹。那是二十年前，妈妈送我出门时写的。 |

[样音与原始 WAV](https://github.com/ClarkWain/kivmo-chinese-tts-100M-v2/tree/main/samples) · [逐条输入与种子](https://github.com/ClarkWain/kivmo-chinese-tts-100M-v2/blob/main/samples/inputs.json)

## 快速开始

从 [GitHub](https://github.com/ClarkWain/kivmo-chinese-tts-100M-v2) 或 [Hugging Face](https://huggingface.co/eieihihi/kivmo-chinese-tts-100M-v2) 下载 V2 的根目录 Python 文件、`requirements.txt` 和下表任一权重，放在同一目录。请使用 V2 配套代码，V1 和 V2 权重不能互换。

| 版本 | 文件 | 大小 |
| --- | --- | ---: |
| 原版 | [kivmo-tts-v2.safetensors](https://huggingface.co/eieihihi/kivmo-chinese-tts-100M-v2/resolve/main/kivmo-tts-v2.safetensors?download=true) | 96.52 MB |
| INT8 | [kivmo-tts-v2-int8.safetensors](https://huggingface.co/eieihihi/kivmo-chinese-tts-100M-v2/resolve/main/kivmo-tts-v2-int8.safetensors?download=true) | 49.57 MB |

在模型目录运行以下命令。已在 Windows、Python 3.10、PyTorch 2.5.1 环境测试。

```bash
python -m pip install -r requirements.txt
python speak_j.py "雨点从遮阳棚上一滴滴落下来，刚好落在我的鞋尖上。" --style auto --out rain.wav
```

如已下载量化版，可显式指定 `--int8`。如果目录只有 INT8 权重，程序会自动选择它。两种权重同时存在时默认加载原版。

```bash
python speak_j.py "请打开 WiFi，把 PDF 文件发给我。" --int8 --style chat --out message.wav
```

Windows 用户安装依赖后也可双击 `Speak.cmd`，或双击 `Speak-INT8.cmd` 选择量化版。输出路径已存在时请换一个文件名。可用 [SHA256SUMS](https://github.com/ClarkWain/kivmo-chinese-tts-100M-v2/blob/main/SHA256SUMS) 核对下载文件。

### 在 Python 里使用

```python
from speak_j import KivmoTTS, write_audio
from int8_weights import default_model

tts = KivmoTTS(default_model(), device="cpu")
audio, info = tts.synth("姐姐，你把爸爸的老花镜收哪儿去了？", style="auto", seed=296981)
print(info["spoken"])
write_audio("family.wav", audio)
```

### 风格和语速

- `--style auto` 由模型逐句判断语气，也是命令行默认值。Python 调用请显式传入 `style="auto"`，省略时采用 `neutral`。
- 十种指定风格包括 `neutral` 自然、`chat` 聊天、`news` 新闻、`reading` 朗读、`host` 主持、`kids` 儿童故事、`notice` 公共播报、`surprise` 惊喜、`comfort` 安慰、`serious` 严肃。
- `--speed` 可选 `normal`、`slow` 或 `fast`。`--rate` 可在 0.65–1.5 之间调节，默认 1.0。
- `--strength` 表达强度为 0–1.35。`--delivery` 可以按句指定风格和强度，项目数要与按句号、问号和感叹号切分的句数一致。
- `--seed` 默认 85153。支持 CUDA 的 PyTorch 环境可加 `--device cuda`。

```bash
python speak_j.py "我还以为你不来了。哇，花开了！" --delivery "chat,surprise:1.1" --out two-sentences.wav
```

## V2 的变化

- 学生模型用上下文判断读音，预测各字时长、停顿和韵律，经过 18 步条件流生成声谱，再由 Vocos 解码成波形。部分线性层使用低秩分解，原版权重中已包含词典、声码器和校准参数。
- 在同一句的多遍教师朗读上对齐声谱、音高和内部状态，比较不同风格、语速和长句衔接。V2 新增自动语气选择和逐句控制。
- 针对持续元音过早变弱的问题，R24S 从第一遍输出判断哪些位置适合调整谐波和力度，并对两个分支分别设定触发条件。只有触发声谱调整时才需要再次运行声码器。
- INT8 版按输出通道量化主要的 FP16 矩阵，加载时还原为浮点计算。文件更小，运行内存和合成速度因设备而异。

## 适用范围和局限

适合普通话对话、朗读、儿童故事、播报及部分中英混读。单音色，不能克隆其他声音。生僻字、数字、英文缩写和多音字仍可能读错。强烈惊喜时音高可能偏高，气声、长句停顿和情绪转折也可能与教师不同。重要内容请先核对 `info["spoken"]`，再回听成品。

原版在 48 篇新稿上与教师及研究基线做过自动对照。持续发声区域的周期和力度误差略有改善。两套识别器对原版的转写编辑率分别为 1.73% 和 0.78%。这些指标不等同于人耳错读率或音色相似度。INT8 版另做了本机合成检查，未参加这轮完整对照。自然度和音色仍待人工盲听验证。

## 来源与致谢

本项目以 Qwen3-TTS-12Hz-1.7B-CustomVoice 的 Serena 声线作为蒸馏教师。感谢 Qwen3-TTS、Vocos、pypinyin、CMUdict 和中文多音字消歧数据集 CPP。第三方声明见 [LICENSES.txt](https://github.com/ClarkWain/kivmo-chinese-tts-100M-v2/blob/main/LICENSES.txt) 和 [CPP-LICENSE.txt](https://github.com/ClarkWain/kivmo-chinese-tts-100M-v2/blob/main/CPP-LICENSE.txt)。

请在有权使用的场景中合成语音，发布时标注 AI 合成。
