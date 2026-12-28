# Style and speaking rate are separate, selectable text-side conditions.
STYLES={
'neutral':'',
'chat':'像和熟悉的朋友聊天一样，口语自然，语气亲切放松，语速适中。',
'news':'请用专业新闻播音员的声音播报，清晰、沉稳、客观，注意语句的重音和停连。',
'reading':'请用温暖细腻的声音朗读散文，节奏舒缓，随句意自然停顿，不要夸张。',
'host':'像充满活力的节目主持人，热情明快，带着笑意，适当强调关键信息。',
'kids':'像在给小朋友讲睡前故事，声音轻柔亲切，语气生动，有自然的抑扬顿挫。',
'notice':'请用清晰平稳的公共语音播报口吻，准确读出每个数字和词语，节奏均匀。',
'surprise':'像配音演员听到意外的好消息，惊喜又兴奋，情绪真挚自然。',
'comfort':'像在安慰有点难过的朋友，声音轻柔，充满关心和耐心。',
'serious':'像在严肃的剧情里说话，语气坚定克制，重点突出，咬字清楚。'
}
SPEEDS={'normal':'','slow':'放慢语速，吐字从容。','fast':'语速稍快，保持清楚连贯。'}
def prompt(style,speed='normal'):return STYLES[style]+SPEEDS[speed]
