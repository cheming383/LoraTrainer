"""Training intention is independent of model choice and storage."""
import copy
import caption_prompts
from project_store import PREFIXES, LABELS

PREVIEWS = {
    'person': ['{trigger}，自然光全身照，简洁背景', '{trigger}，正面脸部特写，自然表情'],
    'action': ['{trigger}，正面全身，简洁背景', '{trigger}，侧面全身，户外自然光'],
    'clothing': ['{trigger}，正面全身穿搭', '{trigger}，服装细节，自然光'],
    'object': ['人物佩戴 {trigger}，自然光', '{trigger} 特写，清楚呈现与佩戴者的接触位置'],
    'style': ['{trigger}，黄昏的山村', '{trigger}，旅行者肖像'],
    'custom': ['{trigger}，简洁背景', '{trigger}，换一个视角和构图'],
}


def prompts(group, default):
    prompt = copy.deepcopy(default)
    if group.get('prompt', '').strip():
        prompt['system'] += '\n本组补充要求：' + group['prompt'].strip()
    return caption_prompts.validate_prompt(prompt)


def describe():
    return [{'id':k,'name':LABELS[k],'prefix':v,'face_default':k=='person','sample_prompts':PREVIEWS[k]} for k,v in PREFIXES.items()]
