"""Portable, dataset-scoped caption prompt presets. No inference dependencies."""
import json
import uuid
from pathlib import Path
from string import Formatter
from caption_pipeline import atomic_json


def validate_prompt(value):
    if not isinstance(value, dict):
        raise ValueError('提示词必须是 JSON 对象')
    result = {}
    for key in ('name', 'system', 'face', 'user'):
        text = value.get(key)
        if not isinstance(text, str) or ('\x00' in text) or len(text) > (100 if key == 'name' else 4000):
            raise ValueError('提示词字段无效或过长：' + key)
        if key != 'face' and not text.strip():
            raise ValueError('提示词字段不能为空：' + key)
        result[key] = text
    try:
        for _, field, spec, conversion in Formatter().parse(result['user']):
            if field is not None and (field != 'trigger' or spec or conversion):
                raise ValueError('单图请求仅支持 {trigger} 变量')
    except ValueError as exc:
        raise ValueError('单图请求变量无效：' + str(exc)) from exc
    if len(json.dumps(result, ensure_ascii=False)) > 9000:
        raise ValueError('提示词总长度过长（上限 9000 字符）')
    return result


PRESET_FOCUS = {
    'action': ('动作与姿态', '描述实际肢体动作、朝向、支撑点与接触对象。侧别不确定时用一只手或一条腿。'),
    'clothing': ('服装与造型', '重点写版型、结构、层次、穿着方式、可见材质和褶皱。品牌和遮住的部分留空。'),
    'object': ('物品与饰品', '描述物品的形状、材质和位置。佩戴物品时写清与身体或衣物的接触、固定方式及可见遮挡。独立物品也可描述。'),
    'wearable': ('穿戴物品特写', '聚焦佩戴物的尺寸感、佩戴部位、朝向、接触或固定点。只描述照片里可见的贴合、缝隙和遮挡。'),
    'style': ('风格与构图', '描述媒介、笔触或纹理、构图、色彩和光线。艺术家身份与生成模型未知时留空。'),
    'custom': ('通用画面', '描述可见的主体、状态、画面构图和光线。只有看清的衣物、视线或表情才填写对应字段。'),
}


def defaults(goal=None):
    if goal in PRESET_FOCUS:
        name, focus = PRESET_FOCUS[goal]
        return validate_prompt({
            'name': name,
            'system': ('只描述可见事实。' + focus +
                       ' 输出一个完整 JSON 对象，含 pose、clothing、scene、light、gaze、expression。'
                       '每项均为 {"cn":"简短中文","en":"等义简短英文"}。pose 必须描述主体状态、动作或构图。'
                       '其他字段不可见或不适用时，cn 与 en 都写空字符串。仅输出 JSON。'),
            'face': '',
            'user': '描述这张图，训练触发词 {trigger} 不写入描述。',
        })
    path = Path(__file__).resolve().parents[1] / 'configs/caption_prompts.default.json'
    return validate_prompt(json.loads(path.read_text(encoding='utf-8')))


def builtins(goal):
    automatic = defaults(goal)
    if goal is not None:
        automatic['name'] = '按工作集类型自动 · ' + (automatic['name'] if goal != 'person' else '人物')
    person = dict(defaults(), name='人物照片', id='builtin_person', builtin=True)
    return [dict(automatic, id='default', builtin=True), person] + [
        dict(defaults(key), id='builtin_' + key, builtin=True) for key in PRESET_FOCUS
    ]


def location(dataset):
    if not dataset or not Path(dataset).is_dir():
        raise ValueError('请先选择工作数据集')
    return Path(dataset) / '.project/caption_prompts.json'


def load(dataset, goal=None):
    path = location(dataset)
    doc = json.loads(path.read_text(encoding='utf-8')) if path.exists() else {'presets': [], 'selected': 'default'}
    presets = []
    builtin_presets = builtins(goal)
    seen = {preset['id'] for preset in builtin_presets}
    if not isinstance(doc, dict) or not isinstance(doc.get('presets'), list):
        raise ValueError('提示词配置格式错误')
    for item in doc['presets']:
        prompt = validate_prompt(item)
        ident = item.get('id')
        if not isinstance(ident, str) or not ident or len(ident) > 80 or ident in seen:
            raise ValueError('提示词组标识重复或无效')
        seen.add(ident)
        presets.append(dict(prompt, id=ident))
    return {'version': 1, 'selected': doc.get('selected') if doc.get('selected') in seen else 'default',
            'presets': builtin_presets + presets}


def selected(dataset, goal=None):
    doc = load(dataset, goal)
    return validate_prompt(next(p for p in doc['presets'] if p['id'] == doc['selected']))


def update(dataset, body, goal=None):
    doc = load(dataset, goal)
    builtin_ids = {p['id'] for p in doc['presets'] if p.get('builtin')}
    op = body.get('op')
    ident = body.get('id')
    if op == 'save':
        prompt = validate_prompt(body.get('prompt'))
        if ident in builtin_ids:
            raise ValueError('默认组只读，请新增副本')
        if ident and not any(p['id'] == ident for p in doc['presets']):
            raise ValueError('提示词组不存在')
        ident = ident or uuid.uuid4().hex
        doc['presets'] = [p for p in doc['presets'] if p['id'] != ident] + [dict(prompt, id=ident)]
        doc['selected'] = ident
    elif op == 'select':
        if not any(p['id'] == ident for p in doc['presets']):
            raise ValueError('提示词组不存在')
        doc['selected'] = ident
    elif op == 'delete':
        if ident in builtin_ids:
            raise ValueError('默认组不能删除')
        doc['presets'] = [p for p in doc['presets'] if p['id'] != ident]
        if doc['selected'] == ident:
            doc['selected'] = 'default'
    elif op == 'import':
        incoming = body.get('presets')
        if not isinstance(incoming, list) or not incoming or len(incoming) > 50:
            raise ValueError('导入必须包含 1~50 组提示词')
        validated = [validate_prompt(p) for p in incoming]
        for prompt in validated:
            ident = uuid.uuid4().hex
            doc['presets'].append(dict(prompt, id=ident))
        doc['selected'] = ident
    else:
        raise ValueError('未知提示词操作')
    if sum(not p.get('builtin') for p in doc['presets']) > 100:
        raise ValueError('最多保存 100 个自定义组')
    location(dataset).parent.mkdir(parents=True, exist_ok=True)
    atomic_json(location(dataset), dict(doc, presets=[p for p in doc['presets'] if not p.get('builtin')]))
    return doc
