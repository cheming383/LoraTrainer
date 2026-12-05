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


def defaults():
    path = Path(__file__).resolve().parents[1] / 'configs/caption_prompts.default.json'
    return validate_prompt(json.loads(path.read_text(encoding='utf-8')))


def location(dataset):
    if not dataset or not Path(dataset).is_dir():
        raise ValueError('请先选择工作数据集')
    return Path(dataset) / '.project/caption_prompts.json'


def load(dataset):
    path = location(dataset)
    doc = json.loads(path.read_text(encoding='utf-8')) if path.exists() else {'presets': [], 'selected': 'default'}
    presets = []
    seen = {'default'}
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
            'presets': [dict(defaults(), id='default')] + presets}


def selected(dataset):
    doc = load(dataset)
    return validate_prompt(next(p for p in doc['presets'] if p['id'] == doc['selected']))


def update(dataset, body):
    doc = load(dataset)
    op = body.get('op')
    ident = body.get('id')
    if op == 'save':
        prompt = validate_prompt(body.get('prompt'))
        if ident == 'default':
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
        if ident == 'default':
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
    if len(doc['presets']) > 101:
        raise ValueError('最多保存 100 个自定义组')
    location(dataset).parent.mkdir(parents=True, exist_ok=True)
    atomic_json(location(dataset), dict(doc, presets=[p for p in doc['presets'] if p['id'] != 'default']))
    return doc
