"""Evaluation manifests, read-only cross-dataset inputs, portable report snapshots."""
import json
import math
import os
import time
import uuid
from pathlib import Path
import dataset_store as store
import data_policy as policy
from evaluation_metrics import digest, IQA_FILES

EXTS = {'.jpg', '.jpeg', '.png', '.webp', '.bmp'}
DEFAULT_PROMPTS = [
    '{trigger}, portrait photograph, close-up, front view, soft daylight',
    '{trigger}, portrait photograph, three-quarter view, neutral expression',
    '{trigger}, portrait photograph, side profile, soft window light',
    '{trigger}, photograph, half-body, smiling, outdoors',
    '{trigger}, photograph, half-body, seated indoors, neutral expression',
    '{trigger}, photograph, full-body standing, plain background',
    '{trigger}, photograph, full-body walking on a street, daylight',
    '{trigger}, photograph, half-body, warm evening light',
]


def image_paths(values):
    result = []
    for value in values:
        p = Path(value).expanduser().resolve()
        if p.is_dir():
            result.extend(x.resolve() for x in sorted(p.iterdir()) if x.is_file() and x.suffix.lower() in EXTS)
        elif p.is_file() and p.suffix.lower() in EXTS:
            result.append(p)
        else:
            raise ValueError('图片或目录不存在：' + str(p))
    return list(dict.fromkeys(result))


def catalog(workspace):
    files = []
    for dataset in sorted(Path(workspace).iterdir()):
        if not dataset.is_dir() or dataset.is_symlink():
            continue
        for name in ('training', 'output'):
            root = dataset / name
            if root.is_dir():
                for p in sorted(root.rglob('*.safetensors')):
                    files.append({'path': str(p.resolve()), 'label': str(p.relative_to(workspace)),
                                  'remote_lora': p.name})
    return files


def run_root(dataset, ident):
    if not ident or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-' for c in ident):
        raise ValueError('评估编号无效')
    root = Path(dataset) / '.project/evaluations' / ident
    policy.assert_writable(dataset, root)
    return root


def copy_image(source, root, relative):
    from PIL import Image, ImageOps
    p = root / relative
    p.parent.mkdir(parents=True, exist_ok=True)
    fingerprint = digest(source)
    with Image.open(source) as im:
        im = ImageOps.exif_transpose(im).convert('RGB')
        im.save(p, 'PNG')
        size = list(im.size)
    if digest(source) != fingerprint:
        raise ValueError('读取期间图片被修改：' + str(source))
    return {'source': str(source), 'name': Path(source).name, 'sha256': fingerprint,
            'image': relative, 'snapshot_sha256': digest(p), 'size': size}


def prepare(dataset, body):
    dataset = Path(dataset).resolve()
    if not dataset.is_dir():
        raise ValueError('输出工作集不可用')
    references = image_paths(body.get('references') or [])
    if not references:
        raise ValueError('请至少选择一张参考照片')
    candidates = body.get('candidates') or []
    if not candidates:
        raise ValueError('请至少添加一个比较对象')
    mode = body.get('mode', 'generate')
    if mode not in ('generate', 'existing'):
        raise ValueError('评估模式无效')
    prompts = list(dict.fromkeys(str(x).strip() for x in body.get('prompts', DEFAULT_PROMPTS) if str(x).strip()))
    seed_values = body.get('seeds', [42, 123, 456])
    if any(isinstance(x, bool) or int(x) != float(x) for x in seed_values):
        raise ValueError('种子必须是整数')
    seeds = list(dict.fromkeys(int(x) for x in seed_values))
    if not prompts or not seeds or any(s < 0 or s > 2**53-1 for s in seeds):
        raise ValueError('提示词不能为空；种子须为 0 至 9007199254740991 的整数')
    metrics = list(dict.fromkeys(body.get('metrics', ['face'])))
    if not metrics or any(m not in ('face', 'musiq', 'clipiqa') for m in metrics):
        raise ValueError('请至少选择一种受支持的评分')
    generation = dict(body.get('generation') or {})
    generation['steps'] = int(generation.get('steps', 8))
    generation['width'] = int(generation.get('width', 1024))
    generation['height'] = int(generation.get('height', 1024))
    if not 1 <= generation['steps'] <= 1000:
        raise ValueError('生成步数须在 1–1000 之间')
    if any(generation[k] < 64 or generation[k] > 4096 or generation[k] % 16 for k in ('width', 'height')):
        raise ValueError('分辨率须为 64–4096 且是 16 的倍数')
    generation.setdefault('unet', 'z_image_turbo_bf16.safetensors')
    generation.setdefault('clip', 'qwen_3_4b.safetensors')
    generation.setdefault('vae', 'ae.safetensors')
    generation.setdefault('addr', 'http://127.0.0.1:8188')
    from comfyui_test import validate_addr, load_workflow
    if mode == 'generate':
        validate_addr(generation['addr'])
        workflow = load_workflow(generation.get('workflow') or None)
    else:
        workflow = None
    normalized, remote_names = [], {}
    for i, raw in enumerate(candidates):
        c = dict(raw)
        c['id'] = 'c%03d' % (i+1)
        c['label'] = str(c.get('label') or Path(c.get('path') or '').name or c['id'])
        c['strength'] = float(c.get('strength', 0.9))
        if not math.isfinite(c['strength']) or not -5 <= c['strength'] <= 5:
            raise ValueError('LoRA 强度须在 -5 至 5 之间')
        if mode == 'generate':
            p = Path(c.get('path') or '').expanduser().resolve()
            if not p.is_file() or p.suffix.lower() != '.safetensors':
                raise ValueError('LoRA 文件不存在：' + str(p))
            # Owner-local files remain portable; external candidates remain explicit read-only inputs.
            c['path'] = str(p.relative_to(dataset)) if policy.inside(dataset, p) else str(p)
            c['remote_lora'] = str(c.get('remote_lora') or p.name).replace('\\', '/')
            remote_key = c['remote_lora'].casefold()
            if remote_key in remote_names and remote_names[remote_key] != str(p):
                raise ValueError('不同本地模型使用了同一个 ComfyUI 名称：' + c['remote_lora'] +
                                 '。请使用不同远程文件名或子目录，以免实际比较同一个模型。')
            remote_names[remote_key] = str(p)
            c['trigger'] = str(c.get('trigger') or '').strip()
            if any('{trigger}' in p for p in prompts) and not c['trigger']:
                raise ValueError('请为每个生成候选填写触发词')
        else:
            c['_images'] = image_paths([c.get('path') or ''])
            if not c['_images']:
                raise ValueError('候选图片目录为空：' + str(c.get('path')))
        normalized.append(c)
    ident = time.strftime('%Y%m%d_%H%M%S') + '_' + uuid.uuid4().hex[:8]
    root = run_root(dataset, ident)
    root.mkdir(parents=True, exist_ok=False)
    doc = {'schema': 1, 'id': ident, 'created': time.strftime('%Y-%m-%d %H:%M:%S'),
           'mode': mode, 'metrics': metrics, 'references': [], 'duplicate_references': [],
           'candidates': normalized, 'prompts': prompts, 'seeds': seeds, 'generation': generation,
           'workflow': workflow, 'aggregation': 'median of valid reference similarities per image; mean of valid image medians',
           'notes': ['服装绑定是目标，不计算换衣成功率。', '相似度不是概率；质量分不是油腻度或真实性。',
                     '已生成图片模式未验证提示词/种子一致性。' if mode == 'existing' else 'ComfyUI 远程权重名称需由使用者确认与本地权重一致。']}
    seen = set()
    try:
        for p in references:
            h = digest(p)
            if h in seen:
                doc['duplicate_references'].append(str(p)); continue
            seen.add(h)
            doc['references'].append(copy_image(p, root, 'references/r%04d.png' % (len(seen))))
        for c in normalized:
            if mode == 'existing':
                c['inputs'] = [copy_image(p, root, 'images/%s/i%04d.png' % (c['id'], j+1))
                               for j, p in enumerate(c.pop('_images'))]
        store.atomic_json(root / 'manifest.json', doc)
        store.atomic_json(root / 'report.json', {'id': ident, 'status': 'queued', 'references': doc['references'], 'candidates': [], 'errors': []})
        return root, doc
    except Exception as exc:
        store.atomic_json(root / 'preparation_error.json', {'error': str(exc)})
        raise


def list_runs(dataset):
    parent = Path(dataset) / '.project/evaluations'
    if not parent.is_dir():
        return []
    result = []
    for root in sorted(parent.iterdir(), reverse=True):
        try:
            run_root(dataset, root.name)
            data = json.loads((root / 'report.json').read_text(encoding='utf-8'))
            result.append({'id': root.name, 'status': data['status']})
        except (OSError, ValueError, KeyError):
            continue
    return result


def resources_status(resources):
    base = Path(resources) / 'models'
    files = {k: base / 'quality' / v for k, v in IQA_FILES.items()}
    files['face'] = base / 'insightface/models/buffalo_l/w600k_r50.onnx'
    return {k: {'path': str(v), 'exists': v.is_file() and v.stat().st_size > 0} for k, v in files.items()}
