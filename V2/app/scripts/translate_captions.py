"""Translate saved Chinese annotation fields through an installed Ollama model.

Each image is saved only after a complete validated response. Existing annotations
are backed up by caption_pipeline; paired training txt files remain reviewable.
"""
import argparse
import copy
import json
import sys
import urllib.request
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import caption_pipeline as cp


def translate_fields(chinese, host, model):
    active = {k: v for k, v in chinese.items() if v.strip()}
    if not active:
        return {k: '' for k in cp.FIELDS}
    payload = {'model': model, 'stream': False, 'format': 'json',
               'system': 'Translate Chinese photo annotation values into English. Preserve facts, uncertainty and anatomical sides exactly. Do not add visual details. Return only a JSON object with the same keys and English string values.',
               'prompt': json.dumps(active, ensure_ascii=False),
               'options': {'temperature': 0, 'num_predict': 1024}}
    request = urllib.request.Request(host.rstrip('/') + '/api/generate',
                                    data=json.dumps(payload).encode('utf-8'),
                                    headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(request, timeout=180) as response:
        result = json.load(response)
    if result.get('error'):
        raise ValueError(str(result['error']))
    if result.get('done_reason') == 'length':
        raise ValueError('翻译输出被截断')
    english = json.loads(result.get('response') or '')
    if not isinstance(english, dict) or set(english) != set(active):
        raise ValueError('翻译字段不完整，保留原标注')
    if any(not isinstance(v, str) or not v.strip() for v in english.values()):
        raise ValueError('翻译含无效或空字段，保留原标注')
    return {k: english[k].strip() if k in active else '' for k in cp.FIELDS}


def translate_folder(root, host, model):
    from data_policy import guard_environment_write
    root = Path(root).resolve()
    guard_environment_write(root / '_translation_write.lock')
    folders = cp.image_folders(root)
    work = [(folder, image) for folder in folders for image in cp.images(folder)]
    if not work:
        raise ValueError('范围内没有可翻译的图片')
    succeeded, failed = 0, []
    for index, (folder, image) in enumerate(work, 1):
        try:
            path = image.with_suffix('.vlm.json')
            original = path.read_bytes()
            data = cp.read_json(path)
            chinese = {}
            for key in cp.FIELDS:
                pair = data.get(key)
                if not isinstance(pair, dict) or not isinstance(pair.get('cn'), str):
                    raise ValueError('缺少结构化中文字段：' + key)
                chinese[key] = pair['cn']
            english = translate_fields(chinese, host, model)
            updated = copy.deepcopy(data)
            for key in cp.FIELDS:
                updated[key]['en'] = english[key]
            cp.save_annotation(folder, image.name, updated, expected_source=original)
            succeeded += 1
            print('[%d/%d] %s 已重译英文（中文保留，txt 请另行审查写入）' % (index, len(work), image.name), flush=True)
        except Exception as exc:
            failed.append({'image': str(image.relative_to(root)), 'error': str(exc)})
            print('[%d/%d] %s 翻译失败，原标注保留：%s' % (index, len(work), image.name, exc), flush=True)
    cp.atomic_json(root / '_translation_failures.json', failed)
    print('翻译完成：成功 %d，失败 %d' % (succeeded, len(failed)), flush=True)
    return 1 if failed else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dir', required=True)
    parser.add_argument('--host', required=True)
    parser.add_argument('--model', required=True)
    args = parser.parse_args()
    return translate_folder(args.dir, args.host, args.model)


if __name__ == '__main__':
    raise SystemExit(main())
