# -*- coding: utf-8 -*-
"""Phase3 VLM打标：Qwen3-VL-8B 看图出结构化双语描述（JSON），不碰现有 caption。

输出：<图>.vlm.json {pose:{cn,en}, clothing:{cn,en}, scene:{cn,en}, light:{cn,en},
                       gaze, expression, model, precision}
合并成训练 caption 由审查页全量预览与一键写入完成。
精度：默认 NF4（bitsandbytes，包内已有）；可显式选择 INT8。
用法：
  runtime\\python.exe scripts\\caption_vlm.py --dir dataset_example\\10_mychar --trigger mychar [--precision int8] [--limit 3] [--dry-run]
"""
import argparse
from contextlib import nullcontext
import json
import os
import re
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pathlib import Path
from caption_pipeline import (FIELDS, validate_generated, images, face_folders,
                              read_json, atomic_text, atomic_json, save_annotation, compose)


try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESOURCE_ROOT = os.environ.get("ZLORA_RESOURCES", os.path.abspath(os.path.join(BASE, "..", "resources")))
VLM_MODELS = {"8b": os.path.join(RESOURCE_ROOT, "models", "Qwen3-VL-8B-Instruct"),
              "4b": os.path.join(RESOURCE_ROOT, "models", "Qwen3-VL-4B-Instruct")}
VLM_DIR = VLM_MODELS["8b"]
IMG_EXTS = (".jpg", ".jpeg", ".png", ".webp")

import caption_prompts as prompt_store
_DEFAULT = prompt_store.defaults()
SYS_ZH, FACE_ZH = _DEFAULT['system'], _DEFAULT['face']


def build_messages(processor, image, trigger, face=False, prompts=None):
    p = prompt_store.validate_prompt(prompts) if prompts is not None else prompt_store.defaults()
    return [{"role": "system", "content": [{"type": "text", "text": p['system'] + (p['face'] if face else '')}]},
            {"role": "user", "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": p['user'].format(trigger=trigger)}]}]


def decode_json(text):
    t = text.strip()
    if t.startswith('```') and t.endswith('```'):
        _, separator, body = t.partition('\n')
        if separator:
            t = body[:-3].strip()
    def unique_pairs(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError('重复 JSON 字段：' + key)
            result[key] = value
        return result
    # Never guess values from truncated output or silently discard missing fields.
    return json.loads(t, object_pairs_hook=unique_pairs)

def parse_json(text):
    return validate_generated(decode_json(text))


def load_model(precision, max_memory=None, model="8b"):
    import torch
    from transformers import (AutoProcessor, BitsAndBytesConfig,
                              Qwen3VLForConditionalGeneration)
    vdir = VLM_MODELS.get(model, VLM_MODELS["8b"])
    if precision == "int8":
        qc = BitsAndBytesConfig(load_in_8bit=True)
    else:
        qc = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                bnb_4bit_compute_dtype=torch.bfloat16,
                                llm_int8_enable_fp32_cpu_offload=True)
    kw = {"quantization_config": qc, "low_cpu_mem_usage": True, "local_files_only": True}
    if max_memory:
        kw["max_memory"] = max_memory
    kw["device_map"] = "auto"
    model = Qwen3VLForConditionalGeneration.from_pretrained(vdir, **kw)
    proc = AutoProcessor.from_pretrained(vdir, local_files_only=True)
    return model, proc


def _input_device(model):
    """dispatch 模型的输入放哪：优先 hf_device_map 首个真实设备；
    单卡整体加载时没有该属性，直接问 model.device。"""
    try:
        for d in model.hf_device_map.values():
            d = str(d)
            if d.startswith("cuda"):
                return d
            if d == "cpu":
                return "cpu"
    except AttributeError:
        pass
    try:
        return str(model.device)
    except Exception:
        pass
    import torch as _t
    return "cuda" if _t.cuda.is_available() else "cpu"


def read_caption_image(source, max_side):
    from PIL import Image
    if isinstance(source, (str, os.PathLike)) or hasattr(source, 'read'):
        with Image.open(source) as original:
            image = original.convert('RGB')
    else:
        image = source.copy()
    if max_side and max(image.size) > max_side:
        image.thumbnail((max_side, max_side), Image.LANCZOS)
    return image


def prepare_caption_inputs(processor, messages):
    batch = len(messages) > 1
    options = {'padding': True} if batch else {}
    return processor.apply_chat_template(
        messages if batch else messages[0], tokenize=True, add_generation_prompt=True,
        return_dict=True, return_tensors='pt', **options)


def generate_captions(model, processor, inputs, max_tokens, processor_lock=None):
    import torch
    inputs = inputs.to(_input_device(model))
    with torch.no_grad():
        output = model.generate(**inputs, max_new_tokens=max_tokens, do_sample=False)
    generated = output[:, inputs['input_ids'].shape[1]:].cpu()
    with processor_lock if processor_lock is not None else nullcontext():
        return processor.batch_decode(generated, skip_special_tokens=True, clean_up_tokenization_spaces=False)


def caption_one(model, proc, image, trigger, max_tokens=768, max_side=1024, face=False, prompts=None):
    image = read_caption_image(image, max_side)
    messages = build_messages(proc, image, trigger, face=face, prompts=prompts)
    inputs = prepare_caption_inputs(proc, [messages])
    return generate_captions(model, proc, inputs, max_tokens)[0]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--prompt-json', default='', help='创建任务时固定的提示词 JSON')
    ap.add_argument('--dir', required=True)
    ap.add_argument('--trigger', required=True)
    ap.add_argument('--model', default='8b', choices=['8b', '4b'])
    ap.add_argument('--precision', default='nf4', choices=['int8', 'nf4'])
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--max-tokens', type=int, default=768)
    ap.add_argument('--max-side', type=int, default=1024)
    ap.add_argument('--files', default='')
    ap.add_argument('--redo', action='store_true')
    ap.add_argument('--face', action='store_true', help='按脸部裁剪图打标')
    ap.add_argument('--face-all', action='store_true', help='逐一处理工作集中的全部 face 目录')
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--cpu-offload', action='store_true')
    ap.add_argument('--max-gpu-mem', default='')
    args = ap.parse_args(argv)
    prompts = prompt_store.validate_prompt(json.loads(args.prompt_json)) if args.prompt_json else prompt_store.defaults()
    from data_policy import guard_environment_write
    guard_environment_write(Path(args.dir) / '_caption_write.lock')
    if not args.trigger.strip():
        ap.error('触发词不能为空')
    folders = face_folders(args.dir) if args.face_all else [Path(args.dir).resolve()]
    want = {w.strip().lower() for w in args.files.replace(',', ' ').split() if w.strip()}
    work = [(folder, p) for folder in folders for p in images(folder)
            if not want or p.name.lower() in want or p.stem.lower() in want]
    if args.limit > 0:
        work = work[:args.limit]
    if args.smoke:
        work = work[:1]
    if not work:
        print('没有匹配的图片')
        return 2
    pending, skipped = [], 0
    for folder, img in work:
        face = args.face or args.face_all or 'face' in folder.name.lower()
        if not args.redo:
            try:
                existing = read_json(img.with_suffix('.vlm.json'))
                if isinstance(existing, dict):
                    pose = existing.get('pose')
                    lang = 'cn' if isinstance(pose, dict) and pose.get('cn') else 'en'
                    compose(existing, args.trigger, lang=lang)
                    skipped += 1
                    continue
            except (ValueError, OSError, TypeError):
                pass
        pending.append((folder, img, face))
    if args.dry_run:
        print(json.dumps({'prompt': prompts['system'], 'face_prompt': prompts['face'], 'user_prompt': prompts['user'],
                          'pending': [str(x[1]) for x in pending], 'skipped': skipped}, ensure_ascii=False, indent=2))
        return 0
    if not pending:
        print('全部已有可读标注，跳过 %d 张；如需重新生成请勾选重打。' % skipped)
        return 0
    import torch
    max_mem = ({0: '1024MiB', 'cpu': '14GiB'} if args.cpu_offload else
               ({0: args.max_gpu_mem, 'cpu': '12GiB'} if args.max_gpu_mem else None))
    precision = args.precision
    try:
        model, proc = load_model(precision, max_mem, args.model)
    except Exception as exc:
        if precision == 'int8' and any(t in str(exc).lower() for t in ('memory', 'dispatch', 'cuda')):
            print('INT8 加载失败，改用 NF4：' + str(exc)[:150])
            torch.cuda.empty_cache()
            precision = 'nf4'
            model, proc = load_model(precision, max_mem, args.model)
        else:
            raise
    ok, failures = 0, []
    for idx, (folder, img, face) in enumerate(pending, 1):
        data, reason = None, ''
        for attempt in range(2):
            try:
                raw = caption_one(model, proc, str(img), args.trigger,
                                  max(args.max_tokens, 1024) if attempt else args.max_tokens,
                                  args.max_side, face=face, prompts=prompts)
                rawdir = folder / '_vlm_raw'
                rawdir.mkdir(exist_ok=True)
                atomic_text(rawdir / (img.stem + '.attempt%d.txt' % (attempt + 1)), raw)
                data = parse_json(raw)
                break
            except (ValueError, TypeError) as exc:
                reason = str(exc)
                print('[%d/%d] %s 格式校验失败，%s：%s' % (idx, len(pending), img.name,
                      '重试一次' if not attempt else '保留原文件并记入失败清单', reason), flush=True)
            except Exception as exc:
                reason = str(exc)
                break
        if data is None:
            failures.append({'image': str(img), 'error': reason})
            continue
        data['_meta'] = {'trigger': args.trigger, 'model': 'Qwen3-VL-%s-Instruct' % args.model.upper(),
                         'prompt': prompts, 'precision': precision, 'schema_version': 2, 'scope': 'face' if face else 'body'}
        try:
            save_annotation(folder, img.name, data)
            ok += 1
            print('[%d/%d] %s OK（%s）' % (idx, len(pending), img.name, '脸部' if face else '全身'), flush=True)
        except Exception as exc:
            failures.append({'image': str(img), 'error': str(exc)})
    for folder in folders:
        atomic_json(folder / '_caption_failures.json', [f for f in failures if Path(f['image']).parent == folder])
    print('打标完成：成功 %d，跳过 %d，失败 %d。请在审查页查看整批并一键写入。' % (ok, skipped, len(failures)))
    return 1 if failures else 0


if __name__ == '__main__':
    raise SystemExit(main())
