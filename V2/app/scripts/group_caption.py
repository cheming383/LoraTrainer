"""Grouped VLM captioning with bounded CPU prefetch and per-image validation."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
import sys
import threading
import time
from pathlib import Path

# Embedded Windows Python runs with safe_path enabled.
if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))

import caption_pipeline as cp
import dataset_store as ds
import data_policy as policy

DEFAULT_MAX_SIDE = 1024
DEFAULT_MAX_TOKENS = 700
BATCH_SIZES = (1, 2, 4)


def caption_options(body):
    side = int(body.get('max_side', DEFAULT_MAX_SIDE))
    tokens = int(body.get('max_tokens', DEFAULT_MAX_TOKENS))
    batch = int(body.get('batch_size', 1))
    if side not in (0, 768, 1024, 2048) or not 256 <= tokens <= 2048 or batch not in BATCH_SIZES:
        raise ValueError('打标参数无效：长边 768/1024/2048/原图，输出 256–2048 token，批量 1/2/4')
    return {'max_side': side, 'max_tokens': tokens, 'batch_size': batch}


def validate_output(raw):
    from caption_vlm import decode_json
    data = decode_json(raw)
    warnings = []
    if isinstance(data, dict):
        for field in cp.FIELDS:
            if field == 'pose':
                continue
            value = data.get(field)
            if isinstance(value, dict) and set(value) == {'cn', 'en'}:
                if all(isinstance(value[lang], str) for lang in ('cn', 'en')):
                    if bool(value['cn'].strip()) != bool(value['en'].strip()):
                        warnings.append({'field': field, 'original': value,
                                         'reason': '模型只填写了一种语言，请核对原图后补写'})
                        data[field] = {'cn': '', 'en': ''}
    return cp.validate_generated(data), warnings


def load_caption_model(vlm, plan):
    precision = plan['precision']
    try:
        return vlm.load_model(precision, model=plan['model']), precision
    except Exception as error:
        if precision != 'int8' or not any(word in str(error).lower() for word in ('memory', 'dispatch', 'cuda')):
            raise
        print('INT8 加载失败，改用 NF4：' + str(error), flush=True)
    import torch
    torch.cuda.empty_cache()
    return vlm.load_model('nf4', model=plan['model']), 'nf4'


def _run_model(pending, plan, job_dir, save, fail):
    import torch
    import caption_vlm as vlm

    # Jobs saved before this release retain the former token and image limits.
    options = caption_options({'max_side': 1024, 'max_tokens': 1024, **plan})
    side, tokens, batch_size = (options[k] for k in ('max_side', 'max_tokens', 'batch_size'))
    (model, processor), precision = load_caption_model(vlm, plan)
    if batch_size > 1:
        processor.tokenizer.padding_side = "left"
    processor_lock = threading.Lock()
    placement = sorted({str(device) for device in (getattr(model, 'hf_device_map', None) or {}).values()})
    print(f'打标参数：长边={side or "原图"}，输出上限={tokens} token，批量={batch_size}，模型分布={placement or [str(model.device)]}', flush=True)

    raw_dir = job_dir / 'vlm_raw'
    raw_dir.mkdir(parents=True, exist_ok=True)
    schema_hint = ('请严格输出完整 JSON。pose 必须是非空的 cn/en 字符串对象。'
                   '所有其他字段也必须是 cn/en 对象，无法判断时两项均为空字符串。'
                   '每个字段只写简短描述。')

    def messages_for(item, retry=False):
        image, row = item
        raw = image.read_bytes()
        if hashlib.sha256(raw).hexdigest() != row['image_sha256']:
            raise ValueError('排队后图片变化：' + row['source'])
        prepared = vlm.read_caption_image(io.BytesIO(raw), side)
        prompts = row['prompts']
        if retry:
            prompts = dict(prompts, system=prompts['system'] + '\n' + schema_hint)
        return vlm.build_messages(processor, prepared, row['trigger'], face=row['face'], prompts=prompts)

    def prepare(items):
        begin = time.perf_counter()
        ready = []
        for item in items:
            try:
                ready.append((item, messages_for(item), None))
            except Exception as error:
                ready.append((item, None, error))
        inputs = None
        batch_error = None
        messages = [message for _, message, error in ready if error is None]
        if messages:
            try:
                with processor_lock:
                    inputs = vlm.prepare_caption_inputs(processor, messages)
            except Exception as error:
                batch_error = error
        return ready, inputs, batch_error, time.perf_counter() - begin

    def write_raw(item, raw, attempt):
        key = cp.digest(item[1]['source'])[:20]
        cp.atomic_text(raw_dir / f'{key}.attempt{attempt}.txt', raw)

    generation_seconds = 0.0

    def generate(inputs, limit):
        nonlocal generation_seconds
        start = time.perf_counter()
        try:
            return vlm.generate_captions(model, processor, inputs, limit, processor_lock)
        finally:
            generation_seconds += time.perf_counter() - start

    def generate_single(messages, limit):
        with processor_lock:
            inputs = vlm.prepare_caption_inputs(processor, [messages])
        return generate(inputs, limit)[0]

    def process(item, raw):
        write_raw(item, raw, 1)
        try:
            data, warnings = validate_output(raw)
        except (ValueError, TypeError) as error:
            print(f'{item[1]["source"]} 格式错误：{error}，带格式要求重试一次', flush=True)
            # An incomplete JSON may have hit the output limit.
            limit = min(2048, max(tokens, 1024)) if isinstance(error, json.JSONDecodeError) else tokens
            raw = generate_single(messages_for(item, retry=True), limit)
            write_raw(item, raw, 2)
            data, warnings = validate_output(raw)
        save(item, data, precision, warnings)

    # A single producer owns the processor during normal inference. The next
    # batch stays on CPU while the GPU decodes the current batch.
    allow_batch = batch_size > 1
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix='caption-prep') as executor:
        index = min(batch_size, len(pending))
        future = executor.submit(prepare, pending[:index])
        while future is not None:
            wait_start = time.perf_counter()
            ready, inputs, batch_error, prepare_time = future.result()
            wait_time = time.perf_counter() - wait_start
            next_index = min(index + batch_size, len(pending))
            future = executor.submit(prepare, pending[index:next_index]) if index < len(pending) else None
            index = next_index
            items = [(item, messages) for item, messages, error in ready if error is None]
            for item, _, error in ready:
                if error is not None:
                    fail(item, error)

            generation_seconds = 0.0
            texts = None
            if inputs is not None and (allow_batch or len(items) == 1):
                try:
                    texts = generate(inputs, tokens)
                    if len(texts) != len(items):
                        raise ValueError('模型返回的结果数量不匹配')
                except Exception as error:
                    batch_error = error
            inputs = None
            if batch_error is not None:
                if len(items) == 1:
                    fail(items[0][0], batch_error)
                    items = []
                else:
                    print(f'批量处理失败，改为逐张处理：{batch_error}', flush=True)
                    # Drop the exception traceback and tensor references before a retry.
                    batch_error = None
                    texts = None
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    batch_size = 1
                    allow_batch = False
            for position, (item, messages) in enumerate(items):
                try:
                    raw = texts[position] if texts is not None else generate_single(messages, tokens)
                    process(item, raw)
                except Exception as error:
                    fail(item, error)
            print(f'打标计时：{len(ready)} 张，CPU准备 {prepare_time:.2f}s，等待准备 {wait_time:.2f}s，生成与解码 {generation_seconds:.2f}s', flush=True)


def run(dataset, plan, provider=None):
    root = Path(dataset).resolve()
    job_dir = root / '.project/jobs' / plan['job_id']
    policy.assert_writable(root, job_dir)
    pending = []
    errors = []
    repaired = 0
    skipped = 0

    def fail(item, error):
        source = item[1]['source']
        errors.append({'image': source, 'error': str(error)})
        print(f'{source} 失败：{error}', flush=True)

    for row in plan['assets']:
        image = root / row['source']
        policy.assert_writable(root, image)
        item = (image, row)
        annotation = image.with_suffix('.vlm.json')
        if not plan.get('redo') and annotation.exists():
            try:
                cp.validate_generated(cp.read_json(annotation))
                skipped += 1
                continue
            except (ValueError, TypeError):
                pass
        if cp.file_hash(annotation) != row['annotation_sha256']:
            fail(item, ValueError('排队后标注已修改，请重建任务'))
            continue
        pending.append(item)

    positions = {row['source']: i for i, (_, row) in enumerate(pending, 1)}

    def save(item, data, precision, warnings):
        nonlocal repaired
        image, row = item
        # Inference can run long enough for a user to replace the source.
        if ds.digest(image) != row['image_sha256']:
            raise ValueError('打标期间图片变化，请重建任务')
        data['_meta'] = {'trigger': row['trigger'], 'group_id': row['group_id'], 'prompt': row['prompts'],
                         'model': plan['model'], 'precision': precision, 'schema_version': 2,
                         'scope': 'face' if row['face'] else 'body'}
        if warnings:
            data['_meta']['review_warnings'] = warnings
        cp.save_annotation(image.parent, image.name, data, expected_hash=row['annotation_sha256'])
        repaired += bool(warnings)
        status = 'OK，待核对 ' + '、'.join(w['field'] for w in warnings) if warnings else 'OK'
        print(f'[{positions[row["source"]]}/{len(pending)}] {row["source"]} {status}', flush=True)

    if provider is None:
        if pending:
            _run_model(pending, plan, job_dir, save, fail)
    else:
        for item in pending:
            image, row = item
            try:
                if ds.digest(image) != row['image_sha256']:
                    raise ValueError('排队后图片变化：' + row['source'])
                save(item, cp.validate_generated(provider(image, row)), plan['precision'], [])
            except Exception as error:
                fail(item, error)
    ds.atomic_json(job_dir / 'caption_failures.json', errors)
    print(f'打标完成：跳过 {skipped}，成功 {len(plan["assets"]) - skipped - len(errors)}，待核对 {repaired}，失败 {len(errors)}', flush=True)
    return 1 if errors else 0


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', required=True)
    parser.add_argument('--manifest', required=True)
    args = parser.parse_args()
    root = Path(args.dataset).resolve()
    path = Path(args.manifest)
    policy.assert_writable(root, path)
    raise SystemExit(run(root, cp.read_json(path)))
