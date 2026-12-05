"""Read validation images and manage numbered LoRA files within a training run."""
import json
import os
import re
from pathlib import Path

import data_policy as policy


OUTPUT_DIRS = ('training', 'output')
IMAGE_SUFFIXES = {'.jpg', '.jpeg', '.png', '.webp'}
EARLY_STEP = 1000
RAW_SAMPLE = re.compile(r'\d{8,}_{1,2}(\d{9})_(\d+)')
NAMED_SAMPLE = re.compile(r'(.+)_(\d{9})(?:_(\d+))?')
STANDARD_NAMES = ('全身站姿', '全身坐姿', '半身', '脸部特写')
ENGLISH_NAMES = ('standing', 'sitting', 'upper', 'closeup')


def regular_files(root, suffixes):
    root = Path(root)
    policy.no_links(root, root)
    for folder, dirs, names in os.walk(root):
        base = Path(folder)
        for name in list(dirs):
            try:
                policy.no_links(root, base / name)
            except ValueError:
                dirs.remove(name)
        dirs.sort()
        for name in sorted(names):
            file = base / name
            if file.suffix.lower() in suffixes and file.is_file():
                try:
                    policy.no_links(root, file)
                except ValueError:
                    continue
                yield file


def remove_early_loras(dataset, output, save_root, prefix, step, *, final=False):
    """Only after the current LoRA save succeeded; never sweep other runs."""
    if step < EARLY_STEP:
        return [], []
    dataset, output, save_root = map(Path, (dataset, output, save_root))
    output = policy.assert_writable(dataset, output)
    save_root = policy.assert_writable(dataset, save_root)
    if (output.parent != dataset.resolve() / 'training' or save_root.parent != output
            or not prefix or Path(prefix).name != prefix):
        raise ValueError('早期 LoRA 清理路径不属于当前训练任务')
    current = save_root / (prefix + ('' if final else f'_{step:09d}') + '.safetensors')
    policy.assert_writable(dataset, current)
    if not current.is_file() or current.stat().st_size == 0:
        return [], []
    numbered = re.compile(re.escape(prefix) + r'_(\d{9})\.safetensors')
    removed, failures = [], []
    for file in sorted(save_root.iterdir()):
        match = numbered.fullmatch(file.name)
        if match is None or int(match[1]) >= EARLY_STEP or not file.is_file():
            continue
        try:
            policy.assert_writable(dataset, file)
            size = file.stat().st_size
            file.unlink()
            removed.append((file.name, size))
        except (OSError, ValueError) as error:
            failures.append(f'{file.name}：{error}')
    return removed, failures


def _jobs(dataset):
    path = dataset / '.project/logs/gui_queue.json'
    try:
        policy.no_links(dataset, path)
        rows = json.loads(path.read_text(encoding='utf-8-sig'))
        return {j['name']: j for j in rows if isinstance(j, dict) and j.get('name')
                and j.get('kind', 'train') in ('train', 'pipeline', 'v2_pipeline')}
    except (OSError, ValueError, TypeError):
        return {}


def _process_config(dataset, sample_dir, run_dir, job):
    try:
        import yaml
    except ImportError:
        return {}
    paths = [sample_dir.parent / 'config.yaml', run_dir / 'config.yaml']
    if re.fullmatch(r'j\d+', str(job.get('id', ''))):
        paths.append(dataset / '.project/configs' / f'_gui_{job["id"]}.yaml')
    for file in paths:
        try:
            policy.no_links(dataset, file)
            with file.open(encoding='utf-8-sig') as stream:
                process = yaml.safe_load(stream)['config']['process'][0]
            if isinstance(process, dict):
                return process
        except (OSError, ValueError, TypeError, KeyError, IndexError, yaml.YAMLError):
            continue
    return {}


def _prompt_seeds(sample):
    if not isinstance(sample, dict):
        return []
    items = sample.get('samples')
    if not isinstance(items, list):
        prompts = sample.get('prompts')
        items = [{'prompt': p} for p in prompts] if isinstance(prompts, list) else []
    seed = sample.get('seed')
    current = seed if type(seed) is int and seed >= 0 else None
    values = []
    for index, item in enumerate(items):
        if sample.get('walk_seed') is True:
            current = seed + index if type(seed) is int and seed >= 0 else None
        item = item if isinstance(item, dict) else {}
        prompt = item.get('prompt')
        prompt = ' '.join(prompt.split()) if isinstance(prompt, str) else ''
        explicit = item.get('seed')
        if type(explicit) is int:
            current = explicit if explicit >= 0 else None
        override = re.search(r'\s--(?:d|seed)\s+(-?\d+)(?=\s|$)', prompt)
        override_value = int(override[1]) if override else current
        values.append((prompt, str(override_value) if override_value is not None and override_value >= 0 else None))
    return values


def _sample_slot(file, names):
    raw = RAW_SAMPLE.fullmatch(file.stem)
    if raw:
        index = int(raw[2])
        return int(raw[1]), index, names[index] if index < len(names) else ''
    named = NAMED_SAMPLE.fullmatch(file.stem)
    if not named:
        return None
    name = named[1]
    for sequence in (names, STANDARD_NAMES, ENGLISH_NAMES):
        if sequence.count(name) == 1:
            return int(named[2]), sequence.index(name), name
    numbered = re.fullmatch(r'(?:sample|pic)([1-9]\d*)', name)
    return int(named[2]), (int(numbered[1]) - 1 if numbered else None), name


def rename_samples(sample_dir, names):
    changed = 0
    for file in sorted(Path(sample_dir).iterdir()):
        raw = RAW_SAMPLE.fullmatch(file.stem)
        if not raw or file.suffix.lower() not in IMAGE_SUFFIXES or not file.is_file() or file.is_symlink():
            continue
        step, index = raw[1], int(raw[2])
        name = names[index] if index < len(names) else f'pic{index + 1}'
        target = file.with_name(f'{name}_{step}{file.suffix}')
        duplicate = 2
        while target.exists():
            target = file.with_name(f'{name}_{step}_{duplicate}{file.suffix}')
            duplicate += 1
        try:
            file.rename(target)
            changed += 1
        except OSError:
            pass
    return changed


def sample_names(names):
    return [re.sub(r'[\\/:*?"<>|]', '_', str(name).strip()) or f'pic{index+1}'
            for index, name in enumerate(names or [])]


def _image_is_complete(file):
    """Avoid exposing a JPEG/PNG/WebP while the training process is writing it."""
    try:
        size = file.stat().st_size
        if size < 12:
            return False
        with file.open('rb') as stream:
            head = stream.read(12)
            if file.suffix.lower() == '.webp':
                return head[:4] == b'RIFF' and head[8:] == b'WEBP' and int.from_bytes(head[4:8], 'little') + 8 == size
            if file.suffix.lower() == '.png':
                stream.seek(-12, 2)
                return head.startswith(b'\x89PNG\r\n\x1a\n') and stream.read() == b'\0\0\0\0IEND\xaeB\x60\x82'
            stream.seek(-2, 2)
            return head.startswith(b'\xff\xd8') and stream.read() == b'\xff\xd9'
    except OSError:
        return False


def image_path(dataset, relative):
    parts = Path(relative).parts
    if len(parts) < 3 or parts[0] not in OUTPUT_DIRS or parts[-2].casefold() != 'samples' or '..' in parts:
        raise ValueError('验证图必须位于当前工作集的训练输出目录')
    file = dataset.joinpath(*parts)
    policy.no_links(dataset, file)
    if file.suffix.lower() not in IMAGE_SUFFIXES or _sample_slot(file, ()) is None or not _image_is_complete(file):
        raise ValueError('验证图不存在或尚未写完')
    return file


def validation_samples(dataset):
    """Index completed images even when the task record or LoRA is absent."""
    dataset = Path(dataset).resolve()
    jobs = _jobs(dataset)
    runs, poses, rows, contexts = {}, {}, [], {}
    for sub in OUTPUT_DIRS:
        base = dataset / sub
        policy.no_links(dataset, base)
        for file in regular_files(base, IMAGE_SUFFIXES):
            parts = file.relative_to(dataset).parts
            if len(parts) < 3 or file.parent.name.casefold() != 'samples':
                continue
            run_dir = base / parts[1] if len(parts) > 3 else base
            run = run_dir.relative_to(dataset).as_posix()
            if file.parent not in contexts:
                job = jobs.get(run_dir.name, {})
                cfg = _process_config(dataset, file.parent, run_dir, job)
                names = sample_names(job.get('sample_names'))
                sample = cfg.get('sample') or {}
                if not isinstance(sample, dict):
                    sample = {}
                train, network = (cfg.get(key) if isinstance(cfg.get(key), dict) else {}
                                  for key in ('train', 'network'))
                groups = cfg.get('datasets')
                resolution = (groups[0].get('resolution') if isinstance(groups, list) and groups
                              and isinstance(groups[0], dict) else None)
                if isinstance(resolution, list):
                    resolution = '+'.join(map(str, resolution))
                parameters = {'rank': job.get('rank', network.get('linear')),
                              'accum': job.get('accum', train.get('gradient_accumulation')),
                              'lr': job.get('lr', train.get('lr')),
                              'resolution': job.get('resolution_label', resolution)}
                contexts[file.parent] = (names, _prompt_seeds(sample), _prompt_seeds(cfg.get('first_sample') or sample), parameters)
            names, specs, initial_specs, parameters = contexts[file.parent]
            slot = _sample_slot(file, names)
            if slot is None or not _image_is_complete(file):
                continue
            step, index, name = slot
            if step == 0:
                specs = initial_specs
            prompt, seed = specs[index] if index is not None and index < len(specs) else ('', None)
            generic_name = re.fullmatch(r'(?:sample|pic)\d+', name)
            label = (name if name and not generic_name else prompt or name) or f'验证图 {index + 1}'
            # An unnamed slot without metadata has no shared identity across runs.
            identity = prompt or (name if name else [run, label])
            pose = json.dumps([identity, seed], ensure_ascii=False)
            poses.setdefault(pose, {'id': pose, 'label': label, 'prompt': prompt, 'seed': seed})
            runs[run] = {'id': run, 'label': run_dir.name, 'parameters': parameters}
            rows.append({'run': run, 'pose': pose, 'step': step, 'file': file.relative_to(dataset).as_posix()})
    return {'runs': list(runs.values()), 'poses': list(poses.values()), 'images': rows}
