"""Synchronized checkpoint pairs stored entirely inside one dataset.

The trainer must call capture while paused in its save method. This module does
not infer optimizer compatibility from filenames or timestamps in old outputs.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import uuid
from pathlib import Path

from dataset_store import atomic_json, digest, within


def tree_digest(paths: list[Path]) -> str:
    """Hash files by relative name and content; do not depend on drive letters."""
    h = hashlib.sha256()
    for root in paths:
        if not root.exists():
            raise ValueError('缺少训练资源：' + str(root))
        files = ([root] if root.is_file() else sorted(p for p in root.rglob('*')
                 if p.is_file() and '__pycache__' not in p.parts and p.suffix not in ('.pyc', '.pyo')))
        for p in files:
            if not within(root if root.is_dir() else root.parent, p):
                raise ValueError('训练资源中的链接指向外部：' + str(p))
            relative = p.relative_to(root).as_posix() if root.is_dir() else p.name
            h.update(relative.encode('utf-8') + b'\0')
            h.update(digest(p).encode('ascii') + b'\0')
    return h.hexdigest()


def training_fingerprint(resources: Path) -> str:
    return tree_digest([
        resources / 'models' / 'Z-Image-Turbo',
        resources / 'models' / 'adapter' / 'zimage_turbo_training_adapter_v2.safetensors',
        resources / 'ai-toolkit' / 'run.py',
        resources / 'ai-toolkit' / 'jobs',
        resources / 'ai-toolkit' / 'toolkit',
        resources / 'ai-toolkit' / 'extensions',
        resources / 'ai-toolkit' / 'extensions_built_in',
    ])


def validate_snapshot(dataset: Path, snapshot_rel: str) -> str:
    dataset = dataset.resolve()
    snapshot = dataset / snapshot_rel
    if not within(dataset, snapshot) or snapshot.name != 'input' or not snapshot.is_dir():
        raise ValueError('训练快照不存在或不属于数据集')
    manifest = snapshot.parent / 'snapshot.json'
    obj = json.loads(manifest.read_text(encoding='utf-8'))
    for item in obj['files']:
        p = snapshot / item['source']
        if not within(snapshot, p) or not p.is_file() or digest(p) != item['sha256']:
            raise ValueError('训练快照文件缺失或已改变：' + item['source'])
    return digest(manifest)


def capture(dataset: Path, job_id: str, step: int, weights: Path,
            save_optimizer, save_scheduler, resource_fingerprint: str, snapshot_rel: str,
            runtime: dict, config_fingerprint: str) -> Path:
    dataset = dataset.resolve()
    if not job_id.isalnum() or not isinstance(step, int) or step <= 0:
        raise ValueError('断点编号无效')
    if not within(dataset, weights) or not weights.is_file():
        raise ValueError('断点权重不属于当前数据集')
    snapshot_hash = validate_snapshot(dataset, snapshot_rel)
    parent = dataset / '.project' / 'jobs' / job_id / 'checkpoints'
    if not within(dataset, parent):
        raise ValueError('断点目录不属于当前数据集')
    parent.mkdir(parents=True, exist_ok=True)
    final = parent / str(step).zfill(9)
    if final.exists():
        raise ValueError('断点已存在')
    temp = parent / ('.pending-' + uuid.uuid4().hex)
    temp.mkdir()
    try:
        weight_out, optimizer, scheduler = temp / 'weights.safetensors', temp / 'optimizer.pt', temp / 'scheduler.pt'
        weight_hash = digest(weights)
        shutil.copyfile(weights, weight_out)
        if digest(weight_out) != weight_hash or digest(weights) != weight_hash:
            raise IOError('断点权重复制期间发生变化')
        save_optimizer(optimizer)
        if not optimizer.is_file() or optimizer.stat().st_size == 0:
            raise IOError('优化器状态未成功保存')
        save_scheduler(scheduler)
        if not scheduler.is_file() or scheduler.stat().st_size == 0:
            raise IOError('学习率调度状态未成功保存')
        metadata = {'version': 1, 'step': step, 'snapshot': snapshot_rel,
                    'snapshot_sha256': snapshot_hash, 'weights_sha256': weight_hash,
                    'optimizer_sha256': digest(optimizer), 'scheduler_sha256': digest(scheduler),
                    'resources_sha256': resource_fingerprint,
                    'runtime': runtime, 'config_sha256': config_fingerprint}
        atomic_json(temp / 'checkpoint.json', metadata)
        os.rename(temp, final)
        return final
    finally:
        if temp.exists():
            shutil.rmtree(temp)


def validate(dataset: Path, job_id: str, step: int, resources_hash: str,
             runtime: dict, config_fingerprint: str, *, compatible_configs=()) -> tuple[Path, dict]:
    dataset = dataset.resolve()
    if not job_id.isalnum() or not isinstance(step, int) or step <= 0:
        raise ValueError('断点编号无效')
    path = dataset / '.project' / 'jobs' / job_id / 'checkpoints' / str(step).zfill(9)
    if not within(dataset, path):
        raise ValueError('断点路径无效')
    meta = json.loads((path / 'checkpoint.json').read_text(encoding='utf-8'))
    if meta.get('version') != 1 or meta.get('step') != step:
        raise ValueError('断点记录不完整')
    if meta.get('resources_sha256') != resources_hash or meta.get('runtime') != runtime:
        raise ValueError('模型、训练器或运行环境与断点不一致')
    if meta.get('config_sha256') not in (config_fingerprint, *compatible_configs):
        raise ValueError('训练参数或程序版本与断点不一致')
    if validate_snapshot(dataset, meta['snapshot']) != meta['snapshot_sha256']:
        raise ValueError('训练快照与断点不一致')
    for name, key in [('weights.safetensors', 'weights_sha256'), ('optimizer.pt', 'optimizer_sha256'),
                      ('scheduler.pt', 'scheduler_sha256')]:
        if not (path / name).is_file() or digest(path / name) != meta.get(key):
            raise ValueError('断点文件缺失或损坏：' + name)
    return path, meta


def checkpoint_steps(dataset, job_id):
    from data_policy import assert_writable
    folder = Path(dataset) / '.project/jobs' / job_id / 'checkpoints'
    assert_writable(dataset, folder)
    if not folder.is_dir():
        return []
    return sorted(
        (int(path.name) for path in folder.iterdir()
         if path.name.isascii() and path.name.isdigit() and len(path.name) == 9
         and path.is_dir() and not path.is_symlink() and (path / 'checkpoint.json').is_file()),
        reverse=True,
    )


def checkpoint_path(dataset, job_id, step):
    return Path(dataset) / '.project/jobs' / job_id / 'checkpoints' / f'{step:09d}'


def remove_owned_tree(dataset, path):
    from data_policy import assert_writable
    root = Path(dataset).resolve() / '.project/jobs'
    if path == root or not within(root, path):
        raise ValueError('清理目标超出 .project/jobs')
    assert_writable(dataset, path)
    if path.is_dir():
        shutil.rmtree(path)


def prune_after_capture(dataset, job_id, step):
    """A new complete pair has already been published when this is called."""
    from data_policy import no_links
    queue = Path(dataset) / '.project/logs/gui_queue.json'
    no_links(dataset, queue)
    jobs = json.loads(queue.read_text(encoding='utf-8-sig')) if queue.is_file() else []
    protected = {(j['resume_from']['job'], int(j['resume_from']['step'])) for j in jobs
                 if j.get('status') in ('queued', 'running') and j.get('resume_from')}
    for previous in checkpoint_steps(dataset, job_id):
        if previous < step and (job_id, previous) not in protected:
            remove_owned_tree(dataset, checkpoint_path(dataset, job_id, previous))


def cleanup(dataset, jobs, apply=False, only_job=None):
    """Remove redundant resume material, preserving snapshots shared by resumes."""
    import re
    from data_policy import assert_writable, no_links

    dataset = Path(dataset).resolve()
    root = dataset / '.project/jobs'
    assert_writable(dataset, root)
    if not root.is_dir():
        return {'checkpoints': 0, 'snapshots': 0, 'bytes': 0}
    records = {job['id']: job for job in jobs}
    protected_pairs = set()
    protected_snapshots = set()
    for job in jobs:
        if job['status'] not in ('queued', 'running'):
            continue
        resume = job.get('resume_from')
        if resume:
            protected_pairs.add((resume['job'], int(resume['step'])))
        if job.get('snapshot'):
            protected_snapshots.add((dataset / job['snapshot']).resolve())

    candidates = []
    pairs_to_remove = []
    for folder in root.iterdir():
        if not folder.is_dir() or folder.is_symlink() or not re.fullmatch(r'j[0-9]+', folder.name):
            continue
        ident = folder.name
        no_links(dataset, folder)
        record = records.get(ident, {})
        status = record.get('status')
        can_clean = (only_job is None or ident == only_job) and status not in ('queued', 'running')
        if can_clean and status in ('done', 'failed', 'stopped') and (folder / 'snapshot.json').is_file():
            candidates.append(folder / 'input')
            pair_dir = folder / 'checkpoints'
            no_links(dataset, pair_dir)
            if pair_dir.is_dir():
                pairs_to_remove.extend(
                    path for path in pair_dir.iterdir()
                    if re.fullmatch(r'\.pending-[0-9a-f]{32}', path.name) and path.is_dir() and not path.is_symlink()
                )

        steps = checkpoint_steps(dataset, ident)
        latest = None
        limit = int(record.get('steps') or 0)
        if can_clean and status != 'done':
            for step in steps:
                if limit and step >= limit:
                    continue
                path = checkpoint_path(dataset, ident, step)
                try:
                    meta = json.loads((path / 'checkpoint.json').read_text(encoding='utf-8'))
                    validate(dataset, ident, step, meta['resources_sha256'], meta['runtime'], meta['config_sha256'])
                except (OSError, ValueError, KeyError, TypeError):
                    continue
                latest = step
                break
        if status in ('failed', 'stopped') and latest is None:
            protected_snapshots.add((folder / 'input').resolve())
            if record.get('snapshot'):
                protected_snapshots.add((dataset / record['snapshot']).resolve())
        for step in steps:
            path = checkpoint_path(dataset, ident, step)
            obsolete = status == 'done' or (latest is not None and step != latest)
            if can_clean and obsolete and (ident, step) not in protected_pairs:
                pairs_to_remove.append(path)
                continue
            try:
                meta = json.loads((path / 'checkpoint.json').read_text(encoding='utf-8'))
                protected_snapshots.add((dataset / meta['snapshot']).resolve())
            except (OSError, ValueError, KeyError, TypeError):
                # A broken manifest cannot establish that its own input is disposable.
                protected_snapshots.add((folder / 'input').resolve())

    snapshots = [path for path in candidates if path.is_dir() and path.resolve() not in protected_snapshots]
    targets = pairs_to_remove + snapshots
    size = 0
    for path in targets:
        no_links(dataset, path)
        if not apply:
            size += sum(file.stat().st_size for file in path.rglob('*') if file.is_file() and not file.is_symlink())
    if apply:
        for path in targets:
            remove_owned_tree(dataset, path)
    return {'checkpoints': len(pairs_to_remove), 'snapshots': len(snapshots), 'bytes': size}
