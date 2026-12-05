"""Portable dataset helpers. All mutable state belongs to the dataset itself."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import uuid
import data_policy as policy
from datetime import datetime, timezone
from pathlib import Path


def within(root: Path, path: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except (ValueError, OSError):
        return False


def dataset_path(workspace: Path, name: str) -> Path:
    if not name or name in ('.', '..') or any(c in name for c in '/\\:*?"<>|'):
        raise ValueError('数据集名称无效')
    root = workspace.resolve()
    if not root.is_dir():
        raise ValueError('工作区不存在')
    result = root / name
    if not within(root, result):
        raise ValueError('数据集不能指向工作区之外')
    return result


def atomic_json(path: Path, data: object) -> None:
    policy.guard_environment_write(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name('.' + path.name + '.' + uuid.uuid4().hex + '.tmp')
    try:
        with tmp.open('x', encoding='utf-8', newline='\n') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
            f.write('\n')
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def metadata(dataset: Path) -> dict:
    """Create a dataset identity only once; never put it in the workspace root."""
    if not dataset.is_dir():
        raise ValueError('数据集不存在')
    path = dataset / '.project' / 'dataset.json'
    if not within(dataset, path):
        raise ValueError('数据集管理目录不能指向数据集外部')
    if path.exists():
        result = json.loads(path.read_text(encoding='utf-8'))
        if result.get('version') != 1 or not result.get('id'):
            raise ValueError('数据集标识损坏或版本不支持')
        return result
    result = {'version': 1, 'id': str(uuid.uuid4()),
              'created_utc': datetime.now(timezone.utc).isoformat()}
    atomic_json(path, result)
    return result


def resolve_original(dataset: Path, report: dict, filename: str) -> Path:
    """Resolve legacy reports without trusting absolute paths from another machine."""
    if not filename or Path(filename).name != filename or '\\' in filename:
        raise ValueError('原图文件名无效')
    dataset = dataset.resolve()
    candidates = []
    src = report.get('src_rel')
    if isinstance(src, str) and src and not Path(src).is_absolute():
        candidates.append(dataset / src / filename)
    # Old datasets use 待截图 even if report.src points to a drive on another machine.
    candidates.extend([dataset / '待截图' / filename, dataset / 'originals' / filename])
    matches = []
    for path in candidates:
        if within(dataset, path) and path.is_file() and path.resolve() not in matches:
            matches.append(path.resolve())
    if len(matches) > 1:
        raise ValueError('找到多份同名原图，请先检查数据集')
    if not matches:
        raise ValueError('数据集内缺少原图：' + filename)
    return matches[0]


def imported_original_map(dataset: Path, source_root=None) -> dict[str, str]:
    """Return only unambiguous mappings; missing or duplicate sources are not guessed."""
    directory = dataset / '待截图'
    candidates = {}
    mapping = dataset / '.project' / 'imports.json'
    if mapping.is_file():
        records = json.loads(mapping.read_text(encoding='utf-8'))
        if not isinstance(records, list):
            raise ValueError('原图导入记录损坏')
        for record in records:
            if isinstance(record, dict) and (source_root is None or str(record.get('source_root', '')).replace('\\', '/').rstrip('/') == str(source_root).replace('\\', '/').rstrip('/')):
                candidates.setdefault(record.get('source_name', ''), []).append(record.get('name', ''))
    legacy = dataset / '_src_map.txt'
    if legacy.is_file() and source_root is None:
        for line in legacy.read_text(encoding='utf-8-sig').splitlines():
            if ' | ' in line:
                new, old = line.split(' | ', 1)
                candidates.setdefault(old.strip(), []).append(new.strip())
    result = {}
    for source, names in candidates.items():
        paths = set()
        for name in names:
            if isinstance(name, str) and name and Path(name).name == name and '\\' not in name:
                path = directory / name
                if within(dataset, path) and path.is_file():
                    paths.add(str(path.resolve()))
        if source and len(paths) == 1:
            result[source] = next(iter(paths))
    return result


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def import_originals(dataset: Path, sources: list[Path]) -> dict:
    """Append originals, preserving format, never replacing existing files."""
    dataset = dataset.resolve()
    if not dataset.is_dir():
        raise ValueError('数据集不存在')
    for source in sources:
        policy.protect_source(dataset, Path(source).resolve().parent)
    directory = dataset / '待截图'
    if not within(dataset, directory):
        raise ValueError('原图目录不能指向数据集外部')
    policy.assert_writable(dataset, directory, allow_raw_append=True)
    directory.mkdir(exist_ok=True)
    existing = [p for p in directory.iterdir() if p.is_file()]
    mapping = dataset / '.project' / 'imports.json'
    if not within(dataset, mapping):
        raise ValueError('数据集管理目录不能指向数据集外部')
    if mapping.exists():
        history = json.loads(mapping.read_text(encoding='utf-8'))
        if not isinstance(history, list):
            raise ValueError('原图导入记录损坏')
    else:
        history = []
    by_hash = {}
    for p in sorted(existing):
        by_hash.setdefault(digest(p), p.name)
    hashes = set(by_hash)
    numbers = [int(p.stem) for p in existing if p.stem.isdigit()]
    next_id = max(numbers, default=0) + 1
    added, skipped = [], []
    for source in sources:
        source = source.resolve()
        if not source.is_file() or source.suffix.lower() not in ('.jpg', '.jpeg', '.png', '.webp'):
            raise ValueError('不支持的原图：' + str(source))
        fingerprint = digest(source)
        if fingerprint in hashes:
            skipped.append(source.name)
            alias = {'name': by_hash[fingerprint], 'source_name': source.name,
                     'source_root': str(source.parent), 'sha256': fingerprint}
            if not any(x.get('name') == alias['name'] and x.get('source_name') == alias['source_name']
                       and x.get('source_root') == alias['source_root'] for x in history):
                history.append(alias)
                atomic_json(mapping, history)
            continue
        while any(p.stem == str(next_id).zfill(3) for p in directory.iterdir()):
            next_id += 1
        target = directory / (str(next_id).zfill(3) + source.suffix.lower())
        policy.assert_writable(dataset, target, allow_raw_append=True)
        created = False
        try:
            with source.open('rb') as src, target.open('xb') as dst:
                created = True
                shutil.copyfileobj(src, dst, 1024 * 1024)
            if digest(target) != fingerprint:
                raise IOError('原图复制校验失败：' + source.name)
        except Exception:
            if created:
                target.unlink(missing_ok=True)
            raise
        hashes.add(fingerprint)
        by_hash[fingerprint] = target.name
        item = {'name': target.name, 'source_name': source.name,
                'source_root': str(source.parent), 'sha256': fingerprint}
        history.append(item)
        atomic_json(mapping, history)
        added.append(item)
        next_id += 1
    return {'added': added, 'duplicates': skipped}


def mark_image_changed(dataset: Path, image: Path) -> None:
    if not within(dataset, image):
        raise ValueError('图片不属于当前数据集')
    path = dataset / '.project' / 'needs_review.json'
    if not within(dataset, path):
        raise ValueError('数据集管理目录不能指向数据集外部')
    try:
        doc = json.loads(path.read_text(encoding='utf-8'))
    except FileNotFoundError:
        doc = {'version': 1, 'images': {}}
    rel = image.resolve().relative_to(dataset.resolve()).as_posix()
    doc['images'][rel] = {'reason': '图片已修改，标注与确认需要复核',
                          'changed_utc': datetime.now(timezone.utc).isoformat()}
    atomic_json(path, doc)
    confirmation = image.parent / '_caption_confirm.json'
    if confirmation.is_file():
        captions = json.loads(confirmation.read_text(encoding='utf-8'))
        if not isinstance(captions, dict):
            raise ValueError('标注确认记录损坏')
        if image.name in captions:
            captions.pop(image.name)
            atomic_json(confirmation, captions)


def clear_image_review(dataset: Path, image: Path) -> None:
    if not within(dataset, image):
        raise ValueError('图片不属于当前数据集')
    path = dataset / '.project' / 'needs_review.json'
    if not path.exists():
        return
    doc = json.loads(path.read_text(encoding='utf-8'))
    rel = image.resolve().relative_to(dataset.resolve()).as_posix()
    if rel in doc.get('images', {}):
        del doc['images'][rel]
        atomic_json(path, doc)


def pending_reviews(dataset: Path, folder: Path) -> list[str]:
    if not within(dataset, folder):
        raise ValueError('目录不属于当前数据集')
    path = dataset / '.project' / 'needs_review.json'
    if not path.exists():
        return []
    doc = json.loads(path.read_text(encoding='utf-8'))
    return [name for name in doc.get('images', {})
            if within(folder, dataset / name)]


def create_training_snapshot(dataset: Path, job_id: str, folders: list[str], allow_unconfirmed=False) -> Path:
    """Freeze images and paired captions under the dataset before starting training."""
    dataset = dataset.resolve()
    if not job_id or not job_id.isalnum():
        raise ValueError('任务编号无效')
    job = dataset / '.project' / 'jobs' / job_id
    if not within(dataset, job):
        raise ValueError('任务目录不能指向数据集外')
    job.mkdir(parents=True, exist_ok=False)
    target = job / 'input'
    target.mkdir()
    entries = []
    image_lists = {}
    for folder_name in folders:
        if not folder_name or folder_name in ('.', '..') or '/' in folder_name or '\\' in folder_name:
            raise ValueError('训练目录名无效')
        folder = dataset / folder_name
        if not folder.is_dir() or not within(dataset, folder):
            raise ValueError('训练目录不存在或指向数据集外：' + folder_name)
        pending = pending_reviews(dataset, folder)
        if pending and not allow_unconfirmed:
            raise ValueError('图片修改后尚未确认标注：' + ', '.join(pending[:5]))
        dest = target / folder_name
        dest.mkdir()
        images = sorted(p for p in folder.iterdir() if p.is_file()
                        and p.suffix.lower() in ('.jpg', '.jpeg', '.png', '.webp'))
        if not images:
            raise ValueError('训练目录没有图片：' + folder_name)
        image_lists[folder_name] = [image.name for image in images]
        for image in images:
            caption = image.with_suffix('.txt')
            if not caption.is_file() or not caption.read_text(encoding='utf-8-sig').strip():
                raise ValueError('图片缺少逐图标注：' + image.name)
            for source in (image, caption):
                if not within(dataset, source):
                    raise ValueError('训练文件指向数据集外：' + source.name)
                before = digest(source)
                out = dest / source.name
                shutil.copy2(source, out)
                if digest(out) != before or digest(source) != before:
                    raise IOError('制作快照时源文件发生变化：' + source.name)
                entries.append({'source': source.relative_to(dataset).as_posix(), 'sha256': before})
    for entry in entries:
        source = dataset / entry['source']
        if not source.is_file() or digest(source) != entry['sha256']:
            raise IOError('制作快照期间源数据发生变化：' + entry['source'])
    for folder_name, expected in image_lists.items():
        current = sorted(p.name for p in (dataset / folder_name).iterdir() if p.is_file()
                         and p.suffix.lower() in ('.jpg', '.jpeg', '.png', '.webp'))
        if current != expected:
            raise IOError('制作快照期间图片列表发生变化：' + folder_name)
    atomic_json(job / 'snapshot.json', {'version': 1, 'files': entries})
    return target
