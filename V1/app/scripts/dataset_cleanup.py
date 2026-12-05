"""Explicit, previewed physical deletion of derived images and their sidecars.
Originals and historical training inputs are never part of this operation.
"""
import json
import re
import uuid
from pathlib import Path

import caption_pipeline as cp
import data_policy as policy
import dataset_store as store

RESERVED = policy.RAW_DIRS | {'training', 'output', 'resources', 'app', 'dev'}


def image_path(dataset, name):
    if not isinstance(name, str) or '\\' in name:
        raise ValueError('成品图片路径无效')
    rel = Path(name)
    if rel.is_absolute() or len(rel.parts) != 2 or any(p in ('', '.', '..') or p.startswith(('.', '_')) for p in rel.parts):
        raise ValueError('只能删除当前数据集成品子目录中的图片')
    if rel.parts[0] in RESERVED or rel.suffix.lower() not in cp.IMAGE_EXTS:
        raise ValueError('原片、训练历史和程序文件不允许通过图片删除操作修改')
    p = policy.assert_writable(dataset, Path(dataset) / rel)
    if not p.is_file():
        raise ValueError('成品图片不存在，请刷新：' + name)
    return p


def _read(path, default):
    return cp.read_json(path, default)


def preview(dataset, names, all_derived=False):
    dataset = Path(dataset).resolve()
    if not isinstance(names, list) or not names or len(names) > 20000:
        raise ValueError('请选择需要删除的成品图片')
    selected = {image_path(dataset, name) for name in names}
    all_images = [p for folder in dataset.iterdir() if folder.is_dir()
                  and not folder.name.startswith(('.', '_')) and folder.name not in RESERVED
                  for p in cp.images(folder)]
    if all_derived:
        stems = {re.sub(r'_(crop|face)$', '', p.stem) for p in selected if re.search(r'_(crop|face)$', p.stem)}
        selected.update(p for p in all_images if re.search(r'_(crop|face)$', p.stem) and re.sub(r'_(crop|face)$', '', p.stem) in stems)
        for p in selected:
            image_path(dataset, p.relative_to(dataset).as_posix())
    # Different image extensions sharing a stem also share captions; do not guess.
    for p in selected:
        if any(q.parent == p.parent and q.stem == p.stem and q not in selected for q in all_images):
            raise ValueError('存在同名不同扩展名图片，请一起选择后删除：' + p.stem)
    files, updates, old_hashes = set(), {}, {}
    def add(p):
        if p.exists():
            policy.assert_writable(dataset, p)
            if not p.is_file():
                raise ValueError('关联文件类型异常：' + str(p))
            files.add(p)
    def update(p, obj):
        policy.assert_writable(dataset, p)
        updates[p.relative_to(dataset).as_posix()] = obj
        old_hashes[p.relative_to(dataset).as_posix()] = cp.file_hash(p)
    def prune_backup_metadata(directory, image):
        for filename in ('_caption_confirm.json', '_caption_exports.json', '_aireview.json'):
            path = directory / filename
            if not path.exists():
                continue
            key = path.relative_to(dataset).as_posix()
            doc = updates.get(key, _read(path, {}))
            if not isinstance(doc, dict):
                raise ValueError('备份中的关联记录损坏：' + str(path))
            target = doc.get('detail', {}) if filename == '_aireview.json' else doc
            if not isinstance(target, dict):
                raise ValueError('备份中的关联记录损坏：' + str(path))
            for name in (image.name, image.stem + '.txt'):
                target.pop(name, None)
            update(path, doc)
    removed = {p.relative_to(dataset).as_posix() for p in selected}
    deleted_path = dataset / '.project' / 'deleted_images.json'
    deleted = _read(deleted_path, {})
    if not isinstance(deleted, dict):
        raise ValueError('删除状态记录损坏')
    for p in selected:
        add(p)
        for suffix in ('.txt', '.vlm.json'):
            add(p.with_suffix(suffix))
        deleted[p.relative_to(dataset).as_posix()] = {'reason': 'user_deleted'}
        raw = p.parent / '_vlm_raw'
        if raw.is_dir():
            for attempt in raw.glob(p.stem + '.attempt*.txt'):
                if re.fullmatch(re.escape(p.stem) + r'\.attempt\d+\.txt', attempt.name):
                    add(attempt)
        for backup_name in ('_review_backup', '_caption_orig_backup'):
            backup = p.parent / backup_name
            if backup.is_dir():
                policy.no_links(dataset, backup)
                for snapshot in backup.iterdir():
                    if snapshot.is_dir():
                        prune_backup_metadata(snapshot, p)
                for candidate in backup.rglob('*'):
                    if candidate.name in (p.name, p.stem + '.txt', p.stem + '.vlm.json'):
                        add(candidate)
    update(deleted_path, deleted)
    # Dataset crop backups retain the content folder, so ownership stays exact.
    for p in selected:
        for container in ('_review_backup', '_caption_orig_backup'):
            backup_root = dataset / container
            if not backup_root.is_dir():
                continue
            policy.no_links(dataset, backup_root)
            for snapshot in backup_root.iterdir():
                if not snapshot.is_dir():
                    continue
                relative = p.relative_to(dataset)
                for name in (p.name, p.stem + '.txt', p.stem + '.vlm.json'):
                    add(snapshot / relative.parent / name)
                prune_backup_metadata(snapshot / relative.parent, p)
                transaction = snapshot / 'transaction.json'
                if transaction.exists():
                    key = transaction.relative_to(dataset).as_posix()
                    doc = updates.get(key, _read(transaction, {}))
                    if not isinstance(doc.get('files'), dict):
                        raise ValueError('备份事务记录损坏')
                    for name in (p.name, p.stem + '.txt', p.stem + '.vlm.json'):
                        doc['files'].pop((relative.parent / name).as_posix(), None)
                    update(transaction, doc)
        backup = dataset / '_crop_backup'
        if backup.is_dir():
            policy.no_links(dataset, backup)
            for snapshot in backup.iterdir():
                add(snapshot / p.relative_to(dataset))
        # Old trash lacks folder identity. Purge only unambiguous names.
        if not any(q.stem == p.stem and q not in selected for q in all_images):
            for trash in dataset.glob('_trash_*'):
                if trash.is_dir():
                    for name in (p.name, p.stem + '.txt', p.stem + '.vlm.json'):
                        add(trash / name)
    for folder in {p.parent for p in selected}:
        chosen = {p.name for p in selected if p.parent == folder}
        stems = {Path(n).stem for n in chosen}
        for filename in ('_caption_confirm.json', '_caption_exports.json', '_aireview.json'):
            path = folder / filename
            if not path.exists():
                continue
            doc = _read(path, {})
            if not isinstance(doc, dict):
                raise ValueError('关联记录损坏：' + str(path))
            target = doc.get('detail', {}) if filename == '_aireview.json' else doc
            if not isinstance(target, dict):
                raise ValueError('关联记录损坏：' + str(path))
            for key in list(target):
                if key in chosen or key in {stem + '.txt' for stem in stems}:
                    target.pop(key)
            update(path, doc)
        path = folder / '_caption_failures.json'
        if path.exists():
            failures = _read(path, [])
            if not isinstance(failures, list):
                raise ValueError('打标失败记录损坏')
            update(path, [x for x in failures if Path(x.get('image', '')).name not in chosen])
    pending_path = dataset / '.project' / 'needs_review.json'
    if pending_path.exists():
        pending = _read(pending_path, {})
        if not isinstance(pending.get('images'), dict):
            raise ValueError('复核记录损坏')
        for rel in removed:
            pending['images'].pop(rel, None)
        update(pending_path, pending)
    confirm = dataset / '_crop_confirm.json'
    if confirm.exists():
        doc = _read(confirm, {})
        if not isinstance(doc, dict):
            raise ValueError('截图确认记录损坏')
        for p in selected:
            doc.pop(re.sub(r'_(crop|face)$', '', p.stem), None)
        update(confirm, doc)
    # Latent/text caches are kept within the frozen historical training inputs.
    # Preserve those immutable jobs so checkpoint hashes remain meaningful.
    history = []
    for manifest in (dataset / '.project' / 'jobs').glob('*/snapshot.json'):
        policy.no_links(dataset, manifest)
        info = _read(manifest, {})
        if any(x.get('source') in removed for x in info.get('files', [])):
            history.append(manifest.parent.name)
    file_records = {p.relative_to(dataset).as_posix(): store.digest(p) for p in sorted(files)}
    payload = {'images': sorted(removed), 'files': file_records, 'updates': updates,
               'old_metadata': old_hashes, 'historical_jobs': sorted(history)}
    return dict(payload, token=cp.digest(payload), image_count=len(selected), file_count=len(files),
                note='物理删除当前成品及关联标注；源目录和待截图保留。历史训练快照不改变。')


def _finish(dataset, journal):
    doc = _read(journal, {})
    if doc.get('status') == 'complete':
        return doc
    # Revalidate every stored relative path before touching the filesystem.
    for rel in list(doc['updates']) + list(doc['files']):
        if Path(rel).is_absolute() or '..' in Path(rel).parts or '\\' in rel:
            raise ValueError('删除事务路径无效')
        policy.assert_writable(dataset, dataset / rel)
    for rel, expected in doc['files'].items():
        p = dataset / rel
        if p.exists() and store.digest(p) != expected:
            raise ValueError('未完成删除中的文件已经改变，请保留现场：' + rel)
    for rel, updated in doc['updates'].items():
        store.atomic_json(dataset / rel, updated)
    for rel in doc['files']:
        p = dataset / rel
        if p.exists():
            p.unlink()
    doc = {'status': 'complete', 'images': doc['images'], 'deleted_files': len(doc['files'])}
    store.atomic_json(journal, doc)  # do not retain deleted captions in journal
    return doc


def recover(dataset):
    dataset = Path(dataset).resolve()
    directory = dataset / '.project' / 'deletions'
    policy.no_links(dataset, directory)
    for journal in directory.glob('*.json'):
        policy.no_links(dataset, journal)
        if _read(journal, {}).get('status') == 'pending':
            _finish(dataset, journal)


def execute(dataset, names, token, all_derived=False):
    dataset = Path(dataset).resolve()
    recover(dataset)
    plan = preview(dataset, names, all_derived)
    if not token or plan['token'] != token:
        raise ValueError('删除预览已过期，请重新预览')
    doc = {key: plan[key] for key in ('images', 'files', 'updates')}
    doc['status'] = 'pending'
    journal = dataset / '.project' / 'deletions' / (uuid.uuid4().hex + '.json')
    policy.assert_writable(dataset, journal)
    store.atomic_json(journal, doc)
    try:
        result = _finish(dataset, journal)
    except Exception as exc:
        raise ValueError('删除未完全完成；请停止其他程序并重新打开数据集，程序将恢复删除：' + str(exc)) from exc
    return {'ok': True, 'deleted': len(plan['images']), 'deleted_files': result['deleted_files'],
            'historical_jobs': plan['historical_jobs']}
