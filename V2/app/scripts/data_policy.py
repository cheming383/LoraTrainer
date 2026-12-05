"""Read-only sources and append-only originals. Shared by UI and workers."""
import json
import os
from pathlib import Path

RAW_DIRS = {'待截图', 'originals'}
_known_sources = set()


def inside(root, path):
    try:
        Path(path).resolve().relative_to(Path(root).resolve())
        return True
    except (ValueError, OSError):
        return False


def no_links(root, path):
    root, path = Path(root).absolute(), Path(path).absolute()
    try:
        parts = path.relative_to(root).parts
    except ValueError:
        raise ValueError('写入路径不属于数据集')
    current = root
    for part in ('',) + parts:
        if part:
            current /= part
        if current.is_symlink() or (hasattr(current, 'is_junction') and current.is_junction()):
            raise ValueError('写入路径包含链接或目录联接：' + str(current))
        if current.exists() and os.name == 'nt':
            if getattr(current.lstat(), 'st_file_attributes', 0) & 0x400:
                raise ValueError('写入路径包含重解析点：' + str(current))


def sources(dataset):
    p = Path(dataset) / '.project' / 'source_roots.json'
    no_links(dataset, p)
    if not p.exists():
        return []
    data = json.loads(p.read_text(encoding='utf-8'))
    if not isinstance(data, list) or not all(isinstance(x, str) for x in data):
        raise ValueError('源目录保护记录损坏')
    result = [Path(x).resolve() for x in data]
    _known_sources.update(result)
    return result


def assert_not_source(path, allow_raw_append=False):
    if not allow_raw_append and any(part.casefold() in RAW_DIRS for part in Path(path).parts):
        raise ValueError('原片目录只允许追加导入，不能用作工作区或其他写入位置')
    if any(inside(source, path) for source in _known_sources):
        raise ValueError('此位置属于已登记的只读源目录，不能用作工作区或写入位置')


def assert_writable(dataset, path, allow_raw_append=False):
    dataset, path = Path(dataset).resolve(), Path(path).absolute()
    # Normalize OS aliases such as macOS /var -> /private/var only above
    # the dataset boundary; retain and reject links inside that boundary.
    for ancestor in (path,) + tuple(path.parents):
        if ancestor.resolve() == dataset:
            path = dataset / path.relative_to(ancestor)
            break
    no_links(dataset, path)
    if not inside(dataset, path):
        raise ValueError('写入路径不属于数据集')
    path = path.resolve()
    rel = path.relative_to(dataset)
    if rel.parts and rel.parts[0].casefold() in RAW_DIRS and not allow_raw_append:
        raise ValueError('待截图和原片目录只允许追加导入，禁止删除、覆盖或修改')
    for source in sources(dataset):
        if inside(source, path):
            raise ValueError('源目录永久只读，禁止写入：' + str(path))
    assert_not_source(path, allow_raw_append=allow_raw_append)
    return path


def protect_source(dataset, source):
    import dataset_store as store
    dataset, source = Path(dataset).resolve(), Path(source).resolve()
    if not source.is_dir():
        raise ValueError('源目录不存在')
    if any(inside(dataset / raw, source) for raw in RAW_DIRS):
        return
    if inside(source, dataset) or inside(dataset, source):
        raise ValueError('外部源目录不能与数据集重叠；请另选工作区或使用待截图目录')
    roots = sources(dataset)
    if source not in roots:
        roots.append(source)
        store.atomic_json(dataset / '.project' / 'source_roots.json', [str(p) for p in roots])
    _known_sources.add(source)


def guard_environment_write(path):
    assert_not_source(Path(path).absolute())
    dataset = os.environ.get('ZLORA_DATASET', '')
    if dataset:
        assert_writable(dataset, path)
    elif any(p in RAW_DIRS for p in Path(path).parts):
        raise ValueError('原片目录只读，不能写入标注或缓存')
