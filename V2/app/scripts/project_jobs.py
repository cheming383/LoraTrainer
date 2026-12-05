"""Immutable group training inputs, independent of the UI and training engine."""
import shutil
import re
from pathlib import Path
import caption_pipeline as cp
import dataset_store as ds
import data_policy as policy


def snapshot(dataset, job):
    root = Path(dataset).resolve()
    base = root / '.project/jobs' / job['id']
    policy.assert_writable(root, base)
    created=not base.exists()
    if (base/'input').exists():
        raise ValueError('任务快照已存在，请创建新任务或使用断点恢复')
    target = base / 'input'
    target.mkdir(parents=True)
    records = []
    try:
        for item in job['v2_assets']:
            if not re.fullmatch(r'[A-Za-z0-9_-]+',str(item['group_id'])):raise ValueError('快照分组ID无效')
            source = root / item['source']
            policy.no_links(root, source)
            if not ds.within(root, source) or ds.digest(source) != item['image_sha256']:
                raise ValueError('排队后图片被删除或修改，请重新创建任务：' + item['source'])
            name = cp.digest(item['source'])[:20] + source.suffix.lower()
            rel = Path('g_' + item['group_id']) / name
            dest = target / rel
            policy.assert_writable(root,dest)
            dest.parent.mkdir(exist_ok=True)
            shutil.copyfile(source, dest)
            if ds.digest(dest) != item['image_sha256']:
                raise ValueError('复制期间图片发生变化：' + item['source'])
            text = dest.with_suffix('.txt')
            cp.atomic_text(text, item['caption'] + '\n')
            records.extend([{'source': rel.as_posix(), 'sha256': ds.digest(dest)},
                            {'source': rel.with_suffix('.txt').as_posix(), 'sha256': ds.digest(text)}])
        ds.atomic_json(base / 'snapshot.json', {'version': 1, 'files': records,
                       'groups': job['v2_project']['groups'], 'provenance': job['v2_assets']})
        return target
    except Exception:
        shutil.rmtree(base if created else target)
        raise
