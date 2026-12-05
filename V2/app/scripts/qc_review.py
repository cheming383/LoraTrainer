"""Report-scoped reversible QC visibility. Original image files stay read-only."""
from pathlib import Path

import caption_pipeline as cp
import data_policy as policy
import dataset_store as ds
import qc_live


def report_key(dataset, report):
    root = Path(dataset).resolve()
    report = Path(report).absolute()
    policy.no_links(root, report)
    if not report.name.endswith('_photo_report.json'):
        raise ValueError('请选择体检报告')
    return report.relative_to(root).as_posix()


def hidden(dataset, report):
    key = report_key(dataset, report)
    file = Path(dataset) / '.project/qc_hidden.json'
    policy.no_links(dataset, file)
    doc = cp.read_json(file, {})
    if not isinstance(doc, dict) or not isinstance(doc.get(key, []), list):
        raise ValueError('选片隐藏记录损坏')
    return doc.get(key, [])


def update(dataset, report, names, hide):
    root = Path(dataset).resolve()
    key = report_key(root, report)
    if (not isinstance(names, list) or not names or not all(isinstance(n, str) and n
            and Path(n).name == n and n not in ('.', '..') and '\\' not in n for n in names)):
        raise ValueError('选片文件名无效')
    if type(hide) is not bool:
        raise ValueError('隐藏操作无效')
    report = root / key
    known = set()
    if report.is_file():
        known.update(row['file'] for row in cp.read_json(report).get('items', []) if isinstance(row, dict) and 'file' in row)
    else:
        progress = report.with_name(report.name.replace('_photo_report.json', '_photo_progress.jsonl'))
        policy.no_links(root, progress)
        cursor = 0
        while progress.is_file():
            page = qc_live.read_progress(progress, cursor)
            known.update(row['file'] for row in page['items'])
            if page['eof'] or page['cursor'] == cursor:
                break
            cursor = page['cursor']
    if set(names) - known:
        raise ValueError('选片报告已变化，请重新加载')
    folder = root / '.project'
    file = folder / 'qc_hidden.json'
    policy.assert_writable(root, file)
    with cp.folder_lock(folder):
        current = set(hidden(root, report))
        current = current | set(names) if hide else current - set(names)
        doc = cp.read_json(file, {})
        doc[key] = sorted(current)
        ds.atomic_json(file, doc)
    return {'hidden': sorted(current)}
