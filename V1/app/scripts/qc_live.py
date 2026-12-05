"""Read incremental CPU inspection results, preserving a complete-line cursor."""
import json
from pathlib import Path


def read_progress(path, offset=0, limit=100):
    path = Path(path)
    if not path.exists():
        return {'items': [], 'cursor': 0, 'total': 0, 'eof': True, 'initializing': True}
    if offset < 0 or offset > path.stat().st_size:
        raise ValueError('体检进度游标无效')
    with path.open('rb') as f:
        first = f.readline()
        header = json.loads(first) if first.endswith(b'\n') else {}
        f.seek(offset)
        items = []
        while len(items) < limit:
            position = f.tell()
            line = f.readline()
            if not line or not line.endswith(b'\n'):
                f.seek(position)
                break
            entry = json.loads(line)
            if entry.get('type') == 'item':
                items.append(entry['item'])
        cursor = f.tell()
    return {'items': items, 'cursor': cursor, 'total': header.get('total', 0),
            'eof': cursor >= path.stat().st_size, 'initializing': False}
