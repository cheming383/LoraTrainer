"""Small per-user, per-install preferences; never written into source/workspace/resources."""
import hashlib
import json
import os
import tempfile
from pathlib import Path


def settings_path(app_root):
    base = Path(os.environ.get('LOCALAPPDATA') or (Path.home() / '.config'))
    ident = hashlib.sha256(str(Path(app_root).resolve()).encode('utf-8')).hexdigest()[:16]
    return base / 'LoraTrainer' / (ident + '.json')


def load(app_root):
    try:
        value = json.loads(settings_path(app_root).read_text(encoding='utf-8'))
        return value if isinstance(value, dict) else {}
    except (OSError, ValueError):
        return {}


def save_workspace(app_root, workspace):
    path = settings_path(app_root)
    value = load(app_root)
    value['workspace'] = str(workspace)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=path.stem, suffix='.tmp', dir=path.parent)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as stream:
            json.dump(value, stream, ensure_ascii=False)
        os.replace(name, path)
    finally:
        if os.path.exists(name): os.unlink(name)
