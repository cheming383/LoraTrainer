"""Own each subprocess's temporary directory and clean it after process exit."""
import re
import shutil
import tempfile
from pathlib import Path

import data_policy as policy


def create_temp(job):
    root = Path(job['_dataset']).resolve()
    ident = str(job['id'])
    if not re.fullmatch(r'j[0-9]+|qc_[0-9]{8}_[0-9]{6}_[0-9a-f]{8}', ident):
        raise ValueError('任务临时目录编号无效')
    base = root / '.project' / ('qc' if job.get('kind') == 'qc' else 'jobs') / ident / 'tmp'
    policy.assert_writable(root, base)
    base.mkdir(parents=True, exist_ok=True)
    path = Path(tempfile.mkdtemp(prefix='process-', dir=base))
    job['_temp_rel'] = path.relative_to(root).as_posix()
    return path


def cleanup_temp(job):
    rel = job.get('_temp_rel')
    if not rel:
        return
    root = Path(job['_dataset']).resolve()
    parts = Path(rel).parts
    if (len(parts) != 5 or parts[0] != '.project' or parts[1] not in ('jobs', 'qc')
            or parts[2] != str(job['id']) or parts[3] != 'tmp' or not parts[4].startswith('process-')):
        raise ValueError('任务临时目录归属无效')
    path = policy.assert_writable(root, root / rel)
    # Reject links anywhere inside the owned temporary tree before removal.
    for child in path.rglob('*'):
        policy.no_links(root, child)
    if path.is_dir():
        shutil.rmtree(path)
    job.pop('_temp_rel', None)


def final_weight_exists(job):
    root = Path(job['_dataset']).resolve()
    output = Path(job.get('output_rel', ''))
    if not output.is_absolute():
        output = Path(job.get('_workspace', root.parent)) / output
    name = job.get('lora_name') or job.get('name', '')
    if not name or Path(name).name != name or '\\' in name:
        return False
    for suffix in ('', '_LoRA'):
        file = output / name / (name + suffix + '.safetensors')
        policy.assert_writable(root, file)
        if file.is_file() and file.stat().st_size:
            return True
    return False
