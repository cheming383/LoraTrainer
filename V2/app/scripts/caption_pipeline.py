"""Lossless caption assembly and reviewed batch export. Standard library only."""
import hashlib
import errno
import json
import os
import re
import shutil
import tempfile
import uuid
import data_policy as policy
from pathlib import Path
from contextlib import contextmanager
from datetime import datetime

FIELDS = ('pose', 'clothing', 'scene', 'light', 'gaze', 'expression')
IMAGE_EXTS = {'.jpg', '.jpeg', '.png', '.webp'}
ENUMS = {
    'looking_at_viewer': {'cn': '看着镜头', 'en': 'looking at the viewer'},
    'looking_away': {'cn': '看向别处', 'en': 'looking away'},
    'smiling': {'cn': '微笑', 'en': 'smiling'},
    'neutral': {'cn': '表情平静', 'en': 'neutral expression'},
    'eyes_closed': {'cn': '闭着眼睛', 'en': 'eyes closed'},
}


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                     separators=(',', ':')).encode('utf-8')).hexdigest()


def file_hash(path):
    p = Path(path)
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else None


def read_json(path, default=None):
    p = Path(path)
    return json.loads(p.read_text(encoding='utf-8-sig')) if p.is_file() else default


def atomic_text(path, text):
    p = Path(path)
    policy.guard_environment_write(p)
    fd, tmp = tempfile.mkstemp(prefix='.' + p.name, dir=str(p.parent))
    try:
        with os.fdopen(fd, 'w', encoding='utf-8', newline='\n') as f:
            f.write(text)
        os.replace(tmp, p)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def atomic_json(path, data):
    atomic_text(path, json.dumps(data, ensure_ascii=False, indent=2) + '\n')


@contextmanager
def folder_lock(folder):
    """Short OS lock, automatically released on exit/crash; file existence is inert."""
    p = Path(folder) / '_caption_write.lock'
    policy.guard_environment_write(p)
    with p.open('a+b') as stream:
        if os.fstat(stream.fileno()).st_size == 0:
            stream.write(b'\0'); stream.flush()
        stream.seek(0)
        try:
            if os.name == 'nt':
                import msvcrt
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            if exc.errno in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
                raise ValueError('同一目录正在保存，请稍后重试') from exc
            raise
        # Closing this handle releases the OS lock even after process termination.
        yield


def images(folder):
    return sorted(p for p in Path(folder).iterdir() if p.is_file()
                  and p.suffix.lower() in IMAGE_EXTS and not p.name.startswith('.'))


def image_folders(root):
    p = Path(root).resolve()
    if not p.is_dir():
        raise ValueError('目录不存在')
    if images(p):
        return [p]
    return [s for s in sorted(p.iterdir()) if s.is_dir() and not s.is_symlink()
            and not s.name.startswith(('_', '.')) and s.name != '待截图'
            and images(s)]


def face_folders(root):
    p = Path(root).resolve()
    found = [s for s in image_folders(p) if 'face' in s.name.lower()]
    if not found:
        raise ValueError('工作集中没有脸部图片目录（目录名应包含 face）')
    return found


def validate_generated(data):
    if not isinstance(data, dict):
        raise ValueError('输出不是 JSON 对象')
    for k in FIELDS:
        v = data.get(k)
        if not isinstance(v, dict) or set(v) != {'cn', 'en'}:
            raise ValueError(k + ' 必须是包含 cn/en 的对象')
        if not all(isinstance(v[lang], str) for lang in ('cn', 'en')):
            raise ValueError(k + ' 必须使用字符串')
        if bool(v['cn'].strip()) != bool(v['en'].strip()):
            raise ValueError(k + ' 的中英文必须同时填写或同时留空')
    if not data['pose']['cn'].strip():
        raise ValueError('缺少姿态/景别描述')
    return data


def field_text(value, lang, key, warnings):
    if value is None:
        warnings.append(key + ' 未描述，请结合图片检查')
        return ''
    if isinstance(value, dict):
        value = value.get(lang, '')
        if not isinstance(value, str):
            raise ValueError(key + ' 的语言字段不是字符串')
    elif isinstance(value, str):
        # Only exact, documented legacy enum values are rendered. No substrings.
        if value in ENUMS:
            return ENUMS[value][lang]
        warnings.append(key + ' 为旧版单语文本，已原样保留，请核对语言')
    else:
        raise ValueError(key + ' 类型错误')
    value = value.strip()
    if not value:
        warnings.append(key + ' 为空/不可见，请结合图片检查')
    return value


def compose(data, trigger, lang='cn', bind='on'):
    if not isinstance(data, dict):
        raise ValueError('标注不是 JSON 对象')
    if lang not in ('cn', 'en') or bind not in ('on', 'off'):
        raise ValueError('语言或绑定选项错误')
    trigger = trigger.strip()
    if not trigger or any(x in trigger for x in '\r\n,，'):
        raise ValueError('触发词不能为空或包含逗号、换行')
    parts, warnings = [], []
    for key in ('pose', 'gaze', 'expression', 'scene', 'light', 'clothing'):
        if key == 'clothing' and bind == 'on':
            continue
        value = field_text(data.get(key), lang, key, warnings)
        if key == 'pose' and not value:
            raise ValueError('缺少所选语言的姿态/景别描述，请编辑或重新打标')
        if value:
            parts.append(value)
    # Preserve all words, clauses and negation, including clothing interaction.
    return trigger + (' ' if lang == 'cn' else ', ') + ' '.join(parts), warnings


def preview(root, trigger, lang='cn', bind='on'):
    root = Path(root).resolve()
    folders = image_folders(root)
    if not folders:
        raise ValueError('没有图片')
    rows, errors, state = [], [], []
    for folder in folders:
        seen = set()
        override_path = folder / '_caption_exports.json'
        overrides = read_json(override_path, {})
        if not isinstance(overrides, dict):
            raise ValueError(str(override_path) + ' 损坏')
        state.append([str(override_path), file_hash(override_path)])
        for img in images(folder):
            jp, txt = img.with_suffix('.vlm.json'), img.with_suffix('.txt')
            rel = img.relative_to(root).as_posix()
            stat = img.stat()
            state.append([rel, stat.st_size, stat.st_mtime_ns, file_hash(jp), file_hash(txt)])
            if img.stem.lower() in seen:
                errors.append(rel + '：存在同名不同扩展名图片，caption 会冲突')
                continue
            seen.add(img.stem.lower())
            try:
                if not jp.is_file():
                    raise ValueError('尚未打标，请先自动打标')
                data = read_json(jp)
                cap, warnings = compose(data, trigger, lang, bind)
                old = txt.read_text(encoding='utf-8-sig').strip() if txt.is_file() else ''
                source = digest([file_hash(jp), lang, bind, trigger, stat.st_size, stat.st_mtime_ns])
                saved = overrides.get(img.name, {})
                if not isinstance(saved, dict):
                    raise ValueError('保存的审查记录格式错误')
                if saved.get('source') == source:
                    cap = saved.get('caption')
                    if not isinstance(cap, str) or not cap.strip():
                        raise ValueError('保存的最终文本为空或格式错误')
                if old and old != cap:
                    warnings.append('已有 txt 与候选不同；请在下方比较，手工修改可直接填回最终文本')
                rows.append({'id': rel, 'image': str(img), 'caption': cap, 'old': old,
                             'source': source, 'warnings': warnings,
                             'clothing_omitted': bind == 'on'})
            except (ValueError, OSError, TypeError) as exc:
                errors.append(rel + '：' + str(exc))
    token = digest([str(root), trigger, lang, bind, state])
    return {'root': str(root), 'trigger': trigger, 'lang': lang, 'bind': bind,
            'token': token, 'rows': rows, 'errors': errors, 'files': len(rows)}


def export_reviewed(root, trigger, lang, bind, token, edits):
    from contextlib import ExitStack
    root = Path(root).resolve()
    folders = image_folders(root)
    with ExitStack() as stack:
        for folder in folders:
            stack.enter_context(folder_lock(folder))
        plan = preview(root, trigger, lang, bind)
        if plan['errors']:
            raise ValueError('存在未打标或格式错误的图片，未写入任何 caption：' + '; '.join(plan['errors']))
        if token != plan['token']:
            raise ValueError('预览后图片/标注/已有 txt 已变化，请重新加载全量预览并审查')
        if not isinstance(edits, dict) or set(edits) != {r['id'] for r in plan['rows']}:
            raise ValueError('提交的图片清单不完整，请重新加载预览')
        for row in plan['rows']:
            cap = edits[row['id']]
            if not isinstance(cap, str) or not cap.strip():
                raise ValueError(row['id'] + '：最终 caption 不能为空')
            if not re.match(r'^' + re.escape(trigger) + r'(?=$|[\s,，。])', cap.strip()):
                raise ValueError(row['id'] + '：最终 caption 必须以正确触发词开头')
        backup = root / '_review_backup' / (datetime.now().strftime('%Y%m%d_%H%M%S_%f') + '_' + uuid.uuid4().hex[:6])
        backup.mkdir(parents=True)
        originals, outputs, records = {}, {}, {}
        for row in plan['rows']:
            img = Path(row['image'])
            txt = img.with_suffix('.txt')
            outputs[txt] = edits[row['id']].strip() + '\n'
            rec = records.setdefault(img.parent, read_json(img.parent / '_caption_exports.json', {}))
            rec[img.name] = {'source': row['source'], 'caption': edits[row['id']].strip()}
        for folder, rec in records.items():
            outputs[folder / '_caption_exports.json'] = json.dumps(rec, ensure_ascii=False, indent=2) + '\n'
        for path in outputs:
            originals[path] = path.read_bytes() if path.exists() else None
            if path.exists():
                dest = backup / path.relative_to(root)
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, dest)
        atomic_json(backup / 'transaction.json', {'files': {str(p.relative_to(root)): v is not None for p, v in originals.items()}})
        try:
            for path, content in outputs.items():
                atomic_text(path, content)
        except Exception:
            for path, content in originals.items():
                if content is None:
                    path.unlink(missing_ok=True)
                else:
                    path.write_bytes(content)
            raise
        return {'ok': True, 'written': len(plan['rows']), 'backup': str(backup)}


def save_annotation(folder, image_name, data, expected_source=None, expected_hash='__unchecked__'):
    folder = Path(folder)
    img = folder / image_name
    if img.name != image_name or not img.is_file() or img.suffix.lower() not in IMAGE_EXTS:
        raise ValueError('图片不存在')
    with folder_lock(folder):
        jp = img.with_suffix('.vlm.json')
        if expected_hash != '__unchecked__' and file_hash(jp) != expected_hash:
            raise ValueError('生成期间原标注变化，保留当前内容')
        if expected_source is not None and jp.read_bytes() != expected_source:
            raise ValueError('翻译期间原标注变化，保留当前内容')
        cf = folder / '_caption_confirm.json'
        confirmations = read_json(cf, {})
        if not isinstance(confirmations, dict):
            raise ValueError('审查确认记录格式错误，请修复后再保存')
        confirmations.pop(image_name, None)
        originals = {p: p.read_bytes() if p.exists() else None for p in (jp, cf)}
        if jp.exists():
            b = folder / '_review_backup' / datetime.now().strftime('%Y%m%d_%H%M%S_%f')
            b.mkdir(parents=True)
            shutil.copy2(jp, b / jp.name)
        try:
            atomic_json(jp, data)
            atomic_json(cf, confirmations)
        except Exception:
            for p, content in originals.items():
                if content is None:
                    p.unlink(missing_ok=True)
                else:
                    p.write_bytes(content)
            raise


def missing_captions(folder):
    return [p.name for p in images(folder) if not p.with_suffix('.txt').is_file()
            or not p.with_suffix('.txt').read_text(encoding='utf-8-sig').strip()]
