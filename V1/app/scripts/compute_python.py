"""Select an installed interpreter with task dependencies, without importing GPU packages."""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

MODULES = {
    'gui': ('PIL', 'yaml'),
    'qc': ('PIL', 'numpy', 'cv2', 'insightface', 'onnxruntime'),
    'crop': ('PIL', 'numpy', 'cv2', 'insightface', 'onnxruntime'),
    'caption': ('PIL', 'torch', 'transformers', 'accelerate', 'bitsandbytes'),
    'review': ('PIL', 'torch', 'transformers', 'accelerate', 'bitsandbytes'),
    'train': ('yaml', 'torch', 'diffusers', 'accelerate'),
    'comfytest': ('PIL',),
    'evaluation': ('PIL',),
}
_CACHE = {}


def candidates(resource_root, preferred=None, honor_override=True):
    explicit = os.environ.get('ZLORA_COMPUTE_PYTHON', '').strip().strip('"')
    if explicit and honor_override:
        return [explicit]  # An explicit override must never silently switch environments.
    values = [preferred, str(Path(resource_root) / 'runtime' / 'python.exe'), sys.executable]
    if explicit and not honor_override:
        values.append(explicit)  # A compute override is optional for opening the lightweight UI.
    # GUI may run from the small bundled Python; find installed Windows Pythons too.
    if os.name == 'nt':
        try:
            result = subprocess.run(['py', '-0p'], capture_output=True, timeout=5)
            import re
            values.extend(re.findall(r'([A-Za-z]:\\[^\r\n]*?python(?:w)?\.exe)',
                                     (result.stdout + result.stderr).decode('utf-8', 'replace'), re.I))
        except (OSError, subprocess.TimeoutExpired):
            pass
        try:
            import winreg
            for hive in (winreg.HKEY_CURRENT_USER, winreg.HKEY_LOCAL_MACHINE):
                for view in (winreg.KEY_WOW64_64KEY, winreg.KEY_WOW64_32KEY):
                    try:
                        with winreg.OpenKey(hive, r'Software\Python\PythonCore', 0, winreg.KEY_READ | view) as core:
                            for index in range(winreg.QueryInfoKey(core)[0]):
                                version = winreg.EnumKey(core, index)
                                with winreg.OpenKey(core, version + r'\InstallPath') as install:
                                    try: value = winreg.QueryValueEx(install, 'ExecutablePath')[0]
                                    except OSError: value = str(Path(winreg.QueryValue(install, '')) / 'python.exe')
                                    values.append(value)
                    except OSError:
                        continue
        except ImportError:
            pass
    found = []
    for value in values:
        if not value: continue
        value = str(Path(value).expanduser())
        if Path(value).name.lower() == 'pythonw.exe': value = str(Path(value).with_name('python.exe'))
        if value not in found: found.append(value)
    return found


def probe(executable):
    try:
        if not Path(executable).is_file():
            return {}, '解释器不存在'
        key = (executable, Path(executable).stat().st_mtime_ns)
    except (OSError, ValueError) as exc:
        return {}, str(exc)
    if key in _CACHE and time.monotonic() - _CACHE[key][0] < 5:
        return _CACHE[key][1]
    modules = sorted({m for items in MODULES.values() for m in items})
    code = ('import importlib.util,json; print(json.dumps({m:importlib.util.find_spec(m) is not None '
            'for m in ' + repr(modules) + '}))')
    try:
        result = subprocess.run([executable, '-B', '-c', code], capture_output=True, timeout=20,
                                env=dict(os.environ, PYTHONUTF8='1', PYTHONDONTWRITEBYTECODE='1'))
        if result.returncode: return {}, result.stderr.decode('utf-8', 'replace')[-300:]
        value = (json.loads(result.stdout.decode('utf-8-sig')), '')
        _CACHE[key] = (time.monotonic(), value)
        return value
    except (OSError, ValueError, subprocess.TimeoutExpired) as exc:
        return {}, str(exc)


def resolve(resource_root, kind, preferred=None):
    notes = []
    for executable in candidates(resource_root, preferred, honor_override=kind != 'gui'):
        modules, error = probe(executable)
        missing = [m for m in MODULES[kind] if not modules.get(m)]
        if not error and not missing: return executable
        notes.append(executable + '：' + (error or '缺少 ' + ', '.join(missing)))
    if kind == 'gui':
        raise ValueError('找不到能启动轻量界面的 Python（需要 Pillow/PIL 和 PyYAML/yaml）。\n'
                         '请检查 app/py 是否完整，或使用已配置的 resources/runtime/python.exe。\n'
                         '安装轻量依赖的命令："实际的python.exe路径" -m pip install -r "' +
                         str(Path(__file__).resolve().parents[1] / 'requirements-light.txt') + '"\n' + '\n'.join(notes))
    raise ValueError('找不到可用于此任务的 Python。可设置 ZLORA_COMPUTE_PYTHON 为已安装依赖的 python.exe 完整路径。\n'
                     + '\n'.join(notes))
