"""Standard-library bootstrap: reuse a prepared Python even without the Windows py launcher."""
import os
from pathlib import Path
import subprocess
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import compute_python


def main(argv=None, app_root=None):
    args = list(sys.argv[1:] if argv is None else argv)
    if '--help' in args or '-h' in args:
        print('usage: launch_gui.py [--no-browser] [--port PORT]')
        print('Uses app/py, resources/runtime or an installed Python with Pillow and PyYAML.')
        return 0
    app = Path(app_root or Path(__file__).resolve().parents[1]).resolve()
    resources = Path(os.environ.get('ZLORA_RESOURCES') or app.parent / 'resources').resolve()
    try:
        python = compute_python.resolve(resources, 'gui', preferred=str(app / 'py' / 'python.exe'))
    except ValueError as exc:
        print(str(exc), file=sys.stderr, flush=True)
        return 2
    env = dict(os.environ, ZLORA_RESOURCES=str(resources), PYTHONDONTWRITEBYTECODE='1',
               PYTHONUTF8='1', PYTHONIOENCODING='utf-8', HF_HUB_OFFLINE='1',
               TRANSFORMERS_OFFLINE='1', DIFFUSERS_OFFLINE='1')
    print('GUI Python: ' + python, flush=True)
    try:
        return subprocess.call([python, '-B', str(app / 'scripts' / 'trainer_gui.py')] + args,
                               cwd=str(app), env=env)
    except OSError as exc:
        print('界面启动失败：' + str(exc), file=sys.stderr, flush=True)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
