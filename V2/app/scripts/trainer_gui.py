# -*- coding: utf-8 -*-
"""LoRA 训练图形界面（本机网页版，可离线运行）。

Windows：双击 app/启动lora训练台.bat，浏览器自动打开操作页。
  1) 选一个数据集文件夹（中/英文各独立，互不干扰）
  2) 设步数等参数，验证图自动配好 4 张（全身站姿/全身坐姿/半身/脸部特写）
  3) 加入队列，可连续排多个，按顺序自动跑完
  4) 产物（LoRA + 每阶段验证图）写入该工作集的 training/<任务名>/
本机调试：python -B app/scripts/launch_gui.py --no-browser --port 17861
"""
import json
import hashlib
import os
import re
import subprocess
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import threading
import time
import urllib.parse
import webbrowser
from pathlib import Path
import caption_pipeline as cp
import caption_prompts
import dataset_store as ds_store
import checkpoint_store as checkpoints
import data_policy as policy
import dataset_cleanup as cleanup
import qc_live
import qc_review
import task_cleanup
import machine_settings
import compute_python
import evaluation_ui
import project_store
import backend_registry
import project_jobs
import v2_runtime
import v2_api
from power_guard import PowerKeeper
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

try:
    import yaml
except ImportError:
    yaml = None

APP_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = ""  # Restored only after validating the last successful local workspace.
ACTIVE_DATASET = ""
RESOURCE_ROOT = os.path.abspath(os.environ.get("ZLORA_RESOURCES", os.path.join(APP_ROOT, "..", "resources")))
GUI_VER = "V2-20261121"
PY = os.path.join(RESOURCE_ROOT, "runtime", "python.exe")
AI_RUN = os.path.join(RESOURCE_ROOT, "ai-toolkit", "run.py")
CFG_DIR = ""
LOG_DIR = ""
QUEUE_FILE = ""
PORT = 17860

IMG_EXTS = (".jpg", ".jpeg", ".png", ".webp")

PROMPTS_EN = [
    "{T}, standing, looking at the viewer, outdoors, trees in the background, in daytime, candid full-body photo",
    "{T}, sitting on a park bench with legs crossed, looking at the viewer, outdoors, in daytime, candid full-body photo",
    "{T}, looking at the viewer, smiling, outdoors, candid upper-body shot",
    "{T}, looking at the viewer, smiling, close-up portrait",
]
PROMPTS_CN = [
    "{T} 站着，看着镜头，户外，背后是树，白天，自然抓拍全身照",
    "{T} 坐在公园长椅上，双腿交叠，看着镜头，户外，白天，自然抓拍全身照",
    "{T} 看着镜头，微笑，户外，自然抓拍半身照",
    "{T} 看着镜头，微笑，脸部特写",
]

CJK = re.compile(r"[\u4e00-\u9fff]")

_lock = threading.RLock()
_jobs = []          # list[dict], 队列（含历史）
_running = False    # 是否正在跑队列
_stop_flag = False  # 请求停止
_seq = [0]
_snapshotting = False
_snapshot_dataset = ""
_queue_roots = set()
_loaded_queues = set()
_queue_warnings = {}
_queue_unreadable = set()
_qc_job = None
_mutation_lock = threading.RLock()
WORKSPACE_RESTORE_NOTE = ""


def _read_captions(folder):
    # default.txt is not a per-image caption in the current training loader.
    return [p.with_suffix('.txt').read_text(encoding='utf-8-sig').strip()
            for p in cp.images(folder) if p.with_suffix('.txt').is_file()]


def _detect_trigger(caps):
    if not caps or not caps[0]:
        return ""
    first = caps[0]
    if "," in first:
        return first.split(",", 1)[0].strip()
    return first.split()[0].strip()


def scan_one(rpath, name):
    """扫描单个数据集根目录。rpath 可为绝对路径或相对包根目录。"""
    folders = []
    all_caps = []
    for sub in sorted(os.listdir(rpath)):
        spath = os.path.join(rpath, sub)
        if not os.path.isdir(spath) or sub.startswith(("_", ".")):
            continue
        if sub == "待截图":
            continue  # 中转区，不进训练
        imgs = [f for f in os.listdir(spath)
                if f.lower().endswith(IMG_EXTS)]
        if not imgs:
            continue
        caps = _read_captions(spath)
        trig = _detect_trigger(caps)
        vlm = len([f for f in os.listdir(spath)
                   if f.lower().endswith(".vlm.json")])
        folders.append({
            "name": sub,
            "images": len(imgs),
            "trigger": trig,
            "has_trigger": bool(trig) and len(caps) == len(imgs) and all(caps),
            "missing_captions": len(imgs) - sum(bool(c) for c in caps),
            # caption .txt 只有「审查→整批写入」之后才会出现；
            # 打标页填的触发词只写进 .vlm.json，不会凭空生成 .txt。
            # 两者分开报，免得把"还没合并"误当成"触发词填错了"。
            "has_caption": bool(caps),
            "vlm_json": vlm,
            "is_face": "face" in sub.lower(),
        })
        all_caps.extend(caps)
    if not folders:
        return {"root": name, "path": rpath, "lang": "en", "lang_label": "英文",
                "trigger": "", "trigger_ok": True, "empty": True,
                "images": 0, "folders": []}
    lang = "cn" if any(CJK.search(c) for c in all_caps) else "en"
    trigs = {f["trigger"] for f in folders if f["trigger"]}
    # 多数派触发词（按张数）：与之不一致的子文件夹默认不勾选
    votes = {}
    for f in folders:
        votes[f["trigger"]] = votes.get(f["trigger"], 0) + f["images"]
    majority = max(votes, key=votes.get) if votes else ""
    # 默认循环数：脸部少的全身组给 2（脸多会压住衣服时平衡用）
    n_face = sum(f["images"] for f in folders if f["is_face"])
    for f in folders:
        if f["is_face"]:
            f["repeat_default"] = 1
        else:
            f["repeat_default"] = 2 if n_face > f["images"] else 1
        f["include_default"] = f["has_trigger"] and f["trigger"] == majority
        f["odd"] = bool(f["trigger"]) and f["trigger"] != majority
    return {
        "root": name,
        "path": rpath,
        "lang": lang,
        "lang_label": "中文" if lang == "cn" else "英文",
        "trigger": sorted(trigs)[0] if len(trigs) == 1 else " / ".join(sorted(trigs)),
        "trigger_ok": len(trigs) == 1,
        "images": sum(f["images"] for f in folders),
        "folders": folders,
    }


def scan_datasets():
    """扫描包根目录下 dataset* 文件夹。返回 roots 列表。"""
    roots = []
    maxv = 0
    for name in sorted(os.listdir(ROOT)):
        rpath = os.path.join(ROOT, name)
        if not os.path.isdir(rpath):
            continue
        if not project_store.recognized(Path(rpath)):
            continue
        if name.startswith("_") or name.startswith("."):
            continue
        m = re.match(r"dataset_v(\d+)", name)
        if m:
            maxv = max(maxv, int(m.group(1)))
        info = scan_one(rpath, name)
        if info is not None:
            roots.append(info)
    return roots, "dataset_v%d" % (maxv + 1)


def _resolve(p):
    """用户输入的路径 → 绝对路径（forward slash）。相对路径视为相对包根目录。"""
    p = (p or "").strip().strip("\"'")
    if not p:
        return ""
    if not os.path.isabs(p):
        p = os.path.join(ROOT, p)
    return os.path.normpath(p).replace("\\", "/")


def _resolve_fs(p):
    return _resolve(p).replace("/", os.sep)


def _vlm_model_ready(root, size):
    """Reject placeholders and incomplete sharded weights without loading models."""
    folder = Path(root) / 'models' / ('Qwen3-VL-' + size.upper() + '-Instruct')
    try:
        if not (folder / 'config.json').is_file() or not (folder / 'preprocessor_config.json').is_file():
            return False
        index = folder / 'model.safetensors.index.json'
        if index.is_file():
            entries = json.loads(index.read_text(encoding='utf-8')).get('weight_map', {})
            names = set(entries.values())
            if not names or any(not isinstance(n, str) or Path(n).name != n for n in names):
                return False
            return all((folder / n).is_file() and (folder / n).stat().st_size > 0 for n in names)
        weight = folder / 'model.safetensors'
        return weight.is_file() and weight.stat().st_size > 0
    except (OSError, ValueError, TypeError, AttributeError):
        return False


def select_workspace(path, remember=True):
    global ROOT, ACTIVE_DATASET, LOG_DIR, CFG_DIR, QUEUE_FILE, SETTINGS_FILE, _jobs
    if not path.strip():
        raise ValueError('请选择工作区')
    root = Path(path).expanduser().resolve()
    policy.assert_not_source(root)
    if not root.is_dir():
        raise ValueError('工作区不存在')
    protected = [Path(APP_ROOT), Path(APP_ROOT).parent / 'resources'] + [Path(RESOURCE_ROOT) / name for name in ('runtime', 'models', 'ai-toolkit')]
    if any(ds_store.within(item, root) for item in protected):
        raise ValueError('工作区不能位于程序、模型或运行环境目录内')
    ROOT, ACTIVE_DATASET = str(root), ''
    LOG_DIR = CFG_DIR = QUEUE_FILE = SETTINGS_FILE = ''
    _discover_queues(root)
    if remember:
        try:
            machine_settings.save_workspace(APP_ROOT, ROOT)
        except OSError as exc:
            print('工作区已打开，但地址记忆失败：' + str(exc), flush=True)


def restore_workspace():
    saved = str(machine_settings.load(APP_ROOT).get('workspace') or '')
    if saved:
        try:
            select_workspace(saved, remember=False)
            return ''
        except (OSError, ValueError) as exc:
            return '上次工作区暂不可用，请重新选择：' + str(exc)
    return ''


def _compute_python(kind):
    return compute_python.resolve(RESOURCE_ROOT, kind, preferred=PY)


def select_dataset(name):
    global ACTIVE_DATASET, LOG_DIR, CFG_DIR, QUEUE_FILE, SETTINGS_FILE, _jobs, _seq
    if not ROOT:
        raise ValueError('先选择工作区')
    dataset = ds_store.dataset_path(Path(ROOT), name)
    policy.sources(dataset)
    policy.assert_not_source(dataset)
    protected = [Path(APP_ROOT), Path(APP_ROOT).parent / 'resources'] + [Path(RESOURCE_ROOT) / item for item in ('runtime', 'models', 'ai-toolkit')]
    if any(ds_store.within(item, dataset) or ds_store.within(dataset, item) for item in protected):
        raise ValueError('数据集不能包含程序、模型或运行环境目录')
    dataset.mkdir(exist_ok=True)
    for path in (dataset / '.project' / 'logs', dataset / '.project' / 'configs',
                 dataset / '.project' / 'cache', dataset / '.project' / 'tmp'):
        if not ds_store.within(dataset, path):
            raise ValueError('数据集管理目录不能指向数据集外部')
    ds_store.metadata(dataset)
    cleanup.recover(dataset)
    ACTIVE_DATASET = str(dataset)
    LOG_DIR = str(dataset / '.project' / 'logs')
    CFG_DIR = str(dataset / '.project' / 'configs')
    QUEUE_FILE = os.path.join(LOG_DIR, 'gui_queue.json')
    SETTINGS_FILE = os.path.join(LOG_DIR, 'gui_settings.json')
    _load_queue()


def require_active_path(path, writable=True):
    if not ACTIVE_DATASET:
        raise ValueError('先选择工作数据集')
    if not path or not ds_store.within(Path(ACTIVE_DATASET), Path(_resolve_fs(path))):
        raise ValueError('操作目标必须属于当前工作数据集')
    if writable:
        policy.assert_writable(Path(ACTIVE_DATASET), Path(_resolve_fs(path)))


def default_prompts(trigger, lang):
    tpl = PROMPTS_CN if lang == "cn" else PROMPTS_EN
    return [p.replace("{T}", trigger) for p in tpl]


def prompts_for(info):
    t = info.get("trigger") or ""
    if not info.get("trigger_ok") or not t:
        t = "mychar"
    return default_prompts(t, info.get("lang", "en"))


def _legacy_config(job):
    """按任务生成 ai-toolkit 配置 dict。输出回到数据集文件夹内。
    job['dataset'] 为相对包根目录名（自带集）或绝对路径（forward slash，用户指定集）。"""
    dataset = str(_job_dataset(job))
    root = os.path.join(dataset, job['snapshot']) if job.get('snapshot') else dataset
    root = root.replace("\\", "/")
    out_rel = os.path.join(dataset, 'training', job['name']).replace('\\', '/')
    rank = int(job.get("rank", 16))
    ds_entries = []
    res = v2_api.training_resolutions(job["resolution_label"])
    for sub, rep in job["repeats"].items():
        ds_entries.append({
            "folder_path": "%s/%s" % (root, sub),
            "caption_ext": "txt",
            "caption_dropout_rate": 0.05,
            "shuffle_tokens": False,
            "cache_latents_to_disk": True,
            "num_repeats": int(rep),
            "resolution": res,
        })
    return {
        "job": "extension",
        "config": {
            "name": job["lora_name"],
            "process": [{
                "type": "sd_trainer",
                "training_folder": out_rel,
                "device": "cuda:0",
                "performance_log_every": 250,
                "network": {"type": "lora", "linear": rank, "linear_alpha": rank},
                "save": {"dtype": "float16", "save_every": job["save_every"],
                         "max_step_saves_to_keep": int(job["steps"]) + 1},
                "datasets": ds_entries,
                "train": {
                    "batch_size": 1,
                    "cache_text_embeddings": True,
                    "steps": job["steps"],
                    "gradient_accumulation": int(job.get("accum", 1)),
                    "train_unet": True,
                    "train_text_encoder": False,
                    "gradient_checkpointing": True,
                    "noise_scheduler": "flowmatch",
                    "optimizer": "adamw8bit",
                    "lr": job["lr"],
                    "dtype": "bf16",
                },
                "model": {
                    "name_or_path": os.path.join(RESOURCE_ROOT, "models", "Z-Image-Turbo"),
                    "arch": "zimage",
                    "assistant_lora_path": os.path.join(RESOURCE_ROOT, "models", "adapter", "zimage_turbo_training_adapter_v2.safetensors"),
                    "quantize": True,
                    "low_vram": False,
                },
                "sample": {
                    "sampler": "flowmatch",
                    "sample_every": job["save_every"],
                    "width": 768,
                    "height": 1024,
                    "prompts": job["prompts"],
                    "neg": "",
                    "seed": 42,
                    "walk_seed": True,
                    "guidance_scale": 1,
                    "sample_steps": 8,
                },
            }],
        },
        "meta": {"name": "[name]", "version": "1.0"},
    }


def build_config(job):
    cfg = _legacy_config(job)
    if job.get('backend_id'):
        return backend_registry.REGISTRY.get(job['backend_id']).configure(cfg, job, RESOURCE_ROOT)
    return cfg


def dump_yaml(cfg):
    if yaml is None:
        raise RuntimeError("GUI 环境缺少 PyYAML，请按 requirements-light.txt 安装轻量依赖")
    return yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False)


# ---------------- 队列持久化 ----------------

def _same_dataset(a, b):
    return bool(a and b) and os.path.normcase(os.path.abspath(a)) == os.path.normcase(os.path.abspath(b))


def _job_dataset(job):
    # Only old direct callers may lack a context. Real queued jobs are bound at enqueue/load.
    root = job.get('_dataset') or ACTIVE_DATASET
    if not root:
        raise ValueError('任务未绑定数据集，请重新创建任务')
    return Path(root).resolve()


def _job_path(job, value):
    path = Path(str(value))
    return path if path.is_absolute() else Path(job.get('_workspace') or ROOT) / path


def _job_log(job):
    return _job_dataset(job) / '.project' / 'logs' / ('gui_' + job['id'] + '.log')


def _bind_job(job, dataset=None, workspace=None):
    root = Path(dataset or job.get('_dataset') or ACTIVE_DATASET).resolve()
    policy.assert_not_source(root)
    protected = [Path(APP_ROOT), Path(APP_ROOT).parent / 'resources'] + [Path(RESOURCE_ROOT) / n for n in ('runtime', 'models', 'ai-toolkit')]
    if any(ds_store.within(p, root) or ds_store.within(root, p) for p in protected):
        raise ValueError('任务数据集不能包含或位于程序和资源目录')
    policy.no_links(root, root / '.project')
    work = str(Path(workspace or job.get('_workspace') or ROOT or root.parent).resolve())
    job['_dataset'], job['_workspace'] = str(root), work
    ident = hashlib.sha256(os.path.normcase(str(root)).encode('utf-8')).hexdigest()[:16]
    job['uid'] = ident + '_' + str(job['id'])
    job.setdefault('_order', time.time_ns())
    if job.get('kind', 'train') in ('train', 'pipeline'):
        job['dataset'] = str(root)
    argv = list(job.get('argv') or [])
    flags = ('--src', '--dir', '--lora', '--outdir', '--report-dir', '--photo-report', '--ref', '--manifest')
    if job.get('kind') == 'crop':
        flags += ('--out',)
    for i in range(1, len(argv)):
        if argv[i - 1] in flags and argv[i]:
            argv[i] = str(_job_path(job, argv[i]))
    if argv:
        job['argv'] = argv
    for key in ('target', 'output_rel', 'source'):
        if job.get(key):
            job[key] = str(_job_path(job, job[key]))
    _queue_roots.add(str(root))
    return job


def _find_job(ident):
    matches = [j for j in _jobs if j.get('uid') == ident]
    if not matches:
        matches = [j for j in _jobs if j.get('id') == ident]
    if len(matches) > 1:
        raise ValueError('多个数据集存在同名任务，请刷新队列后重新选择')
    return matches[0] if matches else None


def _dataset_busy(root):
    return (_snapshotting and _same_dataset(_snapshot_dataset, root)) or any(
        j.get('status') == 'running' and _same_dataset(j.get('_dataset'), root) for j in _jobs)


def _save_queue(dataset=None, strict=False):
    roots = {str(Path(dataset).resolve())} if dataset else set(_queue_roots)
    roots.update(str(_job_dataset(j)) for j in _jobs if not dataset or _same_dataset(str(_job_dataset(j)), dataset))
    for root in roots:
        try:
            if root in _queue_unreadable:
                raise ValueError('原队列格式损坏，未覆盖；请检查该数据集的 gui_queue.json')
            if not Path(root).is_dir():
                raise OSError('数据集磁盘不可用，队列暂未保存')
            file = Path(root) / '.project/logs/gui_queue.json'
            policy.assert_writable(root, file)
            jobs = [{k: v for k, v in j.items() if k != 'proc'} for j in _jobs
                    if _same_dataset(str(_job_dataset(j)), root)]
            ds_store.atomic_json(file, jobs)
            _loaded_queues.add(root)
            _queue_warnings.pop(root, None)
        except (OSError, ValueError) as exc:
            _queue_warnings[root] = str(exc)
            if strict:
                raise ValueError('队列保存失败：' + root + '：' + str(exc)) from exc


def _enqueue(job):
    _bind_job(job)
    _jobs.append(job)
    try:
        _save_queue(job['_dataset'], strict=True)
    except Exception:
        _jobs.remove(job)
        raise


def _load_dataset_queue(dataset, workspace):
    root = Path(dataset).resolve()
    key = str(root)
    if key in _loaded_queues:
        return
    file = root / '.project/logs/gui_queue.json'
    if not file.is_file():
        return
    try:
        policy.no_links(root, file)
        jobs = json.loads(file.read_text(encoding='utf-8-sig'))
        if not isinstance(jobs, list) or any(not isinstance(j, dict) or not re.fullmatch(r'j[0-9]+', str(j.get('id', ''))) or j.get('status') not in ('queued', 'running', 'done', 'failed', 'stopped') for j in jobs):
            raise ValueError('队列格式无效，原文件已保留')
        if len({j['id'] for j in jobs}) != len(jobs):
            raise ValueError('同一数据集存在重复任务编号，原文件已保留')
        prepared = []
        for index, job in enumerate(jobs):
            old = str(job.get('_dataset') or '').replace('\\', '/').rstrip('/')
            def moved(value):
                if not isinstance(value, str) or not value:
                    return value
                norm = value.replace('\\', '/')
                if old and (norm == old or norm.startswith(old + '/')):
                    return str(root) + norm[len(old):]
                # Legacy queues used workspace-relative paths or absolute paths on another computer.
                if not old:
                    part = '/' + root.name + '/'
                    if part in norm:
                        return str(root / norm.split(part, 1)[1])
                    if norm == root.name:
                        return str(root)
                    if norm.startswith(root.name + '/'):
                        return str(root / norm[len(root.name) + 1:])
                return value
            for field in ('dataset', 'target', 'output_rel', 'source', 'resume_optimizer', 'resume_scheduler'):
                if field in job:
                    job[field] = moved(job[field])
            argv = list(job.get('argv') or [])
            path_flags = ('--src', '--dir', '--lora', '--outdir', '--report-dir', '--photo-report', '--ref', '--manifest')
            if job.get('kind') == 'crop':
                path_flags += ('--out',)
            for i in range(1, len(argv)):
                if argv[i - 1] in path_flags:
                    argv[i] = moved(argv[i])
            if argv:
                job['argv'] = argv
            job.pop('stop_requested', None)
            job.pop('remove_requested', None)
            if job.get('status') == 'running':
                job['status'] = 'stopped'
                job['error'] = '上次程序中断；确认无旧任务运行后再重新执行或恢复断点'
            try:
                order = int(time.mktime(time.strptime(job.get('created', ''), '%Y-%m-%d %H:%M:%S')) * 1e9) + index
            except ValueError:
                order = index
            job['_order'] = int(job.get('_order', order))
            _bind_job(job, root, workspace)
            prepared.append(job)
        _jobs.extend(prepared)
        _jobs.sort(key=lambda j: j['_order'])
        for job in prepared:
            _seq[0] = max(_seq[0], int(job['id'][1:]))
        _queue_roots.add(key)
        _loaded_queues.add(key)
        _queue_unreadable.discard(key)
        _queue_warnings.pop(key, None)
    except (OSError, ValueError, TypeError, KeyError) as exc:
        _queue_unreadable.add(key)
        _queue_warnings[key] = '读取队列失败：' + str(exc)


def _discover_queues(workspace):
    with _lock:
        for dataset in Path(workspace).iterdir():
            if dataset.is_dir() and (dataset.name.startswith('dataset') or (dataset / '.project/dataset.json').is_file()):
                try:
                    policy.no_links(Path(workspace).resolve(), dataset)
                    _load_dataset_queue(dataset, workspace)
                except (OSError, ValueError) as exc:
                    _queue_warnings[str(dataset)] = str(exc)


def _load_queue():
    with _lock:
        _load_dataset_queue(ACTIVE_DATASET, ROOT)


def _next_id(dataset=None):
    # Clearing visible history must not reuse IDs still owning snapshots/logs/configs.
    root = Path(dataset or ACTIVE_DATASET)
    patterns = (('.project/jobs', r'j([0-9]+)'),
                ('.project/logs', r'gui_j([0-9]+)\.log'),
                ('.project/configs', r'_gui_j([0-9]+)\.yaml'))
    for folder, pattern in patterns:
        location = root / folder
        if location.is_dir():
            for path in location.iterdir():
                match = re.fullmatch(pattern, path.name)
                if match:
                    _seq[0] = max(_seq[0], int(match.group(1)))
    _seq[0] += 1
    return "j%03d" % _seq[0]


# ---------------- 运行器 ----------------

def _pump_log(proc, log_path):
    """把子进程输出逐行加时间戳写入日志。按 \\n 和 \\r 切分，进度条也不堆在一起。"""
    import codecs
    dec = codecs.getincrementaldecoder("utf-8")(errors="replace")
    try:
        fd = proc.stdout.fileno()
    except (AttributeError, OSError):
        return
    buf = ""
    with open(log_path, "a", encoding="utf-8") as lf:
        while True:
            try:
                chunk = os.read(fd, 65536)
            except OSError:
                break
            if not chunk:
                break
            buf += dec.decode(chunk)
            parts = re.split(r"[\r\n]+", buf)
            buf = parts.pop()
            for line in parts:
                if line.strip():
                    lf.write("[%s] %s\n" % (time.strftime("%H:%M:%S"), line.rstrip()))
            lf.flush()
        tail = dec.decode(b"", final=True) + buf
        if tail.strip():
            lf.write("[%s] %s\n" % (time.strftime("%H:%M:%S"), tail.strip()))
        lf.flush()
    try:
        proc.stdout.close()
    except OSError:
        pass


def _rename_samples(job):
    from training_outputs import rename_samples, sample_names

    sdir = _job_path(job, job["output_rel"]) / job['lora_name'] / 'samples'
    if not sdir.is_dir():
        return 0
    policy.no_links(_job_dataset(job), sdir)
    return rename_samples(sdir, sample_names(job.get('sample_names')))


KIND_LABEL = {"train": "训练", "qc": "选片体检", "crop": "截图",
              "caption": "打标", "review": "审查", "comfytest": "测试生成", "evaluation": "结果比较", "pipeline": "一键流程", "translate": "整批中译英"}
SETTINGS_FILE = ""


def _crop_report_path(root_fs):
    return os.path.join(root_fs, "_crop_report.json")


def _load_crop_report(root_fs):
    p = _crop_report_path(root_fs)
    with open(p, encoding="utf-8") as f:
        return json.load(f), p


def _find_crop_file(root_fs, stem, which):
    """which: body|face。返回绝对路径或''。"""
    suffix = "_crop.jpg" if which == "body" else "_face.jpg"
    for sub in sorted(os.listdir(root_fs)):
        sp = os.path.join(root_fs, sub)
        if not os.path.isdir(sp) or sub.startswith(("_", ".")) or sub == "待截图":
            continue
        for e in (suffix, suffix.replace(".jpg", ".png")):
            c = os.path.join(sp, stem + e)
            if os.path.isfile(c) and ds_store.within(Path(root_fs), Path(c)):
                policy.assert_writable(root_fs, c)
                return c
    return ""


def _crop_backup_copy(root_fs, fpath):
    import shutil as _sh
    import uuid
    rel = os.path.relpath(fpath, root_fs)
    dst = os.path.join(root_fs, "_crop_backup", time.strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:8], rel)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    _sh.copy2(fpath, dst)
    return dst


def _save_jpeg_atomically(image, target):
    import uuid
    tmp = target + '.' + uuid.uuid4().hex + '.tmp'
    try:
        with open(tmp, 'xb') as out:
            image.save(out, format='JPEG', quality=95)
            out.flush()
            os.fsync(out.fileno())
        os.replace(tmp, target)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def _load_crop_confirm(root_fs):
    p = os.path.join(root_fs, "_crop_confirm.json")
    try:
        return json.load(open(p, encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _save_crop_confirm(root_fs, data):
    ds_store.atomic_json(Path(root_fs) / '_crop_confirm.json', data)


def _ollama_host():
    d = _load_settings()
    return (d.get("ollama_host") or "http://127.0.0.1:11434").strip().rstrip("/")


def _ollama_models(host):
    import urllib.request as _ur
    with _ur.urlopen(host + "/api/tags", timeout=15) as r:
        d = json.load(r)
    return [m.get("name", "") for m in d.get("models", []) if m.get("name")]


def _glossary_pairs():
    pairs = []
    try:
        with open(os.path.join(APP_ROOT, "data", "glossary_outfit_zh_en.txt"),
                  encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#") or "|" not in line:
                    continue
                en, zh = [x.strip() for x in line.split("|", 1)]
                if en and zh:
                    pairs.append((en, zh))
    except OSError:
        pass
    pairs.sort(key=lambda p: -len(p[1]))
    return pairs


def _glossary_zh2en(text):
    out, idx, hits = [], 0, []
    pairs = _glossary_pairs()
    while idx < len(text):
        hit = None
        for en, zh in pairs:
            if text.startswith(zh, idx):
                hit = (en, zh)
                break
        if hit:
            out.append(hit[0])
            hits.append(hit[1])
            idx += len(hit[1])
        else:
            out.append(text[idx])
            idx += 1
    return "".join(out), hits


def _ollama_translate(host, model, text):
    import urllib.request as _ur
    prompt = ("Translate the following Chinese photo-caption fragment into natural English. "
              "Preserve all facts and anatomical sides; do not add details. Output ONLY the translation, no quotes, no explanation:\n" + text)
    payload = json.dumps({"model": model, "prompt": prompt, "stream": False,
                          "options": {"temperature": 0, "num_predict": 200}}).encode("utf-8")
    req = _ur.Request(host + "/api/generate", data=payload,
                      headers={"Content-Type": "application/json"})
    with _ur.urlopen(req, timeout=180) as r:
        d = json.load(r)
    t = (d.get("response") or "").strip().strip("\"'“”‘’")
    return t


def _scan_outputs():
    """列出各数据集 output 下的 LoRA，供测试页选择。"""
    import glob as _glob
    found = []
    if not ACTIVE_DATASET:
        return []
    patterns = [os.path.join(ACTIVE_DATASET, "training", "*", "*", "*.safetensors"),
                os.path.join(ACTIVE_DATASET, "output", "*", "*.safetensors"),
                os.path.join(ACTIVE_DATASET, "output", "*", "*", "*.safetensors")]
    for p in sorted({p for pat in patterns for p in _glob.glob(pat)}):
        found.append(os.path.relpath(p, ROOT).replace("\\", "/"))
        if len(found) >= 200:
            break
    return found


def _load_settings():
    try:
        with open(SETTINGS_FILE, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def _save_settings(d):
    ds_store.atomic_json(Path(SETTINGS_FILE), d)


def _run_one(job):
    if job.get("kind", "train") == "train":
        return backend_registry.REGISTRY.get(job['backend_id']).execute(job, sys.modules[__name__]) if job.get('backend_id') else _run_train(job)
    if job.get('kind') == 'v2_pipeline':
        import v2_pipeline
        return v2_pipeline.execute(sys.modules[__name__], job)
    if job.get('kind') in ('group_caption', 'whole_crop', 'comparison'):
        return v2_runtime.execute(sys.modules[__name__], job)
    if job.get("kind") == "pipeline":
        return _run_pipeline(job)
    return _run_cmd(job)


def _spawn(job, argv, header_lines, log_path=None):
    dataset = str(_job_dataset(job))
    if not os.path.isdir(dataset):
        raise ValueError('数据集目录不可用，请检查磁盘是否已连接：' + dataset)
    for rel in ('.project/logs', '.project/cache', '.project/tmp'):
        policy.assert_writable(dataset, Path(dataset) / rel)
    if log_path is None:
        log_path = str(_job_log(job))
    job["log"] = os.path.basename(log_path)
    env = dict(os.environ)
    temporary = task_cleanup.create_temp(job)
    env.update({
        "ZLORA_DATASET": dataset,
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "DIFFUSERS_OFFLINE": "1",
        "HF_HUB_DISABLE_TELEMETRY": "1",
        "HF_HOME": os.path.join(dataset, ".project", "cache", "hf"),
        "TORCH_HOME": os.path.join(dataset, ".project", "cache", "torch"),
        "XDG_CACHE_HOME": os.path.join(dataset, ".project", "cache"),
        "NUMBA_CACHE_DIR": os.path.join(dataset, ".project", "cache", "numba"),
        "MPLCONFIGDIR": os.path.join(dataset, ".project", "cache", "matplotlib"),
        "TEMP": str(temporary),
        "TMP": str(temporary),
        "PYTHONDONTWRITEBYTECODE": "1",
        "ZLORA_RESOURCES": RESOURCE_ROOT,
        "PIP_DISABLE_PIP_VERSION_CHECK": "1",
        # 关键：训练子进程的控制台编码强制 UTF-8，否则任务名/中文提示词里的
        # 中文字符会在 cp932 控制台下让 ai-toolkit 打印崩溃（exit 1）
        "PYTHONUTF8": "1",
        "PYTHONIOENCODING": "utf-8",
    })
    if job.get('kind') == 'qc':
        env.update({'OMP_NUM_THREADS': '2', 'MKL_NUM_THREADS': '2'})
    if job.get('kind', 'train') == 'train':
        env.update({'ZLORA_DATASET': dataset, 'ZLORA_JOB_ID': job['id'],
                    'ZLORA_RESOURCE_FINGERPRINT': job['resource_fingerprint'],
                    'ZLORA_SNAPSHOT': job['snapshot'],
                    'ZLORA_CONFIG_FINGERPRINT': job['config_fingerprint'],
                    'ZLORA_TRAIN_STEPS': str(job.get('steps', 0)),
                    'ZLORA_TRAIN_OUTPUT': str(_job_path(job, job['output_rel']))})
        if job.get('resume_step'):
            env['ZLORA_RESUME_STEP'] = str(job['resume_step'])
            env['ZLORA_RESUME_OPTIMIZER'] = job['resume_optimizer']
            env['ZLORA_RESUME_SCHEDULER'] = job['resume_scheduler']
    os.makedirs(env['HF_HOME'], exist_ok=True)
    os.makedirs(env['TORCH_HOME'], exist_ok=True)
    os.makedirs(env['TEMP'], exist_ok=True)
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    with open(log_path, "a", encoding="utf-8") as lf:
        for line in header_lines:
            lf.write(line + "\n")
    if not os.path.isfile(argv[0]):
        raise ValueError('Python 解释器不存在：' + str(argv[0]))
    if not os.path.isdir(job['_dataset']):
        raise ValueError('数据集目录不可用，请检查磁盘是否已连接：' + job['_dataset'])
    with open(log_path, 'a', encoding='utf-8') as lf:
        lf.write('=== Python: ' + str(argv[0]) + '\n')
    proc = subprocess.Popen(
        argv, cwd=job['_dataset'], env=env,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, bufsize=0)
    if os.name == 'nt':
        try:
            guard_status = os.path.join(dataset, '.project', 'logs', 'power_' + job['id'] + '.json')
            guardian = subprocess.Popen([sys.executable, '-B', os.path.join(APP_ROOT, 'scripts', 'power_guard.py'),
                                         '--pid', str(proc.pid), '--status-file', guard_status],
                                        cwd=dataset, env=env, stdin=subprocess.DEVNULL,
                                        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                        creationflags=0x08000000)
            job['power_guard_pid'] = guardian.pid
        except OSError as exc:
            with open(log_path, 'a', encoding='utf-8') as log:
                log.write('防休眠监护进程未启动：' + str(exc) + '\n')
    pump = threading.Thread(target=_pump_log, args=(proc, log_path), daemon=True)
    pump.start()
    return proc, pump, log_path


def job_stop_requested(job):
    return bool(job.get('stop_requested') or (job.get('kind') != 'qc' and _stop_flag))


def _wait_proc(job, proc, pump, log_path):
    while True:
        if job_stop_requested(job):
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
            status, code = 'stopped', -1
            break
        try:
            code = proc.wait(timeout=1)
            status = 'done' if code == 0 else 'failed'
            break
        except subprocess.TimeoutExpired:
            continue
    pump.join(timeout=20)
    job['exit_code'] = code
    with open(log_path, 'a', encoding='utf-8') as log:
        log.write(f"=== job {job['id']} {status} {time.strftime('%Y-%m-%d %H:%M:%S')} exit={code} ===\n")
    _cleanup_temporary(job)
    return status


def _cleanup_temporary(job):
    try:
        task_cleanup.cleanup_temp(job)
    except (OSError, ValueError) as error:
        try:
            with open(_job_log(job), 'a', encoding='utf-8') as log:
                log.write('任务临时目录清理未完成：' + str(error) + '\n')
        except OSError:
            pass


def change_queue_job(ident, action):
    with _lock:
        job = _find_job(ident)
        if job is None:
            raise ValueError('找不到该任务，请刷新队列')
        if job['status'] == 'running':
            job['stop_requested'] = True
            if action == 'remove':
                job['remove_requested'] = True
            _save_queue(job['_dataset'])
            return {'ok': True, 'pending': True}
        if action == 'remove' and job['status'] in ('queued', 'stopped'):
            _jobs.remove(job)
        elif action == 'stop' and job['status'] == 'queued':
            job['status'] = 'stopped'
            job['finished'] = time.strftime('%Y-%m-%d %H:%M:%S')
        elif action != 'stop' or job['status'] != 'stopped':
            raise ValueError('任务状态已变化，请刷新队列')
        _save_queue(job['_dataset'])
        return {'ok': True, 'pending': False}


def _train_parameters(job):
    keys = ('steps', 'save_every', 'resolution_label', 'lr', 'rank', 'accum',
            'repeats', 'prompts', 'trigger', 'lang', 'backend_id', 'v2_assets', 'v2_project')
    return {key: job.get(key) for key in keys}


def _train_config_fingerprint(job):
    scripts = ('trainer_gui.py', 'training_wrapper.py', 'checkpoint_store.py',
               'runtime_info.py', 'backend_registry.py', 'project_jobs.py', 'training_outputs.py')
    return cp.digest({'parameters': _train_parameters(job),
                      'application': {name: hashlib.sha256(
                          (Path(APP_ROOT) / 'scripts' / name).read_bytes().replace(b'\r\n', b'\n')).hexdigest()
                                      for name in scripts}})


def _compatible_v2_checkpoints(job):
    # These releases use the same training parameters and checkpoint format.
    sources = {
        'training_wrapper.py': '79e1d45c567fed9925f2af830bd1843d9fea0e4aac2ed0729ee48d1b0d1fac68',
        'checkpoint_store.py': '1c9e19a5e451a41301eff34921b9aa68cd1021ad11d4b70b6230c42d93893354',
        'runtime_info.py': '1b83d4c3e1f6e72207fbd7dd7439586a1a20c48082f451dec5a066790691795c',
        'backend_registry.py': '7cf305028eaf89bd48a7e2fd27bc2baafec8a864cf3d325df0883f6ac0935554',
        'project_jobs.py': '2791c2e82d52c4cb02c01c4719313d4c0ba49e3c429c91fd3c425a7299f0daf0',
    }
    gui_hashes = (
        'b6dcfa9f8a723e64885dc8e02db6e49a08e7925b8c26053e1155259832ec390e',
        'adfe9adc99974b7327d51e851da4c8ae5b2e1e34d9e91d6b42b139015b49a444',
    )
    previous = [dict(sources, **{'trainer_gui.py': value}) for value in gui_hashes]
    previous.append(dict(sources, **{
        'trainer_gui.py': 'cc2d9b8b60ae3ccf37e2f96f897f65cdccefb76626d657dc530dea49a7064c09',
        'training_wrapper.py': '30f2cb3027d03cdfca92c9600136a4a7d5455175240d403b6e2c89ee760e15f4',
        'checkpoint_store.py': '7af55a8eaa25c14b3aeec984cd38c79aeec8531a2ccc3db5e6dddab0aabd6f28',
    }))
    # Earlier versions hashed raw bytes, including Windows checkout line endings.
    windows_sources = {
        'training_wrapper.py': '18c0c7c4866de68b26c6d9e13c771a9f8b397fa095b1e1f76dc2b7225bd656aa',
        'checkpoint_store.py': 'a488cc479678be903f2d6c5650e90b123c2f7f88679c971f1cc37b38becec5ce',
        'runtime_info.py': 'c79d23cc0bbe3952868bc5df27d9e57674ed2b211e26fcb62a139696f95f1b74',
        'backend_registry.py': '43d30644e0af521d06423371d5e61506e54563e390b807bfe696f635e4d94505',
        'project_jobs.py': '84047d45179a714e99b49be7abbf1578b1e16da3babc821c609f26748b9bfcd1',
    }
    for value in ('909ce4d84ed370abde4cb59173bb0333ddeb2ad315679b1333adc0333631e033',
                  'e0fec9050918a2edfa028d730d0cbb8e3e1cba6fadb87e88cf703393416bbbfc'):
        previous.append(dict(windows_sources, **{'trainer_gui.py': value}))
    previous.append(dict(windows_sources, **{
        'trainer_gui.py': '99c47857d397a932a39c3456807ea7d114b3eb3421f86b003f66f70f2e44a418',
        'training_wrapper.py': 'd72437122cc94d400b0b88409994e95a77f9e8058354f2792809b62878bea481',
        'checkpoint_store.py': 'ba6e33317c399a941ff7c8970915d14921086cf63b4ebcfb55031c0463bdbe12',
    }))
    previous.extend([{'trainer_gui.py': '38eda69b435b5ce94cc253e4d8232e7784c2a9f634cdca30917375f1e583f6a3',
      'training_wrapper.py': '297308e56d1c256d7ea978cbd6966f4b284b48ded8de69298f6dac3211184d29',
      'checkpoint_store.py': '7af55a8eaa25c14b3aeec984cd38c79aeec8531a2ccc3db5e6dddab0aabd6f28',
      'runtime_info.py': '1b83d4c3e1f6e72207fbd7dd7439586a1a20c48082f451dec5a066790691795c',
      'backend_registry.py': '7cf305028eaf89bd48a7e2fd27bc2baafec8a864cf3d325df0883f6ac0935554',
      'project_jobs.py': '2791c2e82d52c4cb02c01c4719313d4c0ba49e3c429c91fd3c425a7299f0daf0',
      'training_outputs.py': 'cdee15811295c245bd7bc131f057df4e44499cbf014c39214151a3b712d5c75a'},
     {'trainer_gui.py': '78b89fe57af6bde148f3e01535bfea541c66cc9dac5567c50f978ad1e80a0416',
      'training_wrapper.py': '8b4c367e2dd7fc52c66c7e1376b89bcabe8cd18769fe891f7896ef15bc1b4816',
      'checkpoint_store.py': 'ba6e33317c399a941ff7c8970915d14921086cf63b4ebcfb55031c0463bdbe12',
      'runtime_info.py': 'c79d23cc0bbe3952868bc5df27d9e57674ed2b211e26fcb62a139696f95f1b74',
      'backend_registry.py': '43d30644e0af521d06423371d5e61506e54563e390b807bfe696f635e4d94505',
      'project_jobs.py': '84047d45179a714e99b49be7abbf1578b1e16da3babc821c609f26748b9bfcd1',
      'training_outputs.py': '5403d5caf2e1b4f8b0d4cc82023ab80f5481d48f43924cce4303a07eca943974'}])
    return tuple(cp.digest({'parameters': _train_parameters(job), 'application': source})
                 for source in previous)


def _training_runtime():
    executable = _compute_python('train')
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', PYTHONUTF8='1',
               HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    info = subprocess.run([executable, '-B', os.path.join(APP_ROOT, 'scripts', 'runtime_info.py')],
                          capture_output=True, timeout=60, env=env)
    if info.returncode != 0:
        raise ValueError('无法检查训练环境：' + info.stderr.decode('utf-8', 'replace')[-500:])
    return json.loads(info.stdout.decode('utf-8'))


def _run_train(job):
    global _snapshotting, _snapshot_dataset
    dataset = _job_dataset(job)
    if not dataset.is_dir():
        raise ValueError('数据集磁盘不可用：' + str(dataset))
    for rel in ('.project/logs', '.project/configs', '.project/jobs'):
        policy.assert_writable(dataset, dataset / rel)
    output = _job_path(job, job['output_rel'])
    if not ds_store.within(dataset, output):
        raise ValueError('训练输出路径不属于任务绑定的数据集')
    policy.assert_writable(dataset, output)
    if output.exists():
        raise ValueError('训练输出目录已存在，请使用新任务名，避免覆盖或意外续训')
    log_dir = str(dataset / '.project/logs')
    cfg_dir = str(dataset / '.project/configs')
    os.makedirs(log_dir, exist_ok=True)
    with open(os.path.join(log_dir, 'gui_%s.log' % job['id']), 'a', encoding='utf-8') as log:
        log.write('正在校验完整模型和训练器文件；首次可能需要较长时间。\n')
    if job.get('backend_revision') and backend_registry.REGISTRY.get(job['backend_id']).revision(RESOURCE_ROOT) != job['backend_revision']:
        raise ValueError('排队后模型资源或训练引擎版本已改变，请重新创建任务')
    job['resource_fingerprint'] = (backend_registry.REGISTRY.get(job['backend_id']).fingerprint(RESOURCE_ROOT)
                                   if job.get('backend_id') else checkpoints.training_fingerprint(Path(RESOURCE_ROOT)))
    job['config_fingerprint'] = _train_config_fingerprint(job)
    runtime = _training_runtime()
    resume = job.get('resume_from')
    if resume:
        pair, meta = checkpoints.validate(dataset, str(resume['job']), int(resume['step']),
                                          job['resource_fingerprint'], runtime, job['config_fingerprint'],
                                          compatible_configs=_compatible_v2_checkpoints(job))
        job['snapshot'] = meta['snapshot']
    else:
        for sub in ([] if job.get('v2_assets') else job["repeats"]):
            missing = cp.missing_captions(dataset / sub)
            if missing:
                raise ValueError("训练前检查失败：%s 缺少逐图 caption：%s" % (sub, ", ".join(missing[:8])))
        _snapshot_dataset = str(dataset)
        _snapshotting = True
        try:
            snapshot = (project_jobs.snapshot(dataset, job) if job.get('v2_assets') else
                        ds_store.create_training_snapshot(dataset, job['id'], list(job['repeats']), allow_unconfirmed=job.get('allow_unconfirmed') is True))
        finally:
            _snapshotting = False
            _snapshot_dataset = ""
        job['snapshot'] = snapshot.relative_to(dataset.resolve()).as_posix()
    if job_stop_requested(job):
        return 'stopped'
    output.mkdir(parents=True, exist_ok=False)
    if resume:
        import shutil
        save_root = output / job['lora_name']
        save_root.mkdir()
        step = int(resume['step'])
        weight_out = save_root / (job['lora_name'] + '_' + str(step).zfill(9) + '.safetensors')
        shutil.copyfile(pair / 'weights.safetensors', weight_out)
        optimizer_out = save_root / 'optimizer.pt'
        shutil.copyfile(pair / 'optimizer.pt', optimizer_out)
        if ds_store.digest(weight_out) != meta['weights_sha256'] or ds_store.digest(optimizer_out) != meta['optimizer_sha256']:
            raise IOError('断点复制校验失败')
        job['resume_step'] = step
        job['resume_optimizer'] = str(optimizer_out)
        job['resume_scheduler'] = str(pair / 'scheduler.pt')
    cfg = build_config(job)
    os.makedirs(cfg_dir, exist_ok=True)
    cfg_path = os.path.join(cfg_dir, "_gui_%s.yaml" % job["id"])
    with open(cfg_path, "w", encoding="utf-8", newline="\n") as f:
        f.write(dump_yaml(cfg))
    job["config"] = os.path.basename(cfg_path)
    proc, pump, log_path = _spawn(
        job, [_compute_python('train'), os.path.join(APP_ROOT, 'scripts', 'training_wrapper.py'), AI_RUN, cfg_path],
        ["=== job %s dataset=%s started %s ===" % (
            job["id"], job["dataset"], time.strftime("%Y-%m-%d %H:%M:%S")),
         "=== config: %s ===" % cfg_path])
    job["proc"] = proc
    return _wait_proc(job, proc, pump, log_path)


def _run_cmd(job):
    scripts = {'qc': 'photo_qc.py', 'crop': 'auto_crop.py',
               'caption': 'caption_vlm.py', 'review': 'review_center.py',
               'evaluation': 'evaluate_results.py', 'comfytest': 'comfyui_test.py', 'translate': 'translate_captions.py'}
    kind = job.get('kind')
    if kind not in scripts:
        raise ValueError('不支持的任务类型')
    argv = list(job.get('argv') or [])
    if not argv:
        raise ValueError('任务参数缺失，请重新创建')
    argv[0] = os.path.join(APP_ROOT, 'scripts', scripts[kind])

    def value(flag):
        try:
            return argv[argv.index(flag) + 1]
        except (ValueError, IndexError):
            raise ValueError('任务参数缺失，请重新创建：' + flag)

    flags = {'qc': ('--report-dir',), 'crop': ('--src', '--out'),
             'caption': ('--dir',), 'review': ('--dir',), 'translate': ('--dir',),
             'evaluation': ('--manifest',), 'comfytest': ('--lora', '--outdir')}
    for flag in flags[kind]:
        target = _job_path(job, value(flag))
        dataset = _job_dataset(job)
        if not ds_store.within(dataset, target):
            raise ValueError('任务路径不属于绑定的数据集：' + str(target))
        if not (kind == 'crop' and flag == '--src'):
            policy.assert_writable(dataset, target)
    if kind in ('qc', 'crop'):
        label = value('--out') if kind == 'qc' else value('--stem')
        if not label or label in ('.', '..') or re.search(r'[\\/:*?"<>|]', label):
            raise ValueError('任务中的名称无效，请重新创建任务')
    interpreter = sys.executable
    if kind == 'evaluation':
        argv[argv.index('--resources') + 1] = RESOURCE_ROOT
        explicit = os.environ.get('ZLORA_EVAL_PYTHON', '').strip().strip('"')
        if explicit:
            if not Path(explicit).is_file():
                raise ValueError('ZLORA_EVAL_PYTHON 解释器不存在')
            interpreter = explicit
        else:
            interpreter = None
            for candidate in (Path(RESOURCE_ROOT) / 'evaluation-runtime/Scripts/python.exe',
                              Path(RESOURCE_ROOT) / 'evaluation-runtime/bin/python'):
                if candidate.is_file():
                    interpreter = str(candidate); break
            if interpreter is None:
                interpreter = _compute_python(kind)
    elif kind != 'translate':
        interpreter = _compute_python(kind)
    proc, pump, log_path = _spawn(
        job, [interpreter] + argv,
        ["=== job %s [%s] started %s ===" % (
            job["id"], KIND_LABEL.get(job.get("kind"), job.get("kind")),
            time.strftime("%Y-%m-%d %H:%M:%S")),
         "=== cmd: %s ===" % " ".join(argv)])
    job["proc"] = proc
    return _wait_proc(job, proc, pump, log_path)


def _run_pipeline(job):
    """One queued job with strict sequential dependencies; any failure stops it."""
    dataset = _job_dataset(job)
    if not dataset.is_dir():
        raise ValueError('数据集磁盘不可用：' + str(dataset))
    policy.assert_writable(dataset, _job_log(job))
    source = Path(job['source']).resolve()
    log_path = str(_job_log(job))
    Path(log_path).parent.mkdir(parents=True, exist_ok=True)

    def note(message):
        with open(log_path, 'a', encoding='utf-8') as log:
            log.write(message + '\n')

    def stage(script, args):
        if job_stop_requested(job):
            return 'stopped'
        note('=== ' + script + ' ===')
        kind = {'photo_qc.py': 'qc', 'auto_crop.py': 'crop', 'caption_vlm.py': 'caption'}[script]
        proc, pump, path = _spawn(job, [_compute_python(kind), os.path.join(APP_ROOT, 'scripts', script)] + args, [])
        job['proc'] = proc
        return _wait_proc(job, proc, pump, path)

    if any(cp.images(folder) for folder in cp.image_folders(dataset)) or ((dataset / '待截图').is_dir() and cp.images(dataset / '待截图')):
        raise ValueError('一键流程要求空数据集，以免混入或覆盖已有成果')
    report_name = 'auto_' + job['id']
    report = dataset / (report_name + '_photo_report.json')
    result = stage('photo_qc.py', ['--src', str(source), '--out', report_name, '--report-dir', str(dataset)])
    if result != 'done': return result
    doc = json.loads(report.read_text(encoding='utf-8'))
    selected = []
    for item in doc.get('items', []):
        if item.get('verdict') != 'keep': continue
        name = item.get('file', '')
        if not name or Path(name).name != name: raise ValueError('选片报告文件名无效')
        selected.append(source / name)
    if not selected: raise ValueError('没有符合 keep 的图片，流程已停止')
    result_import = ds_store.import_originals(dataset, selected)
    note('已导入 keep 图片：%d，重复跳过：%d' % (len(result_import['added']), len(result_import['duplicates'])))
    result = stage('auto_crop.py', ['--src', str(dataset / '待截图'), '--out', str(dataset), '--stem', job['trigger'], '--area', '1048576', '--orientation', 'person'])
    if result != 'done': return result
    folders = cp.image_folders(dataset)
    if not folders: raise ValueError('截图未产生图片')
    model = job.get('caption_model', '4b')
    for folder in folders:
        if any(image.with_suffix('.txt').exists() for image in cp.images(folder)):
            raise ValueError('已有 caption，一键流程停止以避免覆盖')
        result = stage('caption_vlm.py', ['--dir', str(folder), '--trigger', job['trigger'], '--model', model, '--precision', 'nf4', '--max-side', '1024', '--prompt-json', json.dumps(job.get('caption_prompt') or caption_prompts.defaults(), ensure_ascii=False)])
        if result != 'done': return result
    if job_stop_requested(job): return 'stopped'
    pending = ds_store.pending_reviews(dataset, dataset)
    if pending: raise ValueError('存在需要复核的图片，一键流程已停止')
    plan = cp.preview(dataset, job['trigger'], 'en', 'on')
    if plan['errors']: raise ValueError('打标不完整：' + '; '.join(plan['errors'][:5]))
    cp.export_reviewed(dataset, job['trigger'], 'en', 'on', plan['token'], {r['id']: r['caption'] for r in plan['rows']})
    note('自动写入 %d 条模型生成 caption（未经过人工审查）' % len(plan['rows']))
    job.update({'dataset': str(dataset), 'output_rel': str(dataset / 'training' / job['name']),
                'lora_name': job['name'], 'steps': 2500, 'save_every': 250,
                'rank': 16, 'accum': 1, 'lr': '1e-4', 'resolution_label': '512+768+1024',
                'repeats': {f.name: 1 for f in folders}, 'prompts': default_prompts(job['trigger'], 'en'),
                'sample_names': ['standing', 'sitting', 'upper', 'closeup'], 'lang': 'en'})
    job['kind'] = 'train'
    try:
        return _run_train(job)
    finally:
        job['kind'] = 'pipeline'


def _runner():
    global _running, _stop_flag
    keeper = PowerKeeper().start()
    try:
        while True:
            with _mutation_lock, _lock:
                nxt = next((j for j in _jobs if j["status"] == "queued"), None)
                if nxt is None or _stop_flag:
                    break
                nxt["status"] = "running"
                nxt["started"] = time.strftime("%Y-%m-%d %H:%M:%S")
                _save_queue()
            try:
                nxt['power_state'] = keeper.state
                result = _run_one(nxt)
            except Exception as e:  # noqa: BLE001 - 记录后继续排队
                nxt['error'] = str(e)
                try:
                    if not _job_dataset(nxt).is_dir():
                        raise OSError('数据集磁盘不可用')
                    path = _job_log(nxt)
                    path.parent.mkdir(parents=True, exist_ok=True)
                    with path.open('a', encoding='utf-8') as lf:
                        lf.write("GUI ERROR: %r\n" % e)
                except (OSError, ValueError):
                    pass
                result = "failed"
                nxt["exit_code"] = -2
            with _lock:
                if nxt.pop("stop_requested", False) and result != "done":
                    result = "stopped"
                nxt["status"] = result
                nxt["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
                nxt.pop("proc", None)
                _cleanup_temporary(nxt)
                if nxt.get('kind', 'train') in ('train', 'v2_pipeline', 'pipeline') and nxt.get('snapshot'):
                    try:
                        owned = [job for job in _jobs if _same_dataset(job.get('_dataset'), nxt.get('_dataset'))]
                        if result != 'done' or task_cleanup.final_weight_exists(nxt):
                            cleaned = checkpoints.cleanup(_job_dataset(nxt), owned, apply=True, only_job=nxt['id'])
                            with open(_job_log(nxt), 'a', encoding='utf-8') as log:
                                log.write(f'自动清理续训副本 {cleaned["checkpoints"]} 份，输入快照 {cleaned["snapshots"]} 份；验证图、配置和日志保留。\n')
                    except (OSError, ValueError, KeyError, TypeError) as error:
                        _queue_warnings[nxt['_dataset']] = '续训文件自动清理失败：' + str(error)
                        try:
                            with open(_job_log(nxt), 'a', encoding='utf-8') as log:
                                log.write(_queue_warnings[nxt['_dataset']] + '\n')
                        except OSError:
                            pass
                if nxt.pop("remove_requested", False):
                    _jobs.remove(nxt)
                _save_queue()
            if result in ("done", "failed") and nxt.get("kind", "train") == "train":
                try:
                    cnt = _rename_samples(nxt)
                    if cnt:
                        with open(_job_log(nxt),
                                  "a", encoding="utf-8") as lf:
                            lf.write("[%s] samples renamed per-image: %d files\n"
                                     % (time.strftime("%H:%M:%S"), cnt))
                except Exception:  # noqa: BLE001 - 重命名失败不影响任务状态
                    pass
    finally:
        keeper.close()
        with _lock:
            again = not _stop_flag and any(j['status'] == 'queued' for j in _jobs)
            _save_queue()
            _stop_flag = False
            _running = False
        if again:
            start_queue()


def start_queue():
    global _running, _stop_flag
    with _lock:
        if _running:
            return False
        if not any(j["status"] == "queued" for j in _jobs):
            return False
        _stop_flag = False
        _running = True
    threading.Thread(target=_runner, daemon=True).start()
    return True


def stop_queue():
    global _stop_flag
    with _lock:
        _stop_flag = True
        for j in _jobs:
            if j["status"] == "queued":
                j["status"] = "stopped"
                j["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
        _save_queue()


def tail_log(job, n=120, max_bytes=100 * 1024):
    path = _job_log(job)
    try:
        size = os.path.getsize(path)
        with open(path, "rb") as f:
            f.seek(max(0, size - max_bytes))
            data = f.read().decode("utf-8", errors="replace")
        return data.splitlines()[-n:]
    except OSError:
        return ["(暂无日志)"]


def _qc_safe(job):
    return {key: value for key, value in job.items() if key not in ('proc',)}


def _qc_current():
    if _qc_job and _qc_job.get('_dataset') == ACTIVE_DATASET:
        return _qc_safe(_qc_job)
    path = Path(ACTIVE_DATASET) / '.project' / 'qc_live.json'
    if path.is_file():
        job = cp.read_json(path, {})
        if job.get('status') in ('starting', 'running'):
            job['status'] = 'interrupted'
        # Dataset-relative results remain portable after a move.
        job['_dataset'] = ACTIVE_DATASET
        return job
    return None


def _qc_runner(job):
    keeper = PowerKeeper().start()
    try:
        job['status'] = 'running'
        job['power_state'] = keeper.state
        argv = [job['python'], os.path.join(APP_ROOT, 'scripts', 'general_media.py' if job.get('general') else 'photo_qc.py'), '--src', job['source'],
                '--out', job['id'], '--report-dir', str(Path(job['_dataset']) / job['report_dir'])]
        if job.get('general'):argv += ['--qc']
        if job.get('ref'):
            argv += ['--ref', job['ref']]
        if job.get('limit'):
            argv += ['--limit', str(job['limit'])]
        if job.get('no_rotate'):
            argv += ['--no-rotate']
        proc, pump, log = _spawn(job, argv, ['CPU 体检：源目录只读，与 GPU 队列独立。'])
        job['proc'] = proc
        job['status'] = _wait_proc(job, proc, pump, log)
    except Exception as exc:
        job['status'], job['error'] = 'failed', str(exc)
    finally:
        keeper.close()
        job.pop('proc', None)
        _cleanup_temporary(job)
        job['power_state'] = keeper.state
        ds_store.atomic_json(Path(job['_dataset']) / '.project' / 'qc_live.json', _qc_safe(job))


def start_qc(body):
    global _qc_job
    import uuid
    if _qc_job and _qc_job.get('status') in ('starting', 'running'):
        raise ValueError('正在体检，请等待完成或点击停止体检')
    general = body.get('general', project_store.read(ACTIVE_DATASET)['goal'] != 'person')
    executable = sys.executable if general else _compute_python('qc')
    source = Path(_resolve_fs(str(body.get('src') or ''))).resolve()
    if not str(body.get('src') or '').strip():
        raise ValueError('请选择拍摄原图目录')
    policy.protect_source(Path(ACTIVE_DATASET), source)
    ref = str(body.get('ref') or '').strip()
    if ref:
        ref = _resolve_fs(ref)
        if not Path(ref).is_file():
            raise ValueError('参考脸不存在')
    ident = 'qc_' + time.strftime('%Y%m%d_%H%M%S') + '_' + uuid.uuid4().hex[:8]
    relative = '.project/qc/' + ident
    policy.assert_writable(ACTIVE_DATASET, Path(ACTIVE_DATASET) / relative)
    job = {'id': ident, 'python': executable, 'kind': 'qc', 'status': 'starting', 'source': str(source),
           '_dataset': ACTIVE_DATASET, 'report_dir': relative,
           'report': relative + '/' + ident + '_photo_report.json',
           'progress': relative + '/' + ident + '_photo_progress.jsonl',
           'limit': max(0, int(body.get('limit') or 0)), 'ref': ref,
           'no_rotate': bool(body.get('no_rotate')) or bool(general), 'general':bool(general), 'stop_requested': False}
    _qc_job = job
    ds_store.atomic_json(Path(ACTIVE_DATASET) / '.project' / 'qc_live.json', _qc_safe(job))
    threading.Thread(target=_qc_runner, args=(job,), daemon=True).start()
    return _qc_safe(job)


def _assert_deletable():
    if _dataset_busy(ACTIVE_DATASET):
        raise ValueError('训练、截图或打标任务执行中，不能删除成品；请先停止相关任务')
    cleanup.recover(Path(ACTIVE_DATASET))


def _relative_images(values):
    if not isinstance(values, list):
        raise ValueError('图片列表无效')
    result = []
    for value in values:
        if not isinstance(value, str):
            raise ValueError('图片路径无效')
        path = Path(_resolve_fs(value))
        if not ds_store.within(Path(ACTIVE_DATASET), path):
            raise ValueError('只能删除当前数据集的成品')
        result.append(path.relative_to(Path(ACTIVE_DATASET)).as_posix())
    return result


# ---------------- HTTP ----------------

PAGE = r"""<!DOCTYPE html><html lang="zh"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Z-Image LoRA 训练台</title>
<style>
body{font-family:"Microsoft YaHei",sans-serif;background:#14161c;color:#e8eaf0;margin:0;padding:24px 16px}
.wrap{max-width:1100px;margin:0 auto}
h1{font-size:22px;margin:0 0 4px}h2{font-size:17px;border-bottom:1px solid #333;padding-bottom:6px;margin:20px 0 10px}
.sub{color:#9aa0b0;font-size:13px;margin-bottom:12px}
.card{background:#1e212b;border:1px solid #333a4a;border-radius:8px;padding:16px;margin:16px 0}
.stepper{display:flex;gap:8px;flex-wrap:wrap;margin:12px 0 4px}
.step{background:#232836;border:1px solid #333a4a;color:#c8cdd8;border-radius:8px;padding:9px 14px;font-size:15px;cursor:pointer;margin:0}
.step .n{display:inline-block;min-width:22px;height:22px;line-height:22px;text-align:center;border-radius:50%;background:#3a4152;color:#fff;font-size:13px;margin-right:6px}
.step.active{background:#2f6fed;border-color:#2f6fed;color:#fff}
.step.active .n{background:#fff;color:#2f6fed}
.step.done{border-color:#2f6fed}
table{border-collapse:collapse;width:100%;font-size:14px}
th,td{border:1px solid #333a4a;padding:6px 8px;text-align:left}
th{background:#262b38}
button{background:#2f6fed;border:0;color:#fff;border-radius:6px;padding:8px 16px;font-size:15px;cursor:pointer;margin:4px 4px 4px 0}
button.big{font-size:17px;padding:12px 28px}button.stop{background:#c0392b}button.ghost{background:#3a4152}
button.sm{padding:4px 9px;font-size:13px;margin:2px 2px 2px 0}
.btnrow{white-space:nowrap;margin:2px 0}
button:disabled{background:#555;cursor:default}
input,select,textarea{background:#0f1117;color:#e8eaf0;border:1px solid #333a4a;border-radius:5px;padding:6px;font-size:14px}
textarea{width:100%;box-sizing:border-box;margin:2px 0}
.row{display:flex;gap:12px;flex-wrap:wrap}.row>div{flex:1;min-width:180px}.row select,.row input{max-width:100%;box-sizing:border-box}details.en-fields{margin:4px 0;padding:4px;border:1px solid #333a4a}
.st-queued{color:#f0c040}.st-running{color:#40d080}.st-done{color:#40a0f0}.st-failed{color:#f06060}.st-stopped{color:#999}
#logbox{background:#0a0c10;border:1px solid #333a4a;border-radius:6px;padding:8px;height:300px;overflow-y:scroll;font-family:Consolas,monospace;font-size:12.5px;white-space:pre-wrap}
.warn{color:#f0c040}.ok{color:#40d080}.muted{color:#9aa0b0;font-size:13px}
.ivedit textarea{font-size:15px}
.ivedit input{font-size:14px}
.ivedit label{font-size:14.5px}
.gal{display:grid;grid-template-columns:repeat(auto-fill,minmax(170px,1fr));gap:10px;margin-top:8px}
.gcard{background:#14161c;border:1px solid #333a4a;border-radius:8px;padding:6px;position:relative;font-size:12px}
.gcard img{width:100%;border-radius:5px;display:block;cursor:pointer}
.gcard input[type=checkbox]{position:absolute;top:8px;left:8px;width:18px;height:18px}
.badge{display:inline-block;border-radius:4px;padding:1px 7px;font-size:12px;margin:3px 0}
.b-keep{background:#123f2a;color:#40d080}.b-review{background:#4a3a10;color:#f0c040}.b-drop{background:#4a1a1a;color:#f06060}.b-na{background:#333a4a;color:#9aa0b0}
.gmeta{color:#9aa0b0;font-size:11.5px;line-height:1.5;word-break:break-all}
.modal{position:fixed;top:0;left:0;width:100%;height:100%;background:rgba(0,0,0,.6);z-index:90;display:none}
.mbox{background:#1e212b;border:1px solid #333a4a;border-radius:10px;padding:20px;max-width:440px;margin:15% auto}
.fsrow{padding:9px 10px;font-size:15px;border-bottom:1px solid #2a2f3d;line-height:1.4}
.fsrow a{color:#e8eaf0;text-decoration:none;display:flex;align-items:center;gap:10px}
.fsrow a:hover{background:#2f6fed;color:#fff;border-radius:6px}
.fsrow img{width:56px;height:56px;object-fit:cover;border-radius:6px;flex:none}
.fsrow .muted{font-size:12.5px}
label{font-size:14px}
.gcard input[data-s]{position:static;width:18px;height:18px;vertical-align:middle}
.gcard input.pick-image{position:static;width:16px;height:16px;margin-right:6px;vertical-align:middle}
</style></head><body>
<div class="wrap">
<h1>Z-Image LoRA 训练台（离线）</h1>
<div><a href="/help/training" target="_blank" rel="noopener">使用说明与训练参数 ↗</a> <span id="power_status" class="muted">任务防休眠：空闲</span></div>
<div class="card"><label><b>工作区</b><br><input id="workspace" size="42" placeholder="首次选择后自动记住本机工作区"></label>
<button class="ghost" onclick="openPicker('workspace','dir')">浏览…</button>
<button onclick="chooseWorkspace()">打开工作区</button><span id="workspace_msg" class="muted"></span></div>
<div class="sub">选片 → 截图 → 打标 → 审查 → 训练 → 测试，一条龙。CPU 体检独立运行；GPU 队列逐项接力；训练产物回到数据集文件夹 training/任务名/。 <span id="apispin" style="display:none;color:#40d080">● 执行中…</span></div>
<div class="card"><b>一键流程（测试版）</b>：<input id="auto_source" size="30" placeholder="原图目录"> <button class="ghost" onclick="openPicker('auto_source','dir')">浏览…</button> <input id="auto_trigger" size="14" placeholder="触发词"> <button onclick="startPipeline()">一键选片、截图、打标并训练</button><div class="muted">只处理空数据集；自动采用 keep、优先 4B NF4（未安装时使用 8B NF4）和默认训练参数，生成的标注未经人工审查。需要完整模型和训练环境。</div></div>
<div class="card" style="margin-top:0"><label><b>工作数据集</b>（全流程默认落这里，可改）<br><select id="wd_existing" onchange="chooseDatasetFromList()"><option value="">选择已有数据集</option></select> <input id="f_workdir" size="20" placeholder="输入名称可新建"></label>
<button class="ghost" onclick="saveWorkdir()">设为工作集</button>
<span id="wd_msg" class="muted"></span>
<span class="muted">选片复制/体检报告/截图产出默认进这里；打标审查自动列它的子目录；训练下拉框出现需有成品子目录。</span></div>
<div class="stepper" id="tabs">
<button class="step" id="tabbtn-qc" onclick="showTab('qc')"><span class="n">1</span>选片体检</button>
<button class="step" id="tabbtn-crop" onclick="showTab('crop')"><span class="n">2</span>截图</button>
<button class="step" id="tabbtn-caption" onclick="showTab('caption')"><span class="n">3</span>打标</button>
<button class="step" id="tabbtn-review" onclick="showTab('review')"><span class="n">4</span>审查</button>
<button class="step" id="tabbtn-train" onclick="showTab('train')"><span class="n">5</span>训练</button>
<button class="step" id="tabbtn-test" onclick="showTab('test')"><span class="n">6</span>测试生成</button>
</div>
<div id="tab-train">
<h2>1. 选数据集文件夹</h2>
<div class="card"><label>数据集（自动列出带 dataset 的文件夹，长期用；新的以后载入即可）：<br>
<select id="ds_sel" onchange="selDS()" style="min-width:320px"></select></label>
<span id="ds_info" class="muted"></span>
<div style="margin-top:6px"><label>载入新路径：<input id="f_custom" size="40" placeholder="例如：dataset_example 或 D:\example\dataset_example"></label>
<button class="ghost" onclick="openPicker('f_custom','dir')">浏览…</button>
<button class="ghost" onclick="loadCustom()">载入该路径</button>
<span id="custom_msg" class="muted"></span></div>
<div class="muted">相对路径视为当前工作区下；绝对路径也可。载入后进下拉框并自动选中，输出回到该文件夹下的 training/任务名/。</div></div>

<h2>2. 参数与验证图</h2>
<p><a href="/help/training" target="_blank" rel="noopener">训练参数说明：效果、速度、显存与 16 GB 推荐设置 ↗</a></p>
<div class="card"><div class="row">
<div><label>任务名<br><input id="f_name" size="22"></label></div>
<div><label>总步数<br><input id="f_steps" type="number" value="2500" min="25" step="50" style="width:100px"></label></div>
<div><label>每 N 步存档+出图<br><input id="f_save" type="number" value="250" min="25" step="25" style="width:80px"></label></div>
<div><label>分辨率<br><select id="f_res"><option value="768+1024">768+1024</option><option value="512+768">512+768</option><option value="512+768+1024" selected>512+768+1024</option></select></label></div>
<div><label>学习率<br><select id="f_lr"><option value="1e-4" selected>1e-4（默认）</option><option value="5e-5">5e-5（烧糊/过拟合时用）</option></select></label></div>
<div><label>LoRA rank<br><select id="f_rank"><option value="16" selected>16（默认/省显存）</option><option value="24">24</option><option value="32">32（容量更大，需对比）</option></select></label></div>
<div><label>梯度累积<br><select id="f_accum"><option value="1" selected>1（默认）</option><option value="2">2（每步处理更多样本）</option><option value="4">4（计算更多，效果需对比）</option></select></label></div>
</div>
<div id="subfolders" style="margin-top:8px"></div>
<div class="muted">验证图默认 4 张：全身站姿 / 全身坐姿 / 半身 / 脸部特写（768×1024，种子42起按张累加）。每张的“名称”就是输出文件名（后面自动跟步数），可改名、可改提示词，不够点“增加一张”，多了可删：</div>
<div id="prompts"></div>
<div><button class="ghost" onclick="addPrompt()">＋ 增加一张验证图</button></div>
<div><button onclick="previewCfg()">预览生成的配置</button><button id="btn_prevtoggle" class="ghost" style="display:none" onclick="togglePreview()">收起预览</button><button class="ghost" onclick="addJob()">加入队列</button></div>
<div id="prevwrap" style="display:none"><pre id="preview" class="muted" style="white-space:pre-wrap"></pre></div>
</div>
</div><!-- /tab-train -->
<div id="tab-qc" style="display:none">
<h2>选片体检（只读，不碰原图）</h2>
<div class="card"><div class="row">
<div><label>拍摄原图目录<br><input id="q_src" size="30" placeholder="如 example_photos"></label> <button class="ghost" onclick="openPicker('q_src','dir')">浏览…</button></div>
<div><label>参考脸（算像不像，可空）<br><input id="q_ref" size="30" placeholder="如 dataset\15_mychar_face\001.jpg"></label> <button class="ghost" onclick="openPicker('q_ref','file')">浏览…</button></div>
<div><label>只跑前N张（0=全部）<br><input id="q_limit" type="number" value="0" min="0" style="width:80px"></label></div>
<div><label><br><input id="q_norot" type="checkbox"> 关自动旋转（更快）</label></div>
</div>
<div><button id="qc_start" onclick="taskQc()">开始体检</button> <button id="qc_stop" class="ghost" style="display:none" onclick="stopQc()">停止体检</button> <span id="qc_live_status" class="muted">CPU 独立执行，可与 GPU 任务同时运行，结果逐张显示。</span></div>
<div class="muted">逐张输出：EXIF校正/四角度找正/脸宽/清晰度/亮度/多脸/性别/与参考脸相似度 → keep/review/drop。</div></div>
<div class="card"><div><b>体检报告画廊</b>
<button class="ghost" onclick="loadReports()">加载体检报告</button> <button class="ghost" onclick="QCID='';QCCURSOR=0;pollQc()">查看当前体检</button>
<select id="qc_rep" style="min-width:260px" onchange="showReport()"></select>
<span id="qc_summary" class="muted"></span></div>
<div style="margin:6px 0">
<button class="ghost" onclick="galCheck(true)">全选</button>
<button class="ghost" onclick="galCheck(false)">全不选</button>
<button class="ghost" onclick="galCheck(null)">只选keep/review</button>
<button class="ghost" onclick="galCheck('keep')">只选keep</button>
<button onclick="doCopy()">一键复制选中</button>
<button class="ghost" onclick="excludeQc()">排除选中（保留源图）</button>
<span id="gal_count" class="muted"></span></div>
<!-- qc-gallery-panel --><div id="gallery" class="gal"></div>
<div style="margin-top:8px"><label>复制到数据集<br><input id="cp_dst" size="18" placeholder="如 dataset_example"></label>
<button onclick="doCopy()">一键复制选中</button>
<span id="cp_msg" class="muted"></span></div>
<div class="muted">默认勾选 keep/review；边体检边选择，复制仅处理点击时已选的图片。保留原格式，追加编号到“待截图”，完全相同内容自动去重。源目录永久只读，“待截图”只追加。</div></div>
</div>
<div id="tab-crop" style="display:none">
<h2>截图（全身+脸部自动裁）</h2>
<div class="card"><div class="row">
<div><label>原图目录<br><input id="c_src" size="26"></label> <button class="ghost" onclick="openPicker('c_src','dir')">浏览…</button></div>
<div><label>输出数据集名<br><input id="c_out" size="18" placeholder="如 dataset_example"></label></div>
<div><label>子目录前缀组<br><input id="c_stem" size="12" placeholder="如 mychar"></label></div>
<div><label>桶目标面积<br><select id="c_area"><option value="1048576" selected>1024²（质量向）</option><option value="393216">512×768（省显存）</option></select></label></div>
<div><label>裁剪比例<br><select id="c_orientation"><option value="person">尝试识别人物方向</option><option value="auto">按原图方向</option><option value="portrait">竖幅</option><option value="landscape">横幅</option></select></label></div>
<div><label>黑名单(逗号分隔)<br><input id="c_skip" size="20"></label></div>
<div><label>只跑前N张<br><input id="c_limit" type="number" value="0" min="0" style="width:80px"></label></div>
</div>
<div><button onclick="taskCrop()">开始截图</button></div>
<div class="muted">人物识别结果仅供参考；识别不确定时按原图方向处理，请逐张复核。</div></div>
<div class="card"><div><b>截图报告画廊</b>
<button class="ghost" onclick="loadCropReport()">加载截图报告</button>
<span id="cr_summary" class="muted"></span></div>
<div style="margin:6px 0">
<button class="ghost" onclick="cropCheck(true)">全确认</button>
<button class="ghost" onclick="cropCheck(false)">全取消确认</button>
<button class="ghost" onclick="toggleCropFaces()">收起／展开脸部</button>
<span class="muted">普通截图只追加新图；主动删除的成品保持删除状态，原片保留。</span>
<span id="cr_count" class="muted"></span></div>
<div id="bulk_crop"></div><div id="cropgal" class="gal"></div>
<div class="muted">绿勾=已确认；旋转/重裁自动先备份；回退恢复最近一次备份。确认进度保存在 _crop_confirm.json。</div></div>
</div>
<div id="tab-caption" style="display:none">
<h2>逐图打标（全身 / 脸部，中英双版）</h2>
<div class="card"><div class="row">
<div><label>图片目录<br><input id="v_dir" size="26"></label> <button class="ghost" onclick="openPicker('v_dir','dir')">浏览…</button><br><span class="muted">或从工作集选：</span><select id="v_sub" onchange="subFill('v')" style="max-width:280px"></select></div>
<div><label>触发词<br><input id="v_trig" size="16" placeholder="如 mychar"></label></div>
<div><label>精度模型<br><select id="v_model"><option value="8b-int8">8B INT8</option><option value="8b-nf4" selected>8B NF4（16GB 默认）</option><option value="4b-nf4">4B NF4（本机小显存版）</option></select></label></div>
<div><label>长边上限<br><select id="v_maxside"><option value="768">768（快速）</option><option value="1024" selected>1024（默认，又快又准）</option><option value="2048">2048（抠细节时）</option><option value="0">原图（慢）</option></select></label></div>
<div><label>只跑前N张<br><input id="v_limit" type="number" value="0" min="0" style="width:80px"></label></div>
<div><label><br><input id="v_redo" type="checkbox"> 重打已有（默认跳过已打好的，断点续打）</label></div>
</div>
<div><button class="ghost" onclick="openCaptionPrompts()">设置打标提示词</button> <span id="caption_prompt_name" class="muted"></span></div>
<div><button onclick="taskCaption()">当前目录自动打标</button> <button onclick="taskFaceCaption()">一键打标全部脸部</button> <button class="ghost" onclick="captionToReview()">审查并全部写入</button></div>
<div class="muted">脸部按钮处理当前工作集的全部 face 目录，逐张看裁剪图，不默认微笑或看镜头。沿用所选模型；打标后在审查页生成同名 txt。默认保留已有可读标注；勾选重打会先备份，并清除确认标记。</div></div>
<div class="card"><div><b>打标结果画廊</b>
<button class="ghost" onclick="loadCapGal()">加载打标结果</button>
<span id="cap_summary" class="muted"></span></div>
<div>整批翻译范围 <select id="cap_translate_scope"><option value="folder">当前图片目录</option><option value="workset">整个工作集（全身+脸部）</option></select> <select id="cap_mtmodel"></select> <button class="ghost" onclick="batchCaptionTranslate()">按已保存中文整体重译英文</button><span class="muted">先保存中文；覆盖原英文，完成后重新加载结果，再审查写入 txt。</span></div>
<label><input type="checkbox" id="cap_spatial" onchange="renderCapGal()">只看包含左右描述的标注（需人工配图复核）</label><div id="bulk_caption"></div><div id="capgal" class="gal"></div>
<div class="muted">绿勾=已确认（存 _caption_confirm.json）；服装行蓝底。点“改”直接改这张的中英文；单张重打点“重打”。</div></div>
<div class="card"><div><b>高级：手动删词（不建议用于自然语言）</b>（默认严格整词匹配：英文按词边界、中文按精确短语）：<br>
<input id="c_terms" size="44" placeholder="如 裙子,hat（逗号分隔）">
<button class="ghost" onclick="fillGlossary('c_terms')">填入全部服装词</button>
<label><input type="radio" name="c_mode" value="strict" checked> 严格</label>
<label><input type="radio" name="c_mode" value="regex"> 正则</label>
<button class="ghost" onclick="capDelTerms(false)">预览影响</button>
<button onclick="if(confirm('确定删除？已自动备份。'))capDelTerms(true)">一键删除</button>
<span id="c_delmsg" class="muted"></span></div>
<pre id="c_preview" class="muted" style="white-space:pre-wrap;max-height:260px;overflow-y:auto"></pre>
<div class="muted">删词组请填完整短语（如 bucket hat 别只填 hat，否则剩半截词）。作用于上方“图片目录”整个文件夹。</div></div>
</div>
<div id="tab-review" style="display:none">
<h2>审查与整批写入（保留原意，自动备份）</h2>
<div class="card"><div class="row">
<div><label>目录<br><input id="r_dir" size="26"></label> <button class="ghost" onclick="openPicker('r_dir','dir')">浏览…</button><br><span class="muted">或从工作集选：</span><select id="r_sub" onchange="subFill('r')" style="max-width:280px"></select></div>
<div><label>触发词<br><input id="r_trig" size="14"></label></div>
<div><label>服装绑定<br><select id="r_bind"><option value="on" selected>ON（省略服装清单，保留动作对象）</option><option value="off">OFF（可换装）</option></select></label></div>
</div>
<div>
<button class="ghost" onclick="revScan()">① 词表速审</button>
<button class="ghost" onclick="revContra()">② 矛盾审查</button>
<button class="ghost" onclick="taskReview('aireview')">③ AI审查（占显存，进队列）</button>
<span id="rev_ai_note" class="muted"></span>
<select id="r_model"><option value="8b-int8" selected>8B INT8</option><option value="8b-nf4">8B NF4</option><option value="4b-nf4">4B NF4</option></select>
<select id="r_scope"><option value="folder">当前图片目录</option><option value="workset">整个工作集（全身+脸部）</option></select><button class="ghost" onclick="revMerge()">④ 加载整批最终文本</button>
<select id="r_lang"><option value="cn" selected>写入中文</option><option value="en">写入英文</option></select>
<button id="r_write" disabled onclick="revWriteAll()">已全部审查，一键全部写入</button>
<button class="ghost" onclick="revAiResult()">看AI审查结果</button>
</div>
<div id="bulk_review"></div><div id="rev_out" style="margin-top:8px"></div>
<div class="muted">④展示每张图片、已有 txt 和最终文本；可直接修改最终文本。写入时不做词表猜测或删词，旧 txt 自动备份。③仅检查文本，不能确认文字是否符合图片。</div>
<hr>
<div><b>高级：手动删词（不建议用于自然语言）</b>（默认严格整词匹配：英文按词边界、中文按精确短语）：<br>
<input id="r_terms" size="44" placeholder="如 裙子,hat（逗号分隔）">
<button class="ghost" onclick="fillGlossary('r_terms')">填入全部服装词</button>
<label><input type="radio" name="r_mode" value="strict" checked> 严格</label>
<label><input type="radio" name="r_mode" value="regex"> 正则</label>
<button class="ghost" onclick="taskDelTerms(false)">预览影响</button>
<button onclick="if(confirm('确定删除？已自动备份。'))taskDelTerms(true)">一键删除</button>
<pre id="r_preview" class="muted" style="white-space:pre-wrap;max-height:260px;overflow-y:auto"></pre></div>
<div class="muted">提示：删“hat”会剩“bucket”这类半截词——删词组请填完整短语（如 bucket hat），删完抽查两张。</div>
</div>
</div>
<div id="tab-test" style="display:none">
<h2>测试生成（ComfyUI）</h2>
<div class="card"><div class="row">
<div><label>ComfyUI 地址<br><input id="t_addr" size="24" value="http://127.0.0.1:8188"></label>
<button class="ghost" onclick="saveAddr()">保存地址</button></div>
<div><label>Ollama 地址（翻译用）<br><input id="o_addr" size="24" value="http://127.0.0.1:11434"></label>
<button class="ghost" onclick="saveAddr()">保存地址</button></div>
<div><label>LoRA（各output下）<br><select id="t_lora" style="min-width:280px"></select></label>
<button class="ghost" onclick="loadLoras()">刷新列表</button></div>
</div>
<div><label>提示词<br><textarea id="t_prompt" rows="2" placeholder="如 mychar，脸部特写，柔光，注视镜头"></textarea></label></div>
<div class="row">
<div><label>步数<br><input id="t_steps" type="number" value="8" min="1" max="50" style="width:70px"></label></div>
<div><label>种子<br><input id="t_seed" type="number" value="42" style="width:90px"></label></div>
<div><label>LoRA权重<br><input id="t_strength" type="number" value="0.9" min="0" max="1.5" step="0.05" style="width:70px"></label></div>
</div>
<div><button onclick="taskTest()">开始出图</button></div>
<div class="muted">LoRA 必须已拷到 ComfyUI 的 models\loras 下（含子目录）。默认 Z-Image-Turbo 工作流，图存到该 LoRA 同级的 test_out/，日志里给路径。</div></div>
<!-- evaluation-panel -->
</div>

<h2>3. 跨工作集队列</h2><div class="muted">可在执行中切换工作集并继续排队；按加入顺序逐个执行，最新记录在上。停止及清理作用于全部已载入工作集。</div>
<div class="card"><div>
<button class="big" id="btn_start" onclick="startQ()">▶ 开始执行队列</button>
<button class="big stop" onclick="stopQ()">■ 停止</button>
<button class="ghost" onclick="clearDone()">清除全部工作集已结束记录</button>
<button class="ghost" onclick="refreshAll()">刷新</button>
<span id="runstate" class="muted"></span></div>
<table><thead><tr><th>任务</th><th>类型</th><th>数据集/目标</th><th>步数</th><th>状态</th><th>操作</th></tr></thead>
<tbody id="qbody"></tbody></table><div id="queue_warning" class="muted"></div><div id="qpages" class="muted"></div></div>

<h2>4. 运行日志</h2>
<div class="card"><div><label>看哪个任务：<select id="logsel" onchange="loadLog()"></select></label>
<button class="ghost" onclick="openOut()">打开该任务输出文件夹</button>
<button class="ghost" onclick="refreshQ().then(()=>loadLog())">刷新状态+日志</button>
<span id="logtime" class="muted"></span> <span class="muted">（日志约每5分钟自动刷一次，每行自带时间）</span></div>
<div id="logbox">（选择任务后显示日志尾部，约每5分钟自动刷新）</div></div>
<div class="muted" style="margin:16px 0 8px">界面版本 <span id="guiver">…</span>（如果功能和说的不一样，先对这个号）</div>

<script>
let DS=[], SEL=null, Q=[], RUNNING=false, CURPROMPTS=[], CURNAMES=[];
let WORKDIR='', SUGGESTED='', WD_INIT=false, VIEW_EPOCH=0;
let WORKSPACE_READY=false, QPAGE=1; const QPAGE_SIZE=10;
function resetDatasetView(){VIEW_EPOCH++;if(typeof evalReset==='function')evalReset();capHide();ivHide();rcHide();cpModalHide();QCLIVE=false;QCSRC='';CAPDIR='';CRROOT='';CRCONF={};document.getElementById('qc_start').disabled=false;document.getElementById('qc_stop').style.display='none';document.getElementById('qc_live_status').textContent='';QCID='';QCCURSOR=0;QCREP=null;CRREP=null;CAPDAT=null;REVIEWPLAN=null;Object.values(SELECTIONS).forEach(x=>x.clear());['gallery','cropgal','capgal','rev_out'].forEach(id=>document.getElementById(id).innerHTML='');document.getElementById('r_write').disabled=true;}
async function chooseWorkspace(){let r=await api('/api/workspace','POST',{path:val('workspace')});if(r.error){alert(r.error);return;}
resetDatasetView();WORKSPACE_READY=true;WD_INIT=false;WORKDIR='';document.getElementById('f_workdir').value='';document.getElementById('c_src').value='';
document.getElementById('workspace_msg').textContent='已打开：'+r.path+'；请选择或新建工作数据集';await refreshAll();}
const KINDNAME={train:'训练',qc:'选片体检',crop:'截图',caption:'打标',review:'审查',comfytest:'测试生成',evaluation:'结果比较',translate:'整批中译英',pipeline:'一键流程'};
function showTab(t){['qc','crop','caption','review','train','test'].forEach(k=>{
document.getElementById('tab-'+k).style.display=(k===t?'block':'none');
document.getElementById('tabbtn-'+k).className='step'+(k===t?' active':'');});
if(t==='test'){loadSettings();loadLoras();evalInit();}
if(t==='caption'){refreshCaptionPromptName();loadSubdirs('v').then(()=>loadCapGal(true));}
if(t==='review')loadSubdirs('r');
if(t==='crop'){fillCropDefault();loadCropReport(true);}
}
let APIN=0;
function apiSpin(){let el=document.getElementById('apispin');if(el)el.style.display=APIN>0?'inline':'none';}
async function apiRaw(p,m,b){let o={method:m||'GET',headers:{'Content-Type':'application/json'}};if(b)o.body=JSON.stringify(b);
let r=await fetch(p,o);return r.json();}
async function api(p,m,b){APIN++;apiSpin();try{return await apiRaw(p,m,b);}finally{APIN--;apiSpin();}}
function esc(s){return String(s).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/"/g,'&quot;').replace(/'/g,'&#39;');}
function sq(s){return String(s).replace(/\\/g,'\\\\').replace(/'/g,"\\'");}
async function chooseDatasetFromList(){let v=val('wd_existing');if(!v)return;document.getElementById('f_workdir').value=v;await saveWorkdir();}
async function refreshDS(){let epoch=VIEW_EPOCH;let d=await api('/api/datasets');if(epoch!==VIEW_EPOCH)return;let all=d.roots||[];SUGGESTED=d.suggested_workdir||'';
let s=document.getElementById('wd_existing');s.innerHTML='<option value="">选择已有数据集</option>';
all.forEach(x=>{let o=document.createElement('option');o.value=x.root;o.textContent=x.root;s.appendChild(o);});
if(WORKDIR)s.value=WORKDIR;DS=WORKDIR?all.filter(x=>x.root===WORKDIR):all;renderDS(0);}
async function initWorkdir(){let s=await api('/api/settings');let w=(s.workdir||'').trim()||SUGGESTED;
if(!WD_INIT){document.getElementById('f_workdir').value=w;document.getElementById('cp_dst').value=w;document.getElementById('c_out').value=w;WD_INIT=true;}
WORKDIR=document.getElementById('f_workdir').value.trim()||SUGGESTED;
fillCropDefault();
document.getElementById('wd_msg').textContent=WORKDIR?('当前工作集：'+WORKDIR):'';}
function fillCropDefault(){let w=document.getElementById('f_workdir').value.trim();let c=document.getElementById('c_src');
if(w&&c&&!c.value.trim())c.value=w+'/待截图';}
async function saveWorkdir(){let w=val('f_workdir');if(!w){alert('先填工作数据集名');return;}
let r=await api('/api/settings','POST',{workdir:w});if(r.error){alert(r.error);return;}
if(WORKDIR!==w)resetDatasetView();
WORKDIR=w;document.getElementById('cp_dst').value=w;document.getElementById('c_out').value=w;
document.getElementById('c_src').value=w+'/待截图';
document.getElementById('wd_msg').textContent='已设为工作集：'+w;refreshCaptionPromptName();loadSubdirs('v');loadSubdirs('r');refreshAll();}
async function loadSubdirs(p){let epoch=VIEW_EPOCH;let root=document.getElementById('f_workdir').value.trim();if(!root)return;
let previous=val(p+'_dir').replace(/\\/g,'/').split('/').pop();
let d=await api('/api/subdirs?root='+encodeURIComponent(root));if(epoch!==VIEW_EPOCH)return;let s=document.getElementById(p+'_sub');
if(!s)return;s.innerHTML=d.subdirs.map(x=>'<option value="'+esc(x.name)+'">'+esc(x.name+'（'+x.images+'张）')+'</option>').join('')||'<option value="">（工作集下暂无图片子目录）</option>';
if(d.subdirs.some(x=>x.name===previous))s.value=previous;
subFill(p);}
function subFill(p){let s=document.getElementById(p+'_sub');let root=document.getElementById('f_workdir').value.trim();
if(s&&s.value)document.getElementById(p+'_dir').value=root+'/'+s.value;}
function dsLabel(r){if(r.empty)return r.root+' ['+r.lang_label+']（空：尚无图片子目录，先选片复制+截图）';
return r.root+' ['+r.lang_label+'] '+r.images+'张 '+r.trigger+(r.trigger_ok?'':'（触发词不统一！）');}
function renderDS(sel){let s=document.getElementById('ds_sel');
s.innerHTML=DS.map((r,i)=>'<option value="'+i+'">'+esc(dsLabel(r))+'</option>').join('')||'<option value="">（无可用数据集）</option>';
if(sel>=DS.length)sel=DS.length-1;if(sel<0)sel=0;s.value=String(sel);selDS();}
async function loadCustom(){let p=document.getElementById('f_custom').value.trim();if(!p)return;
let m=document.getElementById('custom_msg');m.textContent='载入中…';
let d=await api('/api/datasets?custom='+encodeURIComponent(p));
if(d.error){m.textContent='载入失败：'+d.error;return;}
let info=d.roots[0],ix=DS.findIndex(r=>r.root===info.root);
if(ix>=0)DS[ix]=info;else DS.push(info);
m.textContent='已载入：'+info.root+'（'+info.images+'张）';renderDS(DS.length-1);}
function selDS(){let s=document.getElementById('ds_sel');SEL=DS[+(s.value||0)];if(!SEL)return;
document.getElementById('ds_info').textContent=SEL.folders.map(f=>f.name+' '+f.images+'张'+(f.is_face?'(脸)':'')).join(' ｜ ');
syncTaskName();renderPrompts(SEL.prompts, defaultNames(SEL.lang));renderFolders();}
function syncTaskName(){document.getElementById('f_name').value=SEL.root+'_'+document.getElementById('f_steps').value+'步';}
function defaultNames(lang){return lang==='cn'?['全身站姿','全身坐姿','半身','脸部特写']:['standing','sitting','upper','closeup'];}
function promptRow(p,nm,i,n){return '<div>名称 <input class="pname" size="12" value="'+esc(nm)+'"> <button class="ghost" '+(n<=1?'disabled':'')+' onclick="delPrompt('+i+')">删</button><br><textarea class="prow" rows="2">'+esc(p)+'</textarea></div>';}
function renderPrompts(plist,nlist){CURPROMPTS=plist.slice(0,10);CURNAMES=(nlist||[]).slice(0,10);
while(CURNAMES.length<CURPROMPTS.length)CURNAMES.push(picName(CURNAMES.length));
let h='';CURPROMPTS.forEach((p,i)=>h+=promptRow(p,CURNAMES[i],i,CURPROMPTS.length));
document.getElementById('prompts').innerHTML=h;}
function picName(i){let cn=SEL&&SEL.lang==='cn';return (cn?'验证图':'pic')+(i+1);}
function newPromptTpl(){let t=SEL&&SEL.trigger_ok?SEL.trigger:'mychar';
return SEL&&SEL.lang==='cn'?(t+' 全身，自然光，写实照片'):(t+', full-body photo, natural light, photorealistic');}
function syncFromDOM(){CURPROMPTS=getPromptsRaw();CURNAMES=getNamesRaw();
while(CURNAMES.length<CURPROMPTS.length)CURNAMES.push(picName(CURNAMES.length));}
function addPrompt(){syncFromDOM();if(CURPROMPTS.filter(s=>s).length>=10){alert('最多10张');renderPrompts(CURPROMPTS,CURNAMES);return;}CURPROMPTS.push(newPromptTpl());CURNAMES.push(picName(CURPROMPTS.length-1));renderPrompts(CURPROMPTS,CURNAMES);}
function delPrompt(i){syncFromDOM();if(CURPROMPTS.length<=1){renderPrompts(CURPROMPTS,CURNAMES);return;}CURPROMPTS.splice(i,1);CURNAMES.splice(i,1);renderPrompts(CURPROMPTS,CURNAMES);}
function getPrompts(){return getPromptsRaw().filter(s=>s);}
function getPromptsRaw(){return [...document.querySelectorAll('.prow')].map(t=>t.value.trim());}
function getNamesRaw(){return [...document.querySelectorAll('.pname')].map(t=>t.value.trim());}
function trigCell(f){
if(f.has_trigger)return esc(f.trigger)+(f.odd?' <span class="warn">（与本组不一致）</span>':'');
if(f.vlm_json)return '<span class="warn" title="已有 '+f.vlm_json+' 个 .vlm.json，但还没合并成 caption .txt。&#10;触发词不是"设置"出来的：打标页填的触发词只写进 .vlm.json。&#10;去「审查」页点 ④加载整批最终文本并一键写入，才会生成 .txt，触发词随之自动识别。">待合并</span>'
+(f.vlm_json?' <span class="muted">('+f.vlm_json+' 个 .vlm.json)</span>':'');
return '<span class="warn" title="这个子文件夹里既没有 caption .txt，也没有 .vlm.json。&#10;先走「截图」→「打标」，再「审查」页做 整批写入。">无触发词</span>';
}
function renderFolders(){let h='<table><tr><th>用</th><th>子文件夹</th><th>张数</th><th>触发词</th><th>循环数</th></tr>';
SEL.folders.forEach((f,k)=>{h+='<tr><td><input type="checkbox" id="inc'+k+'"'+(f.include_default?' checked':'')+'></td><td>'+esc(f.name)+'</td><td>'+f.images+'</td><td>'+trigCell(f)+'</td><td><input id="rep'+k+'" type="number" value="'+f.repeat_default+'" min="1" max="20" style="width:60px"></td></tr>';});
document.getElementById('subfolders').innerHTML=h+'</table>';}
function collect(){if(!SEL){alert('先选个数据集');return null;}
let reps={},ok=false;SEL.folders.forEach((f,k)=>{if(document.getElementById('inc'+k).checked){reps[f.name]=+document.getElementById('rep'+k).value;ok=true;}});
if(!ok){alert('至少勾一个子文件夹');return null;}
return {dataset:SEL.root,name:document.getElementById('f_name').value.trim()||(SEL.root+'_train'),
steps:+document.getElementById('f_steps').value,save_every:+document.getElementById('f_save').value,
resolution_label:document.getElementById('f_res').value,lr:document.getElementById('f_lr').value,
rank:+document.getElementById('f_rank').value,accum:+document.getElementById('f_accum').value,
repeats:reps,prompts:getPrompts(),sample_names:getNamesRaw()};}
async function addJob(){let b=collect();if(!b)return;let r=await api('/api/add','POST',b);if(r.needs_confirmation){if(!confirm(r.message+'\n'+r.pending.slice(0,5).join('\n')))return;r=await api('/api/add','POST',{...b,allow_unconfirmed:true});}if(r.error)alert(r.error);refreshQ();}
async function previewCfg(){let b=collect();if(!b)return;let r=await api('/api/preview','POST',b);
document.getElementById('preview').textContent=r.yaml||r.error;
document.getElementById('prevwrap').style.display='block';
document.getElementById('btn_prevtoggle').style.display='';}
function togglePreview(){let w=document.getElementById('prevwrap'),b=document.getElementById('btn_prevtoggle');
if(w.style.display==='none'){w.style.display='block';b.textContent='收起预览';}else{w.style.display='none';b.textContent='展开预览';}}
async function startPipeline(){if(!confirm('将自动选 keep、截图、生成并写入未经人工审查的标注，然后开始训练。确认继续？'))return;let r=await api('/api/pipeline','POST',{source:val('auto_source'),trigger:val('auto_trigger')});if(r.error){alert(r.error);return;}let start=await api('/api/start','POST',{});if(start.error&&start.error!=='已经在跑了')alert(start.error);refreshQ();}
async function taskAdd(kind,params,auto){let r=await api('/api/task/add','POST',Object.assign({kind},params));
if(r.error){alert(r.error);return;}
if(auto){let s=await api('/api/start','POST',{});if(s.error&&s.error!=='已经在跑了')alert(s.error);
else if(window.frameElement&&parent.V2)parent.V2.queueNotice(s.error?'已加入队列，等待前面的任务。':'已加入队列，队列已开始执行。');}
else alert('已加入队列：'+r.id+' '+r.name);refreshQ();}
function val(id){return document.getElementById(id).value.trim();}
function num(id){return +document.getElementById(id).value||0;}
function chk(id){return document.getElementById(id).checked;}
async function taskQc(){
let r=await api('/api/qc/start','POST',{src:val('q_src'),ref:val('q_ref'),limit:num('q_limit'),no_rotate:chk('q_norot')});
if(r.error){alert(r.error);return;}QCID='';await pollQc();}
async function stopQc(){await api('/api/qc/stop','POST',{});await pollQc();}
async function taskCrop(){taskAdd('crop',{src:val('c_src'),out:val('c_out'),stem:val('c_stem'),area:val('c_area'),orientation:val('c_orientation'),skip:val('c_skip'),limit:num('c_limit')},true);}
async function taskCaption(){let [m,p]=document.getElementById('v_model').value.split('-');
taskAdd('caption',{dir:val('v_dir'),trigger:val('v_trig'),model:m,precision:p,max_side:val('v_maxside'),limit:num('v_limit'),redo:chk('v_redo')},true);}
async function taskFaceCaption(){
let root=val('f_workdir')||val('v_dir');if(!root){alert('先选择工作集');return;}
let trig=val('v_trig');if(!trig){alert('先填触发词');return;}
let [m,p]=val('v_model').split('-');
await taskAdd('caption',{dir:root,trigger:trig,model:m,precision:p,max_side:val('v_maxside'),face_all:true,redo:chk('v_redo')},true);
}
function captionToReview(){document.getElementById('r_dir').value=val('v_dir');document.getElementById('r_trig').value=val('v_trig');showTab('review');}
async function taskReview(op,apply){let p={op,dir:val('r_dir'),trigger:val('r_trig'),bind:val('r_bind'),lang:val('r_lang')};
if(op==='aireview'){let mp=document.getElementById('r_model').value.split('-');p.model=mp[0];p.precision=mp[1];p.limit=0;}
taskAdd('review',p,true);}
function revShow(r,title,render){let box=document.getElementById('rev_out');
if(r.error){box.innerHTML='<div class="warn">'+esc(title+'失败：'+r.error)+'</div>';return;}
try{let d=JSON.parse(r.output);box.innerHTML='<div><b>'+esc(title)+'</b></div>'+render(d);}
catch(e){box.innerHTML='<div><b>'+esc(title)+'</b></div><pre class="muted">'+esc(r.output||'(空)')+'</pre>';}}
async function revAiResult(){let dir=revDir();if(!dir)return;
let r=await api('/api/review/airesult?dir='+encodeURIComponent(dir));
let box=document.getElementById('rev_out');
if(r.error){box.innerHTML='<div class="warn">'+esc(r.error)+'</div>';return;}
let det=r.detail||{},files=Object.keys(det);
box.innerHTML='<div><b>AI审查结果</b>（绑定'+esc(r.bind||'')+'，只建议不执行；删词请用删词框）</div>'
+(files.length?files.slice(0,30).map(f=>{
let vs=Array.isArray(det[f])?det[f]:[det[f]];
return '<div class="gmeta"><b>'+esc(f)+'</b><br>'+vs.map(v=>{
if(v&&typeof v==='object'&&v.term)return esc((v.action==='delete'?'删 ':'留 ')+v.term+(v.reason?'：'+v.reason:''));
return esc(typeof v==='string'?v:JSON.stringify(v));}).join('<br>')+'</div>';}).join('')
+(files.length>30?'<div class="muted">…等共'+files.length+'个</div>':''):'<div class="muted">空结果</div>');}
async function taskDelTerms(apply){let dir=val('r_dir');if(!dir){alert('先填目录（可从工作集选）');return;}
let mode=document.querySelector('input[name=r_mode]:checked').value;
let terms=document.getElementById('r_terms').value.trim();if(!terms){alert('先填要删的词');return;}
if(apply&&!confirm('确定删除？已自动备份。'))return;
let r=await api('/api/review/run','POST',{op:'apply-terms',dir,terms,mode,apply:!!apply});
document.getElementById('r_preview').textContent=r.error||r.output||r.stderr||'(无输出)';
if(!r.error&&apply)refreshDS();}
function revDir(){let d=val('r_dir');if(!d)alert('先填目录（可从工作集选）');return d;}
async function revScan(){let dir=revDir();if(!dir)return;
let r=await api('/api/review/run','POST',{op:'scan',dir});revShow(r,'词表速审',d=>{
let det=d.detail||{},files=Object.keys(det);
if(!files.length)return '<div class="ok">没有命中词表（不代表图文已核对）</div>';
return '<div>'+files.length+' 个文件命中（只提示，不修改）：</div>'+files.map(f=>
'<div class="gmeta"><b>'+esc(f)+'</b>：'+esc(det[f].join('、'))+'</div>').join('');});}
async function revContra(){let dir=revDir();if(!dir)return;
let r=await api('/api/review/run','POST',{op:'contra',dir,trigger:val('r_trig')});
revShow(r,'矛盾审查',d=>{let arr=d.detail||[];
if(!arr.length)return '<div class="ok">无矛盾</div>';
let typeName={trigger:'触发词', 'trigger-mixed':'触发词混乱',contradiction:'自相矛盾',gender:'性别对撞','outfit-outlier':'服装词频提示'};
return '<div>'+arr.length+' 条：</div>'+arr.map(x=>
'<div class="gmeta"><b>'+esc(x.file)+'</b> ['+esc(typeName[x.type]||x.type)+'] '+esc(x.detail)+'</div>').join('');});}
let REVIEWPLAN=null;
function reviewParams(){return {dir:val('r_scope')==='workset'?val('f_workdir'):val('r_dir'),trigger:val('r_trig'),bind:val('r_bind'),lang:val('r_lang')};}
async function revMerge(){
let epoch=VIEW_EPOCH;let p=reviewParams();if(!p.dir||!p.trigger){alert('先选择目录/工作集并填触发词');return;}
if(REVIEWPLAN&&REVIEWPLAN.rows.some((row,i)=>{let el=document.getElementById('rf_'+i);return el&&el.value!==row.caption;})&&!confirm('重新加载会丢弃尚未写入的页面修改，继续？'))return;
REVIEWPLAN=null;document.getElementById('r_write').disabled=true;
let d=await api('/api/caption/preview','POST',p);if(epoch!==VIEW_EPOCH)return;
if(d.error){document.getElementById('rev_out').textContent=d.error;return;}
REVIEWPLAN=d;REVIEWPLAN.params=p;
let h='<div><b>整批最终文本：'+d.files+' 张</b>（可直接编辑；仅整理字段，不猜测词义）</div>';
if(d.errors.length)h+='<div class="warn">以下图片需先处理，整批暂不能写入：<br>'+d.errors.map(esc).join('<br>')+'</div>';
h+='<div class="gal">'+d.rows.map((r,i)=>'<div class="gcard"><img loading="lazy" src="/api/img?thumb=1&f='+encodeURIComponent(r.image)+'" onclick="reviewImage('+i+')" style="cursor:zoom-in"><b>'+esc(r.id)+'</b>'
+(r.warnings.length?'<div class="warn">'+r.warnings.map(esc).join('<br>')+'</div>':'')
+'<details><summary>已有 txt（修改前）</summary><pre style="white-space:pre-wrap">'+esc(r.old||'尚未生成')+'</pre></details>'
+pickImage('review',r.image)+'<label>最终写入文本<textarea id="rf_'+i+'" rows="6" style="width:100%;box-sizing:border-box">'+esc(r.caption)+'</textarea></label></div>').join('')+'</div>';
document.getElementById('rev_out').innerHTML=h;bulkToolbar('review');document.getElementById('r_write').disabled=!!d.errors.length||!d.rows.length;
}
function reviewImage(i){if(!REVIEWPLAN)return;let r=REVIEWPLAN.rows[i];if(!r||!document.getElementById('rf_'+i))return;ivShow('/api/img?f='+encodeURIComponent(r.image),esc(r.id),esc(document.getElementById('rf_'+i).value));}
async function revWriteAll(){
if(!REVIEWPLAN||REVIEWPLAN.written)return;let p=reviewParams();
if(JSON.stringify(p)!==JSON.stringify(REVIEWPLAN.params)){alert('目录、语言或绑定策略已改变，请重新加载整批最终文本');return;}
if(REVIEWPLAN.rows.some((r,i)=>!document.getElementById('rf_'+i))){alert('请重新加载整批最终文本后再写入');return;}
let edits={};REVIEWPLAN.rows.forEach((r,i)=>edits[r.id]=document.getElementById('rf_'+i).value);
let btn=document.getElementById('r_write');btn.disabled=true;
try{let payload={...p,token:REVIEWPLAN.token,edits};let r=await api('/api/caption/export','POST',payload);
if(r.needs_confirmation){if(!confirm(r.message+'\n'+r.pending.slice(0,5).join('\n'))){btn.disabled=false;return;}r=await api('/api/caption/export','POST',{...payload,allow_unconfirmed:true});}
if(r.error){alert(r.error);btn.disabled=false;return;}
let box=document.createElement('div');box.className='ok';box.textContent='已写入 '+r.written+' 个同名 txt。备份：'+r.backup;
document.getElementById('rev_out').prepend(box);REVIEWPLAN.written=true;
REVIEWPLAN.rows.forEach((r,i)=>{r.caption=edits[r.id].trim();document.getElementById('rf_'+i).readOnly=true;});refreshDS();
}catch(e){alert('写入结果未确认，请重新加载预览检查：'+e.message);}
}
async function taskTest(){taskAdd('comfytest',{lora:val('t_lora'),prompt:val('t_prompt'),steps:num('t_steps')||8,seed:num('t_seed')||0,strength:Number(document.getElementById('t_strength').value),addr:val('t_addr')},true);}
let CAPDAT=null,CAPDIR='';
async function loadCapGal(quiet){let epoch=VIEW_EPOCH;let d=val('v_dir');if(!d){if(!quiet)alert('先填图片目录（可从工作集选）');return;}
let r=await api('/api/caption/list?dir='+encodeURIComponent(d));if(epoch!==VIEW_EPOCH)return;
if(r.error){if(!quiet)alert(r.error);return;}CAPDAT=r;CAPDIR=d;renderCapGal();loadTranslationModels('cap_mtmodel');}
function capPair(v){if(v==null)return {en:'',cn:''};if(typeof v==='object')return {en:v.en||'',cn:v.cn||''};
return {en:String(v),cn:String(v)};}
function renderCapGal(){let g=document.getElementById('capgal');if(!CAPDAT){g.innerHTML='';return;}
let h='',okn=0,hasn=0;
CAPDAT.items.forEach((it,i)=>{let d=it.data,cf=CAPDAT.confirm||{};
if(chk('cap_spatial')&&!/左|右|\bleft\b|\bright\b/i.test(JSON.stringify(d||{})))return;
let ok=!!cf[it.file];if(ok)okn++;if(it.has&&!it.broken)hasn++;
let warningFields=(d?._meta?.review_warnings||[]).map(w=>w.field).join('、');
let warningBadge=warningFields?'<span class="badge b-review">待核对 '+esc(warningFields)+'</span>':'';
let badge=it.broken?'<span class="badge b-drop">损坏</span>':(it.has?'<span class="badge b-keep">已打</span>':'<span class="badge b-na">未打</span>');
let body='';
if(d&&!it.broken){let pose=capPair(d.pose),cloth=capPair(d.clothing),sc=capPair(d.scene),li=capPair(d.light);
let gaze=d.gaze,expr=d.expression;
let gz=gaze&&typeof gaze==='object'?((gaze.cn||gaze.en)||''):(gaze||'');
let ex=expr&&typeof expr==='object'?((expr.cn||expr.en)||''):(expr||'');
body='<div class="gmeta">'+esc(pose.cn||pose.en)+'</div>'
+'<div class="gmeta">'+esc(sc.cn||sc.en)+' ｜ '+esc(li.cn||li.en)+'</div>'
+'<div class="gmeta" style="background:#1a2f4a;border-radius:4px;padding:2px 5px">'+esc(cloth.cn||cloth.en)+'</div>'
+'<div class="gmeta">'+esc([gz,ex].filter(Boolean).join('，'))+'</div>';}
h+='<div class="gcard">'+pickImage('caption',CAPDIR+'/'+it.file)+'<label>确认 <input type="checkbox" data-s="'+esc(it.file)+'"'+(ok?' checked':'')+' onchange="capConfirm(\''+sq(it.file)+'\',this.checked)"></label>'
+'<img loading="lazy" style="cursor:zoom-in" title="点击看大图" src="/api/img?thumb=1&f='+encodeURIComponent(CAPDIR+'/'+it.file)+'" onclick="capView('+i+')\">'
+'<div>'+badge+warningBadge+' <span class="muted">'+esc(it.file)+'</span></div>'+body
+'<div><button class="ghost" onclick="capRedo(\''+sq(it.file)+'\')">重打</button> '
+'<button class="ghost" onclick="capEdit(\''+sq(it.file)+'\')">改</button></div></div>';it._card=body;});
g.innerHTML=h||'<div class="muted">没有符合筛选的图片</div>';bulkToolbar('caption');
document.getElementById('cap_summary').textContent='共'+CAPDAT.items.length+'张，已打'+hasn+'，已确认'+okn+'（确认只做标记，不锁文件）';}
async function capConfirm(fn,ok){let r=await api('/api/caption/confirm','POST',{dir:CAPDIR,file:fn,ok});
if(r.error){alert(r.error);return;}renderCapGalRefresh();}
function capView(i){let it=(CAPDAT.items||[])[i];if(!it)return;
ivShow('/api/img?f='+encodeURIComponent(CAPDIR+'/'+it.file),
'<b>'+esc(it.file)+'</b>',it._card||'');
ivCapEdit(CAPDIR,it.file,it.data);}
async function renderCapGalRefresh(){let d=await api('/api/caption/list?dir='+encodeURIComponent(CAPDIR));
if(!d.error){CAPDAT=d;renderCapGal();}}
async function capRedo(fn){let trig=val('v_trig');if(!trig){alert('先填触发词');return;}
let [m,p]=document.getElementById('v_model').value.split('-');
taskAdd('caption',{dir:CAPDIR,trigger:trig,model:m,precision:p,max_side:val('v_maxside'),files:fn,redo:true},true);}
let CAPEDIT=null, CAPBASE='';
function capPairEdit(v){if(v!=null&&typeof v==='object')return {cn:v.cn||'',en:v.en||''};
return {cn:typeof v==='string'?v:'',en:typeof v==='string'?v:''};}
async function capEdit(fn){let it=(CAPDAT.items||[]).find(x=>x.file===fn);
if(!it||!it.data){alert('这张还没打标');return;}
CAPEDIT=fn;let d=it.data,h='';
h=captionEditor('ce',d);
document.getElementById('capFields').innerHTML=h;
CAPBASE=JSON.stringify(captionEditorValues('ce'));
document.getElementById('capTitle').textContent='改 caption：'+fn;
document.getElementById('capMsg').textContent='';
document.getElementById('capModal').style.display='block';loadTranslationModels('ce_mtmodel');}
function capHide(){document.getElementById('capModal').style.display='none';CAPEDIT=null;}
let IVCTX=null;
function ivShow(src,titleHtml,metaHtml){document.getElementById('ivImg').src=src;
document.getElementById('ivTitle').innerHTML=titleHtml||'';
document.getElementById('ivMeta').innerHTML=metaHtml||'';
document.getElementById('ivEdit').innerHTML='';document.getElementById('ivMsg').textContent='';
document.getElementById('imgModal').style.display='block';}
function ivHide(){document.getElementById('imgModal').style.display='none';
document.getElementById('ivImg').removeAttribute('src');IVCTX=null;}
const CAPFIELDS=[['pose','姿态'],['clothing','服装'],['scene','场景'],['light','光线'],['gaze','视线'],['expression','表情/眼睛/嘴部']];
function toggleEnglish(prefix,open){document.querySelectorAll('#'+(prefix==='iv'?'ivEdit':'capFields')+' details.en-fields').forEach(el=>el.open=open);}
function captionEditor(prefix,data){let h='<button class="ghost" onclick="toggleEnglish(\''+prefix+'\',true)">展开全部英文</button><button class="ghost" onclick="toggleEnglish(\''+prefix+'\',false)">收起全部英文</button>';
h+='<details class="en-fields"><summary>英文翻译工具</summary><select id="'+prefix+'_mtmodel"></select><button class="ghost" onclick="translateEditorAll(\''+prefix+'\')">按中文重译本图全部英文</button></details><span id="'+prefix+'_mtmsg" class="muted"></span>';
CAPFIELDS.forEach(([k,label])=>{let p=capPairEdit(data?data[k]:null);h+='<label>'+label+'（中文）<textarea id="'+prefix+'_'+k+'_cn" rows="2">'+esc(p.cn)+'</textarea></label><details class="en-fields"><summary>'+label+'（英文）</summary><textarea id="'+prefix+'_'+k+'_en" rows="2">'+esc(p.en)+'</textarea><button class="ghost" onclick="translateEditorField(\''+prefix+'\',\''+k+'\')">按中文重译</button></details>';});return h;}
function ivCapEdit(dir,file,data){IVCTX={dir,file};document.getElementById('ivEdit').innerHTML=captionEditor('iv',data)+'<button onclick="ivCapSave()">保存修改</button>';IVCTX.baseline=JSON.stringify(captionEditorValues('iv'));ivLoadModels();}
async function loadTranslationModels(id){let s=document.getElementById(id);if(!s)return;try{let d=await api('/api/ollama/models');let names=(d.models||[]).map(m=>m.name||m);s.innerHTML=names.map(n=>'<option>'+esc(n)+'</option>').join('')||'<option value="">Ollama 无可用模型</option>';let pick=names.find(n=>/qwen2\.5/i.test(n))||names.find(n=>/qwen/i.test(n))||names[0];if(pick)s.value=pick;}catch(e){s.innerHTML='<option value="">Ollama 连接失败</option>';}}
async function translateEditorField(prefix,k){let cn=document.getElementById(prefix+'_'+k+'_cn'),en=document.getElementById(prefix+'_'+k+'_en'),msg=document.getElementById(prefix+'_mtmsg'),ctx=prefix==='iv'?IVCTX:CAPEDIT;let text=cn.value.trim();if(!text){en.value='';return;}msg.textContent='翻译中…';try{let r=await api('/api/translate','POST',{text,model:val(prefix+'_mtmodel'),strict:true});if(ctx!==(prefix==='iv'?IVCTX:CAPEDIT)||!cn.isConnected)return;if(r.error){msg.textContent=r.error;return;}if(cn.value.trim()!==text){msg.textContent='中文已变化，未覆盖英文，请重新翻译';return;}en.value=r.en;msg.textContent='英文已更新，保存后生效';}catch(e){if(msg.isConnected)msg.textContent='翻译失败：'+e.message;}}
async function translateEditorAll(prefix){if(!confirm('按当前中文覆盖本图全部英文？中文为空的字段会清空英文。保存后生效。'))return;let ctx=prefix==='iv'?IVCTX:CAPEDIT;for(let [k] of CAPFIELDS){if(ctx!==(prefix==='iv'?IVCTX:CAPEDIT))return;await translateEditorField(prefix,k);}}
async function batchCaptionTranslate(){let dir=val('cap_translate_scope')==='workset'?val('f_workdir'):val('v_dir');if(!dir){alert('先选目录');return;}if(!confirm('将按已保存中文覆盖范围内全部图片的英文标注。请先保存正在编辑的中文。原 JSON 自动备份；现有 txt 需审查后另行写入。继续？'))return;await taskAdd('translate',{dir,model:val('cap_mtmodel')},true);}
async function ivLoadModels(){await loadTranslationModels('iv_mtmodel');}
function captionEditorValues(prefix){
    return Object.fromEntries(CAPFIELDS.map(([field])=>[field,{
        cn:val(prefix+'_'+field+'_cn'), en:val(prefix+'_'+field+'_en')
    }]));
}
async function ivCapSave(){
    const context=IVCTX;
    if(!context)return false;
    const data=captionEditorValues('iv');
    const result=await api('/api/caption/save','POST',{dir:context.dir,file:context.file,data});
    if(result.error){alert(result.error);return false;}
    if(IVCTX===context){
        context.baseline=JSON.stringify(data);
        document.getElementById('ivMsg').textContent='已保存（带备份）';
    }
    loadCapGal(true);
    return true;
}
async function capSave(){
    if(!CAPEDIT)return false;
    const result=await api('/api/caption/save','POST',{dir:CAPDIR,file:CAPEDIT,data:captionEditorValues('ce')});
    if(result.error){alert(result.error);return false;}
    capHide();
    loadCapGal(true);
    return true;
}
async function fillGlossary(inputId){let r=await api('/api/glossary');
if(r.error){alert(r.error);return;}
document.getElementById(inputId).value=r.terms.join(',');
alert('已填入 '+r.terms.length+' 个服装词，先点预览确认范围，再一键删除');}
async function capDelTerms(apply){let dir=CAPDIR||val('v_dir');if(!dir){alert('先填图片目录');return;}
let mode=document.querySelector('input[name=c_mode]:checked').value;
let terms=document.getElementById('c_terms').value.trim();if(!terms){alert('先填要删的词');return;}
if(apply&&!confirm('确定删除？已自动备份。'))return;
let r=await api('/api/review/run','POST',{op:'apply-terms',dir,terms,mode,apply:!!apply});
document.getElementById('c_preview').textContent=r.error||r.output||r.stderr||'(无输出)';
document.getElementById('c_delmsg').textContent=r.error?'':(apply?'(已执行，有备份；画廊已刷新)':'(预览，未执行；确认无误再点一键删除)');
if(!r.error&&apply)loadCapGal(true);}
let CRREP=null,CRROOT='',CRCONF={},CROP_FACES=true;
function toggleCropFaces(){CROP_FACES=!CROP_FACES;document.querySelectorAll('#cropgal .crop-face').forEach(x=>x.style.display=CROP_FACES?'':'none');}
async function cropRoot(){let w=document.getElementById('f_workdir').value.trim();return w;}
async function loadCropReport(quiet){let epoch=VIEW_EPOCH;let root=await cropRoot();if(!root){if(!quiet)alert('先设工作数据集');return;}
let d=await api('/api/crop/report?root='+encodeURIComponent(root));if(epoch!==VIEW_EPOCH)return;
if(d.error){if(!quiet)alert(d.error);else document.getElementById('cr_summary').textContent='暂无截图报告，先跑截图';return;}
CRREP=d;CRROOT=d.root;CRCONF=d.confirm||{};Object.entries(d.versions||{}).forEach(([rel,v])=>CRVERS[CRROOT+'/'+rel]=v);renderCropGal();}
let CRVERS={};
function crThumb(rel){return rel?('/api/img?thumb=1&f='+encodeURIComponent(CRROOT+'/'+rel)+'&t='+(CRVERS[CRROOT+'/'+rel]||0)):'';}
function renderCropGal(onlyStem){let g=document.getElementById('cropgal');if(!CRREP){g.innerHTML='';return;}
let h='',okn=0,oi=-1;
CRREP.pairs.forEach((p,i)=>{let it=p.item||{};if(p.status!=='ok'||(!p.body&&!p.face))return;
oi++;
let ok=!!CRCONF[p.stem];if(ok)okn++;
let small='';
try{let bs=it.body_size||[],fs=it.face_size||[];
let m=Math.min.apply(null,bs.concat(fs).filter(v=>v>0));
if(m&&m<1024)small=' <span class="warn">小于1024</span>';}catch(e){}
let metaB='全身'+((it.body_size||[]).join('x')||'?');
let metaF='脸部'+((it.face_size||[]).join('x')||'?');
let metaX=(it.rot_applied_ccw?('已转'+it.rot_applied_ccw+'° '):'')+(it.manual_box?'手调':'');
h+='<div class="gcard" id="cg-'+oi+'"><label title="仅记录截图已核对，不用于选择删除或决定是否训练">确认截图 <input type="checkbox" data-s="'+esc(p.stem)+'"'+(ok?' checked':'')+' onchange="cropConfirm(\''+sq(p.stem)+'\',this.checked)"></label>'
+(p.body?pickImage('crop',CRROOT+'/'+p.body)+'<img loading="lazy" id="cgb-'+oi+'" style="cursor:zoom-in" title="点击看大图" src="'+crThumb(p.body)+'" onclick="cropView('+oi+',\'body\')">':'<div class="muted">无全身</div>')
+'<div class="crop-face">'+(p.face?pickImage('crop',CRROOT+'/'+p.face)+'<img loading="lazy" id="cgf-'+oi+'" style="cursor:zoom-in;margin-top:4px" title="点击看大图" src="'+crThumb(p.face)+'" onclick="cropView('+oi+',\'face\')">':'<div class="muted">无脸部</div>')+'</div>'
+'<div><span class="muted">'+esc(p.stem)+'</span></div><div class="gmeta">'+esc(metaB)+'<span class="crop-face"><br>'+esc(metaF)+'</span><br>'+esc(metaX)+small+'</div>'
+'<div class="btnrow">全身 <button class="ghost sm" onclick="cropRotate('+oi+',\'body\',90)">⟲</button>'
+'<button class="ghost sm" onclick="cropRotate('+oi+',\'body\',270)">⟳</button>'
+'<button class="ghost sm" onclick="cropDelPart(\''+sq(p.stem)+'\',\'body\')">删除</button></div>'
+'<div class="btnrow crop-face">脸部 <button class="ghost sm" onclick="cropRotate('+oi+',\'face\',90)">⟲</button>'
+'<button class="ghost sm" onclick="cropRotate('+oi+',\'face\',270)">⟳</button>'
+'<button class="ghost sm" onclick="cropDelPart(\''+sq(p.stem)+'\',\'face\')">删除</button></div>'
+'<div><button class="ghost" onclick="openRc(\''+sq(p.stem)+'\',\'body\')">重裁全身</button>'
+'<button class="ghost crop-face" onclick="openRc(\''+sq(p.stem)+'\',\'face\')">重裁脸部</button></div></div>';});
if(onlyStem){let idx=CRREP.pairs.filter(x=>x.status==='ok'&&(x.body||x.face)).findIndex(x=>x.stem===onlyStem);let old=document.getElementById('cg-'+idx);let temp=document.createElement('div');temp.innerHTML=h;let fresh=temp.querySelector('#cg-'+idx);if(old&&fresh)old.replaceWith(fresh);}else g.innerHTML=h||'<div class="muted">报告里没有有效项</div>';
if(!CROP_FACES)g.querySelectorAll('.crop-face').forEach(x=>x.style.display='none');
let total=CRREP.pairs.filter(p=>p.status==='ok').length;
document.getElementById('cr_summary').textContent='共'+total+'组，已确认'+okn+'组';
bulkToolbar('crop');
let missing=CRREP.pairs.filter(p=>p.status==='ok'&&(!p.body||!p.face));
if(missing.length&&!onlyStem)g.insertAdjacentHTML('beforeend','<div class="gcard"><b>缺失或已删除的成品</b>'+missing.map(p=>'<div>'+esc(p.stem)+(p.deleted?.length?'（含主动删除项）':'（成品不完整）')+' <button class="ghost" onclick="rebuildCrop(\''+sq(p.stem)+'\')">补做本组缺失成品</button></div>').join('')+'</div>');
document.getElementById('cr_count').textContent='';}
function cropView(i,which){let oks=(CRREP.pairs||[]).filter(x=>x.status==='ok'&&(x.body||x.face));let p=oks[i];if(!p)return;
let rel=which==='body'?p.body:p.face;if(!rel)return;
let it=p.item||{},bs=(it.body_size||[]).join('x')||'?',fs=(it.face_size||[]).join('x')||'?';
ivShow('/api/img?f='+encodeURIComponent(CRROOT+'/'+rel),
'<b>'+esc(p.stem)+'（'+(which==='body'?'全身':'脸部')+'）</b>',
'<div class="gmeta">全身'+esc(bs)+'<br>脸部'+esc(fs)+'<br>'+esc((it.rot_applied_ccw?('已转'+it.rot_applied_ccw+'° '):'')+(it.manual_box?'手调':'')+(CRCONF[p.stem]?' 已确认':''))+'</div>');}
async function cropConfirm(stem,ok){let r=await api('/api/crop/confirm','POST',{root:CRROOT,stem,ok});
if(r.error){alert(r.error);return;}CRCONF[stem]=ok;if(!ok)delete CRCONF[stem];updateCropConfirm();}
function updateCropConfirm(){document.querySelectorAll('#cropgal input[data-s]').forEach(c=>c.checked=!!CRCONF[c.dataset.s]);let total=CRREP.pairs.filter(p=>p.status==='ok').length;document.getElementById('cr_summary').textContent='共'+total+'组，已确认'+CRREP.pairs.filter(p=>p.status==='ok'&&CRCONF[p.stem]).length+'组';}
async function cropCheck(v){let root=CRROOT,epoch=VIEW_EPOCH;for(let c of document.querySelectorAll('#cropgal input[data-s]')){let stem=c.dataset.s;let r=await api('/api/crop/confirm','POST',{root,stem,ok:v});if(epoch!==VIEW_EPOCH)return;if(r.error){alert(r.error);break;}if(v)CRCONF[stem]=true;else delete CRCONF[stem];}updateCropConfirm();}
async function cropRotate(i,which,deg){let p=CRREP.pairs.filter(x=>x.status==='ok'&&(x.body||x.face))[i];if(!p)return;
let r=await api('/api/crop/rotate','POST',{root:CRROOT,stem:p.stem,which,deg});
if(r.error){alert(r.error);return;}
let t=Date.now(),im=document.getElementById(which==='body'?('cgb-'+i):('cgf-'+i));
CRVERS[CRROOT+'/'+p[which]]=t;if(im)im.src=crThumb(p[which]);delete CRCONF[p.stem];updateCropConfirm();}
async function cropClear(){let root=await cropRoot();if(!root)return;
let r=await api('/api/crop/clear','POST',{root});alert(r.error||('已移入 '+r.trash+'，可重跑截图'));CRREP=null;renderCropGal();refreshDS();}
let RC=null;
async function openRc(stem,which){let r=await api('/api/crop/source?root='+encodeURIComponent(CRROOT)+'&stem='+encodeURIComponent(stem));
if(r.error){alert(r.error);return;}
let src=r.src,rot=r.rot||0;
RC={root:CRROOT,stem,which,src};
document.getElementById('rcTitle').textContent='手动重裁：'+stem+'（'+(which==='body'?'全身':'脸部')+'，源图已转'+rot+'°）';
document.getElementById('rcMsg').textContent='';
let wrap=document.getElementById('rcWrap');wrap.innerHTML='';
let img=new Image();
img.onload=()=>{let sc=Math.min(1,720/img.naturalWidth,(window.innerHeight-260)/img.naturalHeight);
if(!(sc>0))sc=1;
img.style.width=(img.naturalWidth*sc)+'px';img.style.display='block';
wrap.appendChild(img);RC.sc=sc;RC.dispW=img.naturalWidth*sc;RC.dispH=img.naturalHeight*sc;};
img.style.maxWidth='100%';
img.src='/api/crop/original?root='+encodeURIComponent(CRROOT)+'&stem='+encodeURIComponent(stem);
document.getElementById('rcModal').style.display='block';
rcBind();}
function rcBind(){let wrap=document.getElementById('rcWrap');let box=null,sx=0,sy=0;
wrap.onmousedown=e=>{let r=wrap.getBoundingClientRect();sx=e.clientX-r.left;sy=e.clientY-r.top;
box=document.createElement('div');box.style.cssText='position:absolute;border:2px solid #2f6fed;background:rgba(47,111,237,.2)';
box.style.left=sx+'px';box.style.top=sy+'px';wrap.appendChild(box);RC.boxEl=box;
const mv=ev=>{let w=ev.clientX-r.left-sx,h=ev.clientY-r.top-sy;
box.style.width=Math.abs(w)+'px';box.style.height=Math.abs(h)+'px';
box.style.left=(w<0?ev.clientX-r.left:sx)+'px';box.style.top=(h<0?ev.clientY-r.top:sy)+'px';};
const up=()=>{wrap.removeEventListener('mousemove',mv);wrap.removeEventListener('mouseup',up);
let b=box.getBoundingClientRect(),wr=wrap.getBoundingClientRect();
RC.box=[b.left-wr.left,b.top-wr.top,b.right-wr.left,b.bottom-wr.top];
document.getElementById('rcMsg').textContent='已定框 '+RC.box.map(v=>Math.round(v)).join(',');};
wrap.addEventListener('mousemove',mv);wrap.addEventListener('mouseup',up);};}
function rcHide(){document.getElementById('rcModal').style.display='none';RC=null;}
async function rcSave(){if(!RC||!RC.box){alert('先在大图上拖一个框');return;}
let r=await api('/api/crop/recrop','POST',{root:RC.root,stem:RC.stem,which:RC.which,
box:RC.box,dw:RC.dispW,dh:RC.dispH});
if(r.error){alert(r.error);return;}
let it=(CRREP.pairs||[]).find(x=>x.stem===RC.stem);
if(it){it.item=it.item||{};it.item.manual_box=true;
if(RC.which==='body')it.item.body_size=r.size;else it.item.face_size=r.size;}
let stem=RC.stem;delete CRCONF[stem];document.getElementById('rcMsg').textContent='已保存 '+r.size.join('x');CRVERS[CRROOT+'/'+it[RC.which]]=Date.now();rcHide();renderCropGal(stem);
document.getElementById('cr_count').textContent='裁剪已修改，原标注需要重新确认';
let idx=(CRREP.pairs||[]).filter(x=>x.status==='ok'&&(x.body||x.face)).findIndex(x=>x.stem===stem);let el=document.getElementById('cg-'+idx);if(el)el.scrollIntoView({block:'center'});}
async function rebuildCrop(stem){let item=CRREP.pairs.find(p=>p.stem===stem);if(!item)return;
let group=CRREP.report.stem||val('c_stem');if(!group){alert('请先填写原来的子目录前缀组，再补做。');return;}
if(!confirm('只补做本组缺失的成品，已有成品不改动。主动删除过的缺失项也会重新生成，需要重新打标审查。继续？'))return;
await taskAdd('crop',{src:CRROOT+'/'+(CRREP.report.src_rel||'待截图'),out:CRROOT,stem:group,area:CRREP.report.area||1048576,orientation:val('c_orientation'),files:item.item.file,repair_missing:true},true);}
async function cropDelPart(stem,which){let p=(CRREP.pairs||[]).find(x=>x.stem===stem);if(!p||!p[which])return;
await deleteImages([CRROOT+'/'+p[which]],false);}
let QCREP=null,QCSRC='',QCID='',QCCURSOR=0,QCLIVE=false,QCPOLLING=false;
async function loadReports(){let d=await api('/api/qc/reports');let s=document.getElementById('qc_rep');
s.innerHTML=d.reports.map(r=>'<option value="'+esc(r.file)+'">'+esc(r.file+' ｜ '+(r.summary.keep||0)+'keep/'+(r.summary.review||0)+'review/'+(r.summary.drop||0)+'drop')+'</option>').join('')||'<option value="">（暂无体检报告，先跑体检）</option>';
let wd=(document.getElementById('f_workdir').value.trim()||'')+'/';
let pick=[...s.options].findIndex(o=>o.value.indexOf(wd)===0);
s.value=pick>=0?s.options[pick].value:(s.options.length?s.options[0].value:'');
if(s.value)showReport();}
async function showReport(){let f=document.getElementById('qc_rep').value;if(!f)return;
let epoch=VIEW_EPOCH;
let d=await api('/api/qc/report?file='+encodeURIComponent(f));if(epoch!==VIEW_EPOCH||document.getElementById('qc_rep').value!==f)return;if(d.error){alert(d.error);return;}
QCLIVE=false;qcSetReport(d);}
function vBadge(r){let v=r.verdict||(r.status==='ok'?'review':r.status);
let c=v==='keep'?'b-keep':(v==='review'?'b-review':(v==='drop'?'b-drop':'b-na'));
return '<span class="badge '+c+'">'+esc(v)+'</span>';}
function vMeta(r){let p=[];
if(r.face_px)p.push('脸'+Math.round(r.face_px[0])+'px');
if(r.blur!=null)p.push('清晰'+Math.round(r.blur));
if(r.ref_sim!=null)p.push('像'+r.ref_sim);
if(r.rot_applied_ccw)p.push('转'+r.rot_applied_ccw+'°');
(r.flags||[]).forEach(f=>p.push(f));return esc(p.join(' ｜ '));}
function qcView(i){let r=(QCREP.items||[])[i];if(!r)return;ivShow('/api/img?f='+encodeURIComponent(r.local_path||QCSRC+'/'+r.file),'<b>'+esc(r.file)+'</b>',vBadge(r)+'<br>'+vMeta(r));}
async function pollQc(){let epoch=VIEW_EPOCH;if(QCPOLLING||!WORKSPACE_READY)return;QCPOLLING=true;
try{let d=await api('/api/qc/live?cursor='+QCCURSOR+'&id='+encodeURIComponent(QCID));if(epoch!==VIEW_EPOCH)return;if(d.error||!d.job)return;
let job=d.job,active=['starting','running'].includes(job.status);
document.getElementById('qc_start').disabled=active;document.getElementById('qc_stop').style.display=active?'':'none';
if(job.id!==QCID){QCID=job.id;QCCURSOR=0;QCLIVE=true;qcSetReport({items:[],src:job.source,_report:job._dataset+'/'+job.report,_hidden:d.hidden||[]});if(d.cursor&&d.items.length){d=await api('/api/qc/live?cursor=0');if(epoch!==VIEW_EPOCH)return;}}
if(QCLIVE){if(!QCVISIBILITY_BUSY)QCHIDDEN=new Set(d.hidden||[]);let added=[];let excluded=new Set(d.excluded||[]);(d.items||[]).forEach(r=>{if(!excluded.has(r.file)){let i=QCREP.items.length;QCREP.items.push(r);added.push(qcCard(r,i));}});
document.getElementById('gallery').insertAdjacentHTML('beforeend',added.join(''));QCCURSOR=d.cursor;qcSummary();}
let label={starting:'初始化中',running:'体检中',done:'体检完成',failed:'体检失败',stopped:'已停止',interrupted:'上次体检已中断，保留已完成结果'};
document.getElementById('qc_live_status').textContent=(label[job.status]||job.status)+' ｜ 已显示 '+(QCLIVE?QCREP.items.length:'—')+' / '+(d.total||'待统计')+' 张'+(job.error?' ｜ '+job.error:'');
}catch(e){document.getElementById('qc_live_status').textContent='进度连接暂时中断，将自动重试';}finally{QCPOLLING=false;}}
async function excludeQc(){if(!QCREP||!QCREP._report)return;let idx=galChecked();if(!idx.length){alert('先勾选要排除的图片');return;}
if(!confirm('排除选中的 '+idx.length+' 张体检结果？源照片和待截图原片均保留。'))return;
let files=idx.map(i=>QCREP.items[i].file);let r=await api('/api/qc/exclude','POST',{report:QCREP._report,files});if(r.error){alert(r.error);return;}
let selected=new Set(idx);QCREP.items=QCREP.items.filter((_,i)=>!selected.has(i));renderGallery();}
let CPPEND=null;
async function doCopy(){let dst=val('cp_dst');if(!dst){alert('先填目标数据集名');return;}
let idx=galChecked().filter(i=>!QCHIDDEN.has(QCREP.items[i].file));if(!idx.length){alert('先在待选组勾选要复制的图片；隐藏图片不复制。');return;}
let files=idx.map(i=>QCREP.items[i].file);
let r=await api('/api/copy','POST',{src:QCSRC,dst,files});if(r.error){alert(r.error);return;}
if(!r.need_choice){let r2=await api('/api/copy','POST',{src:QCSRC,dst,files,mode:'append'});
if(r2.error){alert(r2.error);return;}copyDone(r2);return;}
document.getElementById('cpExistN').textContent=r.existing;
document.getElementById('cpExistMsg').textContent='已有 '+r.existing+' 张（001~'+String(r.next-1).padStart(3,'0')+'），新图可从 '+String(r.next).padStart(3,'0')+' 续编。';
CPPEND={src:QCSRC,dst,files};document.getElementById('cpModal').style.display='block';}
async function doCopyExec(mode){document.getElementById('cpModal').style.display='none';if(!CPPEND)return;
let r=await api('/api/copy','POST',{src:CPPEND.src,dst:CPPEND.dst,files:CPPEND.files,mode});CPPEND=null;
if(r.error){alert(r.error);return;}copyDone(r);}
function cpModalHide(){document.getElementById('cpModal').style.display='none';CPPEND=null;}
let FS_T=null,FS_MODE='dir',FS_PATH='',FS_DIRS=[],FS_FILES=[],FS_PARENT='';
async function openPicker(tid,mode){try{FS_T=tid;FS_MODE=mode||'dir';
document.getElementById('fsMode').textContent=FS_MODE==='file'?'(选图片文件)':'(选文件夹)';
document.getElementById('fsErr').textContent='';
let cur=document.getElementById(tid).value.trim();
if(cur){await fsNav(cur);return;}
let d=await api('/api/drives');
document.getElementById('fsPath').textContent='请选择盘符：';
document.getElementById('fsList').innerHTML=d.drives.map(x=>'<div class="fsrow"><a href="#" data-drv="'+esc(x.path)+'" onclick="fsNav(this.getAttribute(\'data-drv\'));return false"><span style="font-size:20px">💽</span><span>'+esc(x.letter+': 盘（可用 '+x.free_gb+'GB）')+'</span></a></div>').join('')||'<div class="fsrow">无盘符</div>';
document.getElementById('fsModal').style.display='block';
}catch(e){document.getElementById('fsErr').textContent='打开失败：'+e.message+'（看看下面界面版本号对不对）';
document.getElementById('fsModal').style.display='block';}}
async function fsNav(p){try{let d=await api('/api/fs?path='+encodeURIComponent(p)+'&mode='+FS_MODE);
if(d.error){document.getElementById('fsErr').textContent=d.error;
document.getElementById('fsModal').style.display='block';return;}
document.getElementById('fsErr').textContent='';FS_PATH=d.path;FS_DIRS=d.dirs;FS_FILES=d.files||[];FS_PARENT=d.parent;
document.getElementById('fsPath').textContent=d.path;
let h='';if(d.parent)h+='<div class="fsrow"><a href="#" onclick="fsUp();return false">⬆ 上级目录</a></div>';
FS_DIRS=d.dirs;
d.dirs.forEach((x,i)=>{let sub=x.images>=0?(' <span class="muted">'+x.images+' 张图</span>'):'';
let th=x.sample?('<img loading="lazy" src="/api/img?thumb=1&f='+encodeURIComponent(FS_PATH+'\\'+x.name+'\\'+x.sample)+'">'):'<span style="font-size:20px">📁</span>';
h+='<div class="fsrow"><a href="#" onclick="fsGo('+i+');return false">'+th+'<span>'+esc(x.name)+sub+'</span></a></div>';});
if(FS_MODE==='file')d.files.forEach((n,i)=>{h+='<div class="fsrow"><a href="#" onclick="fsFile('+i+');return false"><img loading="lazy" src="/api/img?thumb=1&f='+encodeURIComponent(FS_PATH+'\\'+n)+'"><span>'+esc(n)+'</span></a></div>';});
document.getElementById('fsList').innerHTML=h||'<div class="muted">空目录</div>';
document.getElementById('fsModal').style.display='block';}catch(e){
document.getElementById('fsErr').textContent='加载失败：'+e.message;
document.getElementById('fsModal').style.display='block';}}
function fsUp(){if(FS_PARENT)fsNav(FS_PARENT);}
function fsGo(i){fsNav(FS_PATH+'\\'+FS_DIRS[i].name);}
function fsFile(i){document.getElementById(FS_T).value=FS_PATH+'\\'+FS_FILES[i];fsHide();}
function fsPick(){if(!FS_PATH){alert('先选个目录');return;}
document.getElementById(FS_T).value=FS_PATH;fsHide();}
function fsHide(){document.getElementById('fsModal').style.display='none';FS_T=null;}
function copyDone(r){document.getElementById('cp_msg').textContent='已复制 '+r.copied+' 张 → '+r.dst+(r.duplicates&&r.duplicates.length?'；跳过重复 '+r.duplicates.length+' 张':'')+(r.missing&&r.missing.length?'；缺失：'+r.missing.join(','):'');
refreshDS();}
async function loadSettings(){let d=await api('/api/settings');if(d.comfy_addr)document.getElementById('t_addr').value=d.comfy_addr;if(d.ollama_host)document.getElementById('o_addr').value=d.ollama_host;}
async function saveAddr(){let r=await api('/api/settings','POST',{comfy_addr:val('t_addr'),ollama_host:val('o_addr')});if(r.error)alert(r.error);else alert('已保存');}
async function loadLoras(){let d=await api('/api/comfyui/loras');let s=document.getElementById('t_lora');
s.innerHTML=d.loras.map(p=>'<option>'+esc(p)+'</option>').join('')||'<option value="">（各output下暂无safetensors）</option>';}
async function refreshQ(){let d=await api('/api/queue');Q=d.jobs||[];RUNNING=d.running;
document.getElementById('runstate').textContent=RUNNING?'● 跨工作集队列运行中，按加入顺序逐个执行':'○ 空闲';
document.getElementById('btn_start').disabled=RUNNING||!Q.some(j=>j.status==='queued');
let pages=Math.max(1,Math.ceil(Q.length/QPAGE_SIZE));QPAGE=Math.min(QPAGE,pages);
let h='';[...Q].reverse().slice((QPAGE-1)*QPAGE_SIZE,QPAGE*QPAGE_SIZE).forEach(j=>{let key=j.uid||j.id;let op=j.status==='queued'?'<button class="ghost" onclick="rmJob(\''+key+'\')">移除</button>':((j.status==='failed'||j.status==='stopped')?'<button class="ghost" title="创建新任务，不从训练断点恢复" onclick="retryJob(\''+key+'\')">重新执行</button>'+((j.kind||'train')==='train'?'<button class="ghost" title="校验权重、优化器、模型和数据；数据顺序可能变化" onclick="resumeJob(\''+key+'\')">恢复断点</button>':''):'');
h+='<tr><td>'+esc(j.name)+'<br><span class="muted">'+esc(j.id)+'<br>开始：'+esc(j.started||'尚未开始')+'<br>结束：'+esc(j.finished||'—')+'<br>→ '+esc(j.output_rel||'')+'</span></td><td>'+esc(KINDNAME[j.kind||'train']||j.kind||'train')+'</td><td>'+esc(j._dataset||j.dataset||j.target||'')+'</td><td>'+(j.steps||'-')+'</td><td class="st-'+j.status+'">'+stName(j.status)+(j.error?'<br><span class="muted">'+esc(j.error)+'</span>':'')+(j.exit_code!=null&&j.status!=='running'?'（exit '+j.exit_code+'）':'')+'</td><td>'+op+'</td></tr>';});
document.getElementById('queue_warning').textContent=Object.entries(d.warnings||{}).map(([p,e])=>p+'：'+e).join('；');
document.getElementById('qbody').innerHTML=h||'<tr><td colspan="6" class="muted">队列是空的</td></tr>';
document.getElementById('qpages').innerHTML=pages>1?'<button class="ghost" onclick="qPage(-1)" '+(QPAGE<=1?'disabled':'')+'>上一页</button> 第 '+QPAGE+' / '+pages+' 页，共 '+Q.length+' 条 <button class="ghost" onclick="qPage(1)" '+(QPAGE>=pages?'disabled':'')+'>下一页</button>':'';
let s=document.getElementById('logsel'),cur=s.value;
s.innerHTML=Q.map(j=>'<option value="'+esc(j.uid||j.id)+'">'+esc((j._dataset||'').replace(/\\/g,'/').split('/').pop()+' / '+j.id+' '+j.name+' '+stName(j.status))+'</option>').join('');
if([...s.options].some(o=>o.value===cur))s.value=cur;if(s.value!==LAST_LOG_ID)loadLog();}
function qPage(delta){QPAGE+=delta;refreshQ();}
function stName(s){return {queued:'等待',running:'运行中',done:'完成',failed:'失败',stopped:'已停'}[s]||s;}
async function startQ(){let r=await api('/api/start','POST',{});if(r.error)alert(r.error);refreshQ();}
async function stopQ(){if(confirm('停止整个跨工作集队列？当前任务会被终止，所有等待任务设为已停；独立体检继续。')){await api('/api/stop','POST',{});refreshQ();}}
async function rmJob(id){await api('/api/remove','POST',{id});refreshQ();}
async function clearDone(){await api('/api/clear_done','POST',{});refreshQ();}
let LAST_LOG_ID='',LOG_LOADING=false;
setInterval(()=>{if(WORKSPACE_READY)loadLog();},300000);
async function loadLog(){if(LOG_LOADING)return;let id=document.getElementById('logsel').value;if(!id)return;
LOG_LOADING=true;try{let d=await api('/api/tail?id='+encodeURIComponent(id));if(document.getElementById('logsel').value!==id)return;LAST_LOG_ID=id;let b=document.getElementById('logbox');
b.textContent=(d.lines||[d.error||'暂无日志']).join('\n');b.scrollTop=b.scrollHeight;
document.getElementById('logtime').textContent=d.log_mtime?('日志更新于 '+d.log_mtime):'';}finally{LOG_LOADING=false;}}
async function openOut(){let id=document.getElementById('logsel').value;if(!id)return;
let r=await api('/api/open','POST',{id});if(r.error)alert('打不开：'+r.error+'（输出目录要在任务跑起来后才存在）');}
async function retryJob(id){let r=await api('/api/retry','POST',{id});if(r.error)alert(r.error);refreshQ();}
async function resumeJob(id){let r=await api('/api/resume','POST',{id});if(r.error)alert(r.error);else alert('已排队恢复第 '+r.step+' 步，执行前将校验资源和优化器状态');refreshQ();}
async function refreshAll(){if(!WORKSPACE_READY)return;await refreshDS();await initWorkdir();refreshQ();
try{let v=await api('/api/version');document.getElementById('guiver').textContent=v.ver||'?';}catch(e){document.getElementById('guiver').textContent='连不上服务';}
try{let c=await api('/api/caps');let tabmap={qc:'选片体检',crop:'截图',caption:'打标',review:'审查',train:'训练',test:'测试生成'};
['qc','crop','caption','train'].forEach(k=>{let b=document.getElementById('tabbtn-'+k);if(!b)return;
b.title=(c.python&&c.python[k]?'计算 Python：'+c.python[k]+'；模型是否齐全请参照环境说明':(c.errors&&c.errors[k])||'环境未就绪');let old=b.querySelector('.capnote');if(old)old.remove();if(!c[k]){let note=document.createElement('span');note.className='capnote';note.textContent='（环境未就绪）';b.appendChild(note);}});
if(!c.review_ai){let m=document.getElementById('rev_ai_note');if(m)m.textContent='（本机无模型，AI审查请回主力机）';}
}catch(e){}}
async function busy(btn,fn){if(btn){btn.disabled=true;btn.dataset.t=btn.textContent;btn.textContent='执行中…';}
try{await fn();}finally{if(btn){btn.disabled=false;btn.textContent=btn.dataset.t;}}}
const SELECTIONS={crop:new Set(),caption:new Set(),review:new Set()};
function pickImage(kind,path){return '<label style="display:block;color:#f0c477"><input class="pick-image" type="checkbox" data-kind="'+kind+'" data-path="'+esc(path)+'" '+(SELECTIONS[kind].has(path)?'checked':'')+' onchange="pickChanged(this)">选择成品</label>';}
function pickChanged(el){let set=SELECTIONS[el.dataset.kind];if(el.checked)set.add(el.dataset.path);else set.delete(el.dataset.path);bulkToolbar(el.dataset.kind);}
function visibleImages(kind){return [...document.querySelectorAll('.pick-image[data-kind="'+kind+'"]')].filter(x=>x.closest('.crop-face')?.style.display!=='none');}
function selectImages(kind,value){visibleImages(kind).forEach(el=>{el.checked=value;if(value)SELECTIONS[kind].add(el.dataset.path);else SELECTIONS[kind].delete(el.dataset.path);});if(!value)SELECTIONS[kind].clear();bulkToolbar(kind);}
function bulkToolbar(kind){let el=document.getElementById('bulk_'+kind);if(!el)return;
el.innerHTML='<button class="ghost" onclick="selectImages(\''+kind+'\',true)">选择当前显示图片</button> <button class="ghost" onclick="selectImages(\''+kind+'\',false)">清空选择</button> <button onclick="bulkDelete(\''+kind+'\',false)">删除选中成品及标注</button> <button class="ghost" onclick="bulkDelete(\''+kind+'\',true)">删除对应原片的全套成品</button> <span class="muted">已选 '+SELECTIONS[kind].size+' 张；原片保留</span>';}
async function bulkDelete(kind,all){await deleteImages([...SELECTIONS[kind]],all);}
async function deleteImages(images,all){if(!images.length){alert('先勾选成品图片；黄色“选择成品”与绿色确认是不同操作。');return;}
let body={images,all_derived:all};let plan=await api('/api/images/delete-preview','POST',body);if(plan.error){alert(plan.error);return;}
let history=plan.historical_jobs.length?'\n注意：'+plan.historical_jobs.length+' 个历史训练任务含这些图片；它们的快照及既有模型保留，本次删除不改变已开始的训练。':'';
if(!confirm('将物理删除 '+plan.image_count+' 张成品及关联文件，共 '+plan.file_count+' 个文件。\n源目录与待截图原片保留，人工标注无法撤销。'+history+'\n确认删除？'))return;
let result=await api('/api/images/delete','POST',{...body,token:plan.token});if(result.error){alert(result.error);return;}
Object.values(SELECTIONS).forEach(set=>set.clear());REVIEWPLAN=null;document.getElementById('r_write').disabled=true;
document.getElementById('rev_out').textContent='已删除 '+result.deleted+' 张成品。请重新加载整批最终文本。';
await loadCropReport(true);await loadCapGal(true);await refreshDS();bulkToolbar('review');}
async function refreshPower(){if(!WORKSPACE_READY)return;try{let r=await api('/api/activity');let labels={active:'执行中，已请求防休眠（每 10 分钟检查）',idle:'空闲，正常电源策略',unsupported:'当前系统不支持 Windows 防休眠',failed:'请求失败，请检查系统电源设置'};document.getElementById('power_status').textContent='任务防休眠：'+(labels[r.power]||r.power);}catch(e){}}
setInterval(()=>{pollQc();refreshPower();},1500);
document.getElementById('f_steps').addEventListener('change',()=>{if(SEL)syncTaskName();});
async function restoreWorkspace(){try{let r=await api('/api/workspace');
document.getElementById('workspace').value=r.path||r.saved||'';
if(r.path){WORKSPACE_READY=true;document.getElementById('workspace_msg').textContent='已自动打开：'+r.path;await refreshAll();}
else document.getElementById('workspace_msg').textContent=r.error_note||'请选择工作区，成功后自动记住';
}catch(e){document.getElementById('workspace_msg').textContent='工作区恢复失败，请手动打开';}}
(async()=>{await restoreWorkspace();let params=new URLSearchParams(location.search);let panel=params.get('embed');
if(['qc','crop','caption'].includes(panel)){
    let state=await api('/api/v2/state');let name=params.get('dataset');
    if(name&&name!==state.active){document.body.innerHTML='工作集已改变，请从V2页面重新打开';return;}
    if(state.active){document.getElementById('f_workdir').value=state.active;await saveWorkdir();}
    window.v2SelectedImages=kind=>[...(SELECTIONS[kind]||[])];
    showTab(panel);
    if(panel==='caption'){
        window.taskCaption=()=>parent.V2.captionJob(null,false,{folder:val('v_sub')||'all'});
        window.taskFaceCaption=()=>parent.V2.captionJob(null,false,{face_all:true,folder:'all'});
        window.captionToReview=()=>parent.V2.go('review');
        window.capRedo=(fn)=>parent.V2.captionJob(CAPDIR.replace(/\\/g,'/').split('/').pop()+'/'+fn,true);
        document.getElementById('v_trig').closest('div').style.display='none';
        document.getElementById('v_maxside').closest('div').style.display='none';
        window.v2CaptionDraft=()=>{
            if(document.getElementById('promptDialog').open&&ppDirty())
                return {text:'是否保存当前打标提示词？',save:saveCaptionPrompt};
            if(CAPEDIT&&CAPBASE!==JSON.stringify(captionEditorValues('ce')))
                return {text:'是否保存当前图片的标注？',save:capSave};
            if(IVCTX&&IVCTX.baseline!==JSON.stringify(captionEditorValues('iv')))
                return {text:'是否保存当前图片的标注？',save:ivCapSave};
            return null;
        };
        let link=document.querySelector('button[onclick="captionToReview()"]');if(link)link.onclick=()=>parent.V2.go('review');
    }
    if(state.active&&panel==='qc'){let project=await api('/api/v2/project');if(project.project.goal!=='person'){document.getElementById('q_norot').checked=true;document.getElementById('q_ref').disabled=true;}}
}else showTab('qc');})();setInterval(()=>{if(WORKSPACE_READY)refreshQ();},3000);
</script>
<div id="cpModal" class="modal"><div class="mbox">
<div><b>目标已有 <span id="cpExistN"></span> 张图，怎么处理？</b></div>
<div class="muted" id="cpExistMsg"></div>
<div style="margin-top:10px">
<button onclick="doCopyExec('append')">接着编号</button>
<button class="ghost" onclick="cpModalHide()">取消</button>
</div></div></div>
<div id="fsModal" class="modal"><div class="mbox" style="max-width:720px">
<div><b>选择</b> <span id="fsMode" class="muted"></span></div>
<div style="margin:6px 0" id="fsDrives"></div>
<div class="muted" id="fsPath" style="word-break:break-all;font-size:14px"></div>
<div class="muted" id="fsErr" style="color:#f06060"></div>
<div id="fsList" style="max-height:430px;overflow-y:auto;border:1px solid #333a4a;border-radius:6px;margin:6px 0"></div>
<div><button onclick="fsPick()">选定当前目录</button>
<button class="ghost" onclick="fsHide()">取消</button></div>
</div></div>
<div id="rcModal" class="modal"><div class="mbox" style="max-width:860px;max-height:96vh;overflow-y:auto;margin:2% auto">
<div><b id="rcTitle">手动重裁</b> <span class="muted">在大图上拖框，松手即定框，可拖第二遍；点保存写入对应裁剪位（原图在待截图里，原样保留）</span></div>
<div id="rcWrap" style="position:relative;display:inline-block;max-width:100%"></div>
<div style="margin-top:8px"><button onclick="rcSave()">保存重裁</button>
<button class="ghost" onclick="rcHide()">取消</button>
<span id="rcMsg" class="muted"></span></div>
</div></div>
<div id="imgModal" class="modal" onclick="if(event.target===this)ivHide()"><div class="mbox" style="max-width:96vw;margin:2vh auto;display:flex;gap:14px;max-height:94vh;overflow:hidden">
<div style="flex:1 1 auto;min-width:0;display:flex;align-items:center;justify-content:center;background:#0a0c10;border-radius:6px"><img id="ivImg" style="max-width:100%;max-height:86vh;object-fit:contain;border-radius:6px"></div>
<div style="flex:0 0 440px;overflow-y:auto;max-height:86vh;font-size:15px"><div id="ivTitle"></div><div id="ivMeta" class="gmeta"></div><div id="ivEdit" class="ivedit"></div><div style="margin-top:8px"><button class="ghost" onclick="ivHide()">关闭</button> <span id="ivMsg" class="muted"></span></div></div>
</div></div>
<div id="capModal" class="modal"><div class="mbox" style="max-width:720px;max-height:94vh;overflow-y:auto;margin:3% auto">
<div><b id="capTitle">改 caption</b> <span class="muted">保存即覆盖 .vlm.json（自动备份到 _review_backup）</span></div>
<div id="capFields"></div>
<div style="margin-top:8px"><button onclick="capSave()">保存</button>
<button class="ghost" onclick="capHide()">取消</button>
<span id="capMsg" class="muted"></span></div>
</div></div>
</div><!-- /wrap --></body></html>"""


PAGE = PAGE.replace('<!-- qc-gallery-panel -->', (Path(APP_ROOT) / 'ui/qc_gallery.html').read_text(encoding='utf-8'))
PAGE = PAGE.replace('</body>', '<script>' + (Path(APP_ROOT) / 'ui/qc_gallery.js').read_text(encoding='utf-8') + '</script></body>')
PAGE = PAGE.replace('</body>', (Path(APP_ROOT) / 'ui/caption_prompts.html').read_text(encoding='utf-8') + '<script>' + (Path(APP_ROOT) / 'ui/caption_prompts.js').read_text(encoding='utf-8') + '</script></body>')
PAGE = PAGE.replace('<!-- evaluation-panel -->', (Path(APP_ROOT) / 'ui/evaluation.html').read_text(encoding='utf-8'))
PAGE = PAGE.replace('</body>', '<script>' + (Path(APP_ROOT) / 'ui/evaluation.js').read_text(encoding='utf-8') + '</script></body>')

class Server(ThreadingHTTPServer):
    # Windows 下 SO_REUSEADDR 语义会让两个进程同时绑上同一端口还不报错，
    # 必须独占绑定，否则“旧实例占着端口、新实例悄悄顶掉/抢连接”。
    allow_reuse_address = False


class Handler(BaseHTTPRequestHandler):
    server_version = "ZTrainGUI/1.0"

    def _send(self, obj, code=200):
        data = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _body(self):
        try:
            ln = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            ln = 0
        if ln <= 0:
            return {}
        try:
            return json.loads(self.rfile.read(ln).decode("utf-8"))
        except ValueError:
            return {}

    def do_GET(self):
        url = urllib.parse.urlsplit(self.path)
        qs = urllib.parse.parse_qs(url.query)
        if url.path.startswith('/api/v2/') or url.path == '/v2' or url.path.startswith('/v2/'):
            try:v2_api.get(sys.modules[__name__], self, url.path, qs)
            except (ValueError, OSError, TypeError, KeyError) as exc:self._send({'error':str(exc)},400)
            return
        if not ROOT and url.path not in ('/', '/help/training', '/help/evaluation', '/help/base-setup', '/api/drives', '/api/fs', '/api/version', '/api/workspace'):
            self._send({'error': '请先选择工作区'}, 400)
            return
        if url.path == '/api/caption/prompts':
            try:
                goal = project_store.goal_of(Path(ACTIVE_DATASET)) if qs.get('typed') == ['1'] and ACTIVE_DATASET else None
                self._send(caption_prompts.load(ACTIVE_DATASET, goal))
            except (ValueError, OSError) as exc:
                self._send({'error': str(exc)}, 400)
            return
        if url.path.startswith('/api/evaluation/'):
            evaluation_ui.get(sys.modules[__name__], self, url.path, qs)
            return
        if url.path == "/":
            page = PAGE
            if (qs.get('embed') or [''])[0] in ('qc','crop','caption'):
                page = page.replace('</head>', '<style>body{background:#f4f6f2!important;color:#26332f!important}.card,.gcard,.mbox{background:white!important;border-color:#dce4df!important;color:#26332f!important}input,textarea,select{background:white!important;color:#26332f!important;border-color:#dce4df!important}button{background:#276a53!important;color:white!important}button.ghost{background:#f4f6f2!important;color:#276a53!important}.muted,.sub{color:#718078!important}#promptDialog{--prompt-bg:#fff;--prompt-fg:#26332f}.wrap>h1,.wrap>h2,.wrap>div:not([id^="tab-"]):not(.modal){display:none!important}body{padding:0 8px}.wrap{max-width:none}#tabs{display:none!important}</style></head>')
            embed = (qs.get('embed') or [''])[0]
            if embed in ('qc','crop','caption'):
                page = page.replace('</head>', '<style>.wrap>div[id^="tab-"]{display:none!important}#tab-'+embed+'{display:block!important}</style></head>')
            data = page.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        elif url.path == '/api/workspace':
            self._send({'path': ROOT, 'saved': str(machine_settings.load(APP_ROOT).get('workspace') or ''),
                        'error_note': WORKSPACE_RESTORE_NOTE})
        elif url.path in ("/help/training", "/help/evaluation", "/help/base-setup"):
            try:
                filename = {"/help/training":"training-guide.html", "/help/evaluation":"evaluation-guide.html",
                            "/help/base-setup":"windows-base-setup.html"}[url.path]
                data = (Path(APP_ROOT) / "docs" / filename).read_bytes()
            except OSError:
                self._send({'error': '训练说明文件缺失，请复制完整的 app/docs 目录'}, 404)
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        elif url.path == '/api/qc/live':
            job = _qc_current()
            if not job:
                self._send({'job': None}); return
            progress = Path(ACTIVE_DATASET) / job['progress']
            policy.no_links(ACTIVE_DATASET, progress)
            try:
                offset = int((qs.get('cursor') or ['0'])[0])
                if (qs.get('id') or [''])[0] != job['id']:
                    offset = 0
                payload = qc_live.read_progress(progress, offset)
                excluded = cp.read_json(Path(ACTIVE_DATASET) / '.project/qc_exclusions.json', {}).get(job['report'], [])
                hidden = qc_review.hidden(ACTIVE_DATASET, Path(ACTIVE_DATASET) / job['report'])
                self._send(dict(payload, job=job, excluded=excluded, hidden=hidden))
            except (OSError, ValueError) as exc:
                self._send({'error': str(exc)}, 400)
        elif url.path == '/api/activity':
            jobs = [j for j in _jobs if j.get('status') == 'running']
            qc = _qc_safe(_qc_job) if _qc_job else None
            if qc and qc.get('status') in ('starting', 'running'):
                jobs.append(qc)
            states = [j.get('power_state', 'starting') for j in jobs]
            self._send({'active': bool(jobs), 'power': ('unsupported' if os.name != 'nt' else
                        ('failed' if 'failed' in states else ('active' if jobs else 'idle')))})
        elif url.path == "/api/datasets":
            custom = (qs.get("custom") or [""])[0].strip()
            if custom:
                fs = _resolve_fs(custom)
                if not os.path.isdir(fs):
                    self._send({"error": "路径不存在或不是文件夹"})
                    return
                info = scan_one(fs, custom.strip().strip("\"'"))
                if info is None:
                    self._send({"error": "该文件夹下没有含图片的子文件夹"})
                    return
                info["prompts"] = prompts_for(info)
                self._send({"roots": [info]})
                return
            roots, suggested = scan_datasets()
            for r in roots:
                r["prompts"] = prompts_for(r)
            self._send({"roots": roots, "suggested_workdir": suggested})
        elif url.path == "/api/glossary":
            try:
                sys.path.insert(0, os.path.join(APP_ROOT, "scripts"))
                import review_center as _rc
                self._send({"terms": _rc.load_glossary()})
            except Exception as e:
                self._send({"error": str(e)[:200]}, 500)
        elif url.path == "/api/ollama/models":
            try:
                host = _ollama_host()
                self._send({"host": host, "models": [{"name": n} for n in _ollama_models(host)]})
            except Exception as e:
                self._send({"host": _ollama_host(), "models": [],
                            "error": "Ollama连不上：%s" % str(e)[:150]})
                return
        elif url.path == "/api/subdirs":
            rp = _resolve_fs((qs.get("root") or [""])[0])
            subs = []
            if os.path.isdir(rp):
                for sub in sorted(os.listdir(rp)):
                    sp = os.path.join(rp, sub)
                    if not os.path.isdir(sp) or sub.startswith(("_", ".")):
                        continue
                    n = sum(1 for f in os.listdir(sp)
                            if f.lower().endswith(IMG_EXTS))
                    if n:
                        subs.append({"name": sub, "images": n})
            self._send({"subdirs": subs})
        elif url.path == "/api/settings":
            d = _load_settings()
            if "comfy_addr" not in d:
                d["comfy_addr"] = "http://127.0.0.1:8188"
            if "ollama_host" not in d:
                d["ollama_host"] = "http://127.0.0.1:11434"
            self._send(d)
        elif url.path == "/api/comfyui/loras":
            self._send({"loras": _scan_outputs()})
        elif url.path == "/api/version":
            self._send({"ver": GUI_VER})
        elif url.path == "/api/caps":
            resolved, errors = {}, {}
            for kind in ('qc', 'crop', 'caption', 'review', 'train'):
                try:
                    resolved[kind] = _compute_python(kind)
                except ValueError as exc:
                    errors[kind] = str(exc)
            face = os.path.isfile(os.path.join(RESOURCE_ROOT, 'models', 'insightface', 'models', 'buffalo_l', 'det_10g.onnx'))
            vlm = any(_vlm_model_ready(RESOURCE_ROOT, m) for m in ('4b', '8b'))
            self._send({'qc': 'qc' in resolved and face, 'crop': 'crop' in resolved and face,
                        'caption': 'caption' in resolved and vlm, 'review_ai': 'review' in resolved and vlm,
                        'train': 'train' in resolved and os.path.isfile(AI_RUN),
                        'python': resolved, 'errors': errors,
                        'note': '仅检查解释器、依赖和模型是否存在，尚未验证 GPU 或实际运行'})
        elif url.path == "/api/drives":
            import string as _st
            ds = []
            for L in _st.ascii_uppercase:
                p = L + ":\\"
                if os.path.isdir(p):
                    try:
                        import shutil as _su
                        free = round(_su.disk_usage(p).free / 1024 ** 3, 1)
                    except OSError:
                        free = -1
                    ds.append({"letter": L, "path": p, "free_gb": free})
            self._send({"drives": ds})
        elif url.path == "/api/fs":
            p = _resolve_fs((qs.get("path") or [""])[0]) or (ROOT or APP_ROOT).replace("/", os.sep)
            mode = (qs.get("mode") or ["dir"])[0]
            if not os.path.isdir(p):
                self._send({"error": "目录不存在"})
                return
            try:
                entries = sorted(os.listdir(p))
            except OSError as e:
                self._send({"error": str(e)[:150]})
                return
            dirs, files = [], []
            for e in entries:
                if e.startswith("$") or e.startswith("System Volume"):
                    continue
                fp = os.path.join(p, e)
                if os.path.isdir(fp):
                    try:
                        n = 0
                        sample = ""
                        with os.scandir(fp) as it:
                            for _e in it:
                                if _e.is_file() and _e.name.lower().endswith(
                                        (".jpg", ".jpeg", ".png", ".webp", ".bmp")):
                                    if not sample:
                                        sample = _e.name
                                    n += 1
                                    if n >= 1000:
                                        break
                    except OSError:
                        n, sample = -1, ""
                    dirs.append({"name": e, "images": n, "sample": sample})
                elif mode == "file" and e.lower().endswith(
                        (".jpg", ".jpeg", ".png", ".webp", ".bmp")):
                    files.append(e)
            parent = os.path.dirname(p.rstrip(os.sep))
            self._send({"path": p, "parent": parent if os.path.isdir(parent) else "",
                        "dirs": dirs[:500], "files": files[:500]})
        elif url.path == "/api/img":
            f = (_resolve_fs((qs.get("f") or [""])[0]))
            if not os.path.isfile(f) or os.path.splitext(f)[1].lower() not in (
                    ".jpg", ".jpeg", ".png", ".webp", ".bmp"):
                self._send({"error": "not an image"}, 404)
                return
            try:
                try:
                    from PIL import Image as _PI
                    _has_pil = True
                except ImportError:
                    _has_pil = False
                if _has_pil:
                    im = _PI.open(f)
                    try:
                        from PIL import ImageOps as _PIO
                        im = _PIO.exif_transpose(im)
                    except Exception:
                        pass
                    im = im.convert("RGB")
                    if (qs.get("thumb") or [""])[0]:
                        im.thumbnail((384, 384), _PI.LANCZOS)
                    import io as _io
                    buf = _io.BytesIO()
                    im.save(buf, "JPEG", quality=82)
                    data = buf.getvalue()
                    ctype = "image/jpeg"
                else:
                    with open(f, "rb") as fh:
                        data = fh.read()
                    ext = os.path.splitext(f)[1].lower()
                    ctype = "image/png" if ext == ".png" else "image/jpeg"
            except Exception as e:
                self._send({"error": str(e)[:200]}, 500)
                return
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Cache-Control", "max-age=3600")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        elif url.path == "/api/qc/reports":
            reps = []
            import glob as _glob
            pats = ([os.path.join(LOG_DIR, "*_photo_report.json"),
                     os.path.join(ACTIVE_DATASET, "*_photo_report.json")]
                    if ACTIVE_DATASET else [])
            if ACTIVE_DATASET:
                pats.append(os.path.join(ACTIVE_DATASET, '.project', 'qc', '*', '*_photo_report.json'))
            for p in sorted(set(sum([_glob.glob(p) for p in pats], []))):
                try:
                    d = json.load(open(p, encoding="utf-8"))
                    reps.append({"file": os.path.relpath(p, ROOT).replace("\\", "/"),
                                 "src": d.get("src", ""),
                                 "mtime": os.path.getmtime(p),
                                 "summary": d.get("summary", {})})
                except (OSError, ValueError):
                    continue
            reps.sort(key=lambda r: r["mtime"], reverse=True)
            self._send({"reports": reps})
        elif url.path == "/api/qc/report":
            fn = (qs.get("file") or [""])[0].replace("/", os.sep)
            p = os.path.abspath(os.path.join(ROOT, fn))
            if not fn.endswith("_photo_report.json") or not ACTIVE_DATASET \
                    or not ds_store.within(Path(ACTIVE_DATASET), Path(p)) or not os.path.isfile(p):
                self._send({"error": "报告不存在"}, 404)
                return
            try:
                with open(p, encoding='utf-8') as f:
                    report = json.load(f)
                lookup = ds_store.imported_original_map(Path(ACTIVE_DATASET), report.get('src'))
                # Legacy basename maps are used only for reports with no modern matching imports.
                if not lookup and not (Path(ACTIVE_DATASET) / '.project/imports.json').is_file():
                    lookup = ds_store.imported_original_map(Path(ACTIVE_DATASET))
                key = Path(p).relative_to(Path(ACTIVE_DATASET)).as_posix()
                excluded = cp.read_json(Path(ACTIVE_DATASET) / '.project/qc_exclusions.json', {}).get(key, [])
                report['items'] = [x for x in report.get('items', []) if x.get('file') not in excluded]
                report['_report'] = str(p)
                report['_hidden'] = qc_review.hidden(ACTIVE_DATASET, Path(p))
                for item in report.get('items', []):
                    if isinstance(item, dict) and item.get('file') in lookup:
                        item['local_path'] = lookup[item['file']]
                self._send(report)
            except ValueError:
                self._send({"error": "报告损坏"}, 500)
        elif url.path == "/api/crop/report":
            rp = _resolve_fs((qs.get("root") or [""])[0])
            if not os.path.isdir(rp):
                self._send({"error": "工作集不存在"})
                return
            try:
                rep, _ = _load_crop_report(rp)
            except (OSError, ValueError):
                self._send({"error": "没有截图报告（先跑截图）"})
                return
            deleted = cp.read_json(Path(rp) / '.project/deleted_images.json', {})
            pairs = []
            for it in rep.get("items", []):
                stem = os.path.splitext(it.get("file", ""))[0]
                b = _find_crop_file(rp, stem, "body")
                f = _find_crop_file(rp, stem, "face")
                pairs.append({"stem": stem, "status": it.get("status", ""),
                              "body": os.path.relpath(b, rp).replace("\\", "/") if b else "",
                              "face": os.path.relpath(f, rp).replace("\\", "/") if f else "",
                              "item": it,
                              "deleted": [rel for rel in deleted if Path(rel).stem in (stem + '_crop', stem + '_face')]})
            self._send({"root": rp, "report": rep, "pairs": pairs,
                        "confirm": _load_crop_confirm(rp),
                        "versions": {rel: str((Path(rp) / rel).stat().st_mtime_ns) for pair in pairs for rel in (pair["body"], pair["face"]) if rel}})
        elif url.path == "/api/crop/source":
            rp = _resolve_fs((qs.get("root") or [""])[0])
            stem = os.path.basename((qs.get("stem") or [""])[0])
            try:
                rep, _ = _load_crop_report(rp)
            except (OSError, ValueError):
                self._send({"error": "没有截图报告"})
                return
            item = next((it for it in rep.get("items", [])
                         if os.path.splitext(it.get("file", ""))[0] == stem), None)
            if item is None:
                self._send({"error": "报告里没有这张"})
                return
            try:
                source = ds_store.resolve_original(Path(rp), rep, item["file"])
            except (ValueError, OSError) as e:
                self._send({"error": str(e)}, 400)
                return
            self._send({"src": str(source), "rot": item.get("rot_applied_ccw", 0),
                        "status": item.get("status", "")})
        elif url.path == '/api/crop/original':
            rp = _resolve_fs((qs.get('root') or [''])[0])
            stem = os.path.basename((qs.get('stem') or [''])[0])
            try:
                require_active_path(rp)
                rep, _ = _load_crop_report(rp)
                item = next(it for it in rep.get('items', []) if os.path.splitext(it.get('file', ''))[0] == stem)
                from PIL import Image as _PI, ImageOps as _PIO
                import io
                im = _PIO.exif_transpose(_PI.open(ds_store.resolve_original(Path(rp), rep, item['file']))).convert('RGB')
                angle = int(item.get('rot_applied_ccw') or 0)
                if angle not in (0, 90, 180, 270):
                    raise ValueError('旋转角度无效')
                if angle:
                    im = im.rotate(angle, expand=True)
                buf = io.BytesIO()
                im.save(buf, 'JPEG', quality=90)
                data = buf.getvalue()
                self.send_response(200)
                self.send_header('Content-Type', 'image/jpeg')
                self.send_header('Content-Length', str(len(data)))
                self.end_headers()
                self.wfile.write(data)
            except (ValueError, OSError, StopIteration, KeyError) as exc:
                self._send({'error': str(exc) or '原图不存在'}, 400)
        elif url.path == "/api/caption/list":
            dp = _resolve_fs((qs.get("dir") or [""])[0])
            if not os.path.isdir(dp):
                self._send({"error": "目录不存在"})
                return
            items = []
            for fn in sorted(os.listdir(dp)):
                if not fn.lower().endswith(IMG_EXTS):
                    continue
                base = os.path.splitext(fn)[0]
                jp = os.path.join(dp, base + ".vlm.json")
                data = None
                if os.path.isfile(jp):
                    try:
                        data = json.load(open(jp, encoding="utf-8"))
                    except ValueError:
                        data = {"_broken": True}
                items.append({"file": fn, "has": data is not None,
                              "broken": bool(data and data.get("_broken")),
                              "data": data})
            cf = os.path.join(dp, "_caption_confirm.json")
            try:
                confirm = json.load(open(cf, encoding="utf-8"))
            except (OSError, ValueError):
                confirm = {}
            self._send({"dir": dp, "items": items, "confirm": confirm})
        elif url.path == "/api/review/airesult":
            dp = _resolve_fs((qs.get("dir") or [""])[0])
            jp = os.path.join(dp, "_aireview.json") if os.path.isdir(dp) else ""
            if not jp or not os.path.isfile(jp):
                self._send({"error": "还没有AI审查结果（先跑③ AI审查，等任务完成）"})
                return
            try:
                self._send(json.load(open(jp, encoding="utf-8")))
            except ValueError:
                self._send({"error": "_aireview.json 已损坏"})
                return
        elif url.path == "/api/queue":
            with _lock:
                self._send({"running": _running,
                            "jobs": [dict(j, proc=None) for j in _jobs], "warnings": dict(_queue_warnings)})
        elif url.path == "/api/tail":
            jid = (qs.get("id") or [""])[0]
            try:
                with _lock:
                    job = _find_job(jid)
                    snap = dict(job, proc=None) if job else None
            except ValueError as exc:
                self._send({'error': str(exc)}, 400)
                return
            if job is None:
                self._send({"error": "no such job"}, 404)
                return
            snap["lines"] = tail_log(job)
            try:
                snap["log_mtime"] = time.strftime(
                    "%m-%d %H:%M:%S",
                    time.localtime(os.path.getmtime(
                        _job_log(job))))
            except OSError:
                snap["log_mtime"] = ""
            self._send(snap)
        else:
            self._send({"error": "not found"}, 404)

    def do_POST(self):
        with _mutation_lock:
            try:
                self._do_POST()
            except (ValueError, OSError, TypeError, KeyError) as exc:
                self._send({'error': str(exc)}, 400)

    def _do_POST(self):
        url = urllib.parse.urlsplit(self.path)
        body = self._body()
        if url.path.startswith('/api/v2/'):
            v2_api.post(sys.modules[__name__], self, url.path, body)
            return
        if _snapshotting and _same_dataset(_snapshot_dataset, ACTIVE_DATASET) and url.path not in ('/api/workspace', '/api/settings', '/api/stop', '/api/start', '/api/remove', '/api/retry', '/api/resume', '/api/clear_done', '/api/open', '/api/qc/stop', '/api/qc/start', '/api/qc/exclude'):
            self._send({'error': '正在固定训练输入，请稍后再修改数据集'}, 409)
            return
        if url.path == '/api/workspace':
            try:
                select_workspace(str(body.get('path') or ''))
                self._send({'ok': True, 'path': ROOT})
            except (ValueError, OSError) as e:
                self._send({'error': str(e)}, 400)
            return
        if not ROOT:
            self._send({'error': '请先选择工作区'}, 400)
            return
        global_queue_routes = ('/api/start', '/api/stop', '/api/remove', '/api/clear_done', '/api/retry', '/api/resume', '/api/open')
        if url.path != '/api/settings' and url.path not in global_queue_routes and not ACTIVE_DATASET:
            self._send({'error': '请先选择工作数据集'}, 400)
            return
        if url.path == '/api/caption/prompts':
            path = caption_prompts.location(ACTIVE_DATASET)
            policy.assert_writable(Path(ACTIVE_DATASET), path)
            params = urllib.parse.parse_qs(url.query)
            goal = project_store.goal_of(Path(ACTIVE_DATASET)) if params.get('typed') == ['1'] else None
            self._send(caption_prompts.update(ACTIVE_DATASET, body, goal))
            return
        if url.path.startswith('/api/evaluation/'):
            evaluation_ui.post(sys.modules[__name__], self, url.path, body)
            return
        if url.path == '/api/qc/start':
            self._send(start_qc(body)); return
        if url.path == '/api/qc/stop':
            if _qc_job and _qc_job.get('_dataset') == ACTIVE_DATASET:
                _qc_job['stop_requested'] = True
            self._send({'ok': True}); return
        if url.path == '/api/qc/visibility':
            report = Path(_resolve_fs(str(body.get('report') or '')))
            require_active_path(str(report))
            self._send(qc_review.update(ACTIVE_DATASET, report, body.get('files'), body.get('hide')))
            return
        if url.path == '/api/qc/exclude':
            report = Path(_resolve_fs(str(body.get('report') or '')))
            require_active_path(str(report))
            if not report.name.endswith('_photo_report.json'):
                raise ValueError('体检报告无效')
            names = body.get('files') or []
            if not isinstance(names, list) or not all(isinstance(x, str) and Path(x).name == x for x in names):
                raise ValueError('选片文件名无效')
            exclusions = Path(ACTIVE_DATASET) / '.project' / 'qc_exclusions.json'
            doc = cp.read_json(exclusions, {})
            key = report.relative_to(Path(ACTIVE_DATASET)).as_posix()
            doc[key] = sorted(set(doc.get(key, [])) | set(names))
            ds_store.atomic_json(exclusions, doc)
            self._send({'ok': True, 'excluded': len(names)}); return
        if url.path in ('/api/images/delete-preview', '/api/images/delete'):
            _assert_deletable()
            names = _relative_images(body.get('images'))
            all_derived = bool(body.get('all_derived'))
            if url.path.endswith('delete-preview'):
                plan = cleanup.preview(Path(ACTIVE_DATASET), names, all_derived)
                self._send({key: plan[key] for key in ('token', 'images', 'image_count', 'file_count', 'historical_jobs', 'note')})
            else:
                self._send(cleanup.execute(Path(ACTIVE_DATASET), names, body.get('token'), all_derived))
            return
        guarded = {
            '/api/caption/preview': 'dir', '/api/caption/export': 'dir',
            '/api/caption/confirm': 'dir', '/api/caption/save': 'dir',
            '/api/review/run': 'dir', '/api/crop/confirm': 'root',
            '/api/crop/rotate': 'root', '/api/crop/revert': 'root',
            '/api/crop/clear': 'root', '/api/crop/delpart': 'root',
            '/api/crop/recrop': 'root', '/api/add': 'dataset', '/api/preview': 'dataset',
        }
        edit_routes = set(guarded) - {'/api/add', '/api/preview', '/api/caption/preview'}
        if _dataset_busy(ACTIVE_DATASET) and url.path in edit_routes:
            self._send({'error': '任务正在使用数据集，请等待完成或先停止后再修改'}, 409); return
        if url.path in guarded:
            try:
                require_active_path(str(body.get(guarded[url.path]) or ''))
                if body.get('file'):
                    filename = str(body['file'])
                    if Path(filename).name != filename or '\\' in filename:
                        raise ValueError('文件名无效')
                    require_active_path(str(Path(_resolve_fs(str(body.get(guarded[url.path]) or ''))) / filename))
            except ValueError as e:
                self._send({'error': str(e)}, 400)
                return
        if url.path == '/api/crop/clear':
            self._send({'error': '开发版暂不支持整批清空，请保留已有成果'}, 400)
            return
        if url.path == '/api/pipeline':
            source = Path(_resolve_fs(str(body.get('source') or '')))
            trigger = str(body.get('trigger') or '').strip()
            if not source.is_dir() or not str(body.get('source') or '').strip():
                self._send({'error': '请选择存在的原图目录'}, 400); return
            if not trigger or not re.fullmatch(r'[A-Za-z0-9_-]+', trigger):
                self._send({'error': '触发词请使用英文字母、数字、下划线或连字符'}, 400); return
            for kind in ('qc', 'crop', 'caption', 'train'):
                _compute_python(kind)
            if not os.path.isfile(AI_RUN):
                self._send({'error': '缺少完整运行环境或训练器，无法执行一键流程'}, 400); return
            model = next((m for m in ('4b', '8b') if _vlm_model_ready(RESOURCE_ROOT, m)), None)
            if not model:
                self._send({'error': '缺少 Qwen3-VL 4B 或 8B 模型，无法自动打标'}, 400); return
            policy.protect_source(Path(ACTIVE_DATASET), source)
            with _lock:
                jid = _next_id()
                name = 'auto_' + time.strftime('%Y%m%d_%H%M%S') + '_' + jid
                job = {'id': jid, 'kind': 'pipeline', 'name': name, 'source': str(source),
                       'trigger': trigger, 'caption_model': model, 'caption_prompt': caption_prompts.selected(ACTIVE_DATASET), 'dataset': ACTIVE_DATASET, 'target': str(source),
                       'output_rel': str(Path(ACTIVE_DATASET) / 'training' / name),
                       'status': 'queued', 'exit_code': None, 'created': time.strftime('%Y-%m-%d %H:%M:%S')}
                _enqueue(job)
            self._send(dict(job)); return
        if url.path == "/api/add":
            err = self._check_job(body)
            if err:
                self._send({"error": err}, 400)
                return
            pending = [n for sub in body['repeats'] for n in ds_store.pending_reviews(Path(ACTIVE_DATASET), Path(ACTIVE_DATASET) / sub)]
            if pending and body.get('allow_unconfirmed') is not True:
                self._send({'needs_confirmation': True, 'pending': pending, 'message': '图片修改后尚未确认标注，仍要加入训练队列？将使用执行时的图片和 txt，确认标记保持不变。'})
                return
            with _lock:
                jid = _next_id()
                name = re.sub(r"[\\/:*?\"<>|]", "_", body["name"]) or jid
                lora = re.sub(r"[\\/:*?\"<>|\s]", "_", name)
                if (Path(ACTIVE_DATASET) / 'training' / name).exists():
                    self._send({'error': '训练输出目录已存在，请使用新任务名'}, 400)
                    return
                prompts = [p.strip() for p in body["prompts"]]
                raw_names = body.get("sample_names") or []
                if not isinstance(raw_names, list) or len(raw_names) != len(prompts):
                    self._send({"error": "验证图名称与张数不一致，请刷新页面重填"})
                    return
                names = [re.sub(r"[\\/:*?\"<>|]", "_", str(x).strip()) or ("pic%d" % (i + 1))
                         for i, x in enumerate(raw_names)]
                job = {
                    "id": jid, "name": name, "lora_name": lora,
                    "sample_names": names, "allow_unconfirmed": body.get("allow_unconfirmed") is True,
                    "dataset": body["dataset"], "trigger": body.get("trigger", ""),
                    "lang": body.get("lang", ""),
                    "steps": int(body["steps"]), "save_every": int(body["save_every"]),
                    "resolution_label": body.get("resolution_label", "512+768+1024"),
                    "lr": body.get("lr", "1e-4"),
                    "rank": int(body.get("rank", 16)),
                    "accum": int(body.get("accum", 1)),
                    "repeats": {k: int(v) for k, v in body["repeats"].items()},
                    "prompts": list(body["prompts"]),
                    "output_rel": "%s/training/%s" % (body["dataset"], name),
                    "status": "queued", "exit_code": None,
                    "config": "", "log": "",
                    "created": time.strftime("%Y-%m-%d %H:%M:%S"),
                }
                _enqueue(job)
                self._send(dict(job, proc=None))
        elif url.path == "/api/preview":
            err = self._check_job(body, preview=True)
            if err:
                self._send({"error": err}, 400)
                return
            try:
                tmp = dict(body, name="预览",
                           lora_name="preview",
                           repeats={k: int(v) for k, v in body["repeats"].items()},
                           steps=int(body["steps"]), save_every=int(body["save_every"]),
                           rank=int(body.get("rank", 16)), accum=int(body.get("accum", 1)))
                self._send({"yaml": dump_yaml(build_config(tmp))})
            except RuntimeError as e:
                self._send({"error": str(e)}, 500)
        elif url.path == "/api/translate":
            text = str(body.get("text") or "").strip()
            if not text:
                self._send({"error": "空文本"})
                return
            want = str(body.get("model") or "").strip()
            host = _ollama_host()
            names, host_err = [], ""
            try:
                names = _ollama_models(host)
            except Exception as e:
                host_err = str(e)[:150]
            model = ""
            if want and want in names:
                model = want
            else:
                import re as _re2
                for pat in (r"qwen2\.5", r"qwen"):
                    hit = next((n for n in names if _re2.search(pat, n, _re2.I)), "")
                    if hit:
                        model = hit
                        break
                if not model and names:
                    model = names[0]
            last_err = host_err or "无可用模型"
            if model:
                try:
                    en = _ollama_translate(host, model, text)
                    if en:
                        self._send({"en": en, "via": "ollama", "model": model})
                        return
                    last_err = "模型返回空"
                except Exception as e:
                    last_err = str(e)[:150]
            if body.get('strict'):
                self._send({'error': 'Ollama翻译失败：' + last_err}, 400)
                return
            en, hits = _glossary_zh2en(text)
            self._send({"en": en, "via": "glossary", "hits": hits,
                        "note": "Ollama不可用(%s)，已用词表直配，未命中部分保留原文" % last_err})
        elif url.path == "/api/task/add":
            resp = self._add_task(body)
            self._send(resp[0], resp[1] if len(resp) > 1 else 200)
        elif url.path in ("/api/caption/preview", "/api/caption/export"):
            try:
                args = (_resolve_fs(str(body.get('dir') or '')), str(body.get('trigger') or '').strip(),
                        str(body.get('lang') or 'cn'), str(body.get('bind') or 'on'))
                if url.path.endswith('/preview'):
                    result = cp.preview(*args)
                else:
                    with _lock:
                        if _dataset_busy(ACTIVE_DATASET):
                            raise ValueError('训练正在读取数据，请结束训练后再写入 caption')
                        pending = ds_store.pending_reviews(Path(ACTIVE_DATASET), Path(args[0]))
                        if pending:
                            if body.get('allow_unconfirmed') is not True:
                                self._send({'needs_confirmation': True, 'pending': pending, 'message': '图片旋转、重裁或回退后尚未确认标注，仍要写入？确认标记将保持不变。'})
                                return
                        result = cp.export_reviewed(*args, str(body.get('token') or ''), body.get('edits'))
                self._send(result)
            except (ValueError, OSError, TypeError) as exc:
                self._send({'error': str(exc)}, 400)
        elif url.path == "/api/review/run":
            op = str(body.get("op") or "")
            if op == "apply-vlm":
                self._send({"error": "请刷新页面，使用④加载整批最终文本后的一键写入"}, 400)
                return
            dp = _resolve_fs(str(body.get("dir") or ""))
            if op not in ("scan", "contra", "apply-terms", "apply-vlm") or not os.path.isdir(dp):
                self._send({"error": "参数错误"})
                return
            argv = [sys.executable, os.path.join(APP_ROOT, "scripts", "review_center.py"),
                    op, "--dir", dp]
            if op in ("contra", "apply-vlm"):
                if op == "apply-vlm":
                    trig = str(body.get("trigger") or "").strip()
                    if not trig:
                        self._send({"error": "触发词不能为空"})
                        return
                    argv += ["--trigger", trig]
                elif str(body.get("trigger") or "").strip():
                    argv += ["--trigger", str(body["trigger"])]
                if op == "apply-vlm":
                    argv += ["--bind", str(body.get("bind") or ""),
                             "--lang", str(body.get("lang") or "en")]
            if op == "contra" and str(body.get("photo_report") or "").strip():
                argv += ["--photo-report", str(body["photo_report"])]
            if op == "apply-terms":
                if not str(body.get("terms") or "").strip():
                    self._send({"error": "删词不能为空"})
                    return
                argv += ["--terms", str(body["terms"]), "--mode",
                         str(body.get("mode") or "strict")]
                if body.get("apply"):
                    argv += ["--apply"]
            if op == "apply-vlm" and body.get("apply"):
                argv += ["--apply"]
            try:
                proc = subprocess.run(argv, cwd=ACTIVE_DATASET, capture_output=True, timeout=180,
                                      env={**os.environ, "PYTHONUTF8": "1",
                                           "PYTHONIOENCODING": "utf-8"})
                out = (proc.stdout or b"").decode("utf-8", "replace")[-8000:]
                err = (proc.stderr or b"").decode("utf-8", "replace")[-1000:]
                self._send({"ok": proc.returncode == 0, "output": out, "stderr": err})
            except subprocess.TimeoutExpired:
                self._send({"error": "超时（180秒）"})
                return
        elif url.path == "/api/settings":
            if 'workdir' in body:
                try:
                    select_dataset(str(body['workdir']).strip())
                except (ValueError, OSError) as e:
                    self._send({'error': str(e)}, 400)
                    return
            if not ACTIVE_DATASET:
                self._send({'error': '请先选择工作数据集'}, 400)
                return
            d = _load_settings()
            d.update({k: body[k] for k in ("comfy_addr", "workdir", "ollama_host") if k in body})
            try:
                _save_settings(d)
            except OSError as e:
                self._send({'error': '设置保存失败：' + str(e)}, 500)
                return
            self._send({"ok": True})
        elif url.path == "/api/comfyui/loras":
            self._send({"loras": _scan_outputs()})
        elif url.path == "/api/retry":
            with _lock:
                src = _find_job(body.get("id"))
                if src is None or src["status"] not in ("failed", "stopped"):
                    self._send({"error": "只能重试失败/已停的任务"})
                    return
                jid = _next_id(str(_job_dataset(src)))
                job = dict(src)
                is_train = src.get('kind', 'train') == 'train'
                new_name = '%s_retry_%s' % (src['name'], jid)
                job.pop('_order', None)
                job.update({
                    "id": jid,
                    "name": new_name,
                    "lora_name": re.sub(r'\s', '_', new_name) if is_train else '',
                    "output_rel": (os.path.join(str(_job_dataset(src)), 'training', new_name).replace('\\', '/')
                                   if is_train else src['output_rel']),
                    "status": "queued", "exit_code": None,
                    "config": "", "log": "",
                    "created": time.strftime("%Y-%m-%d %H:%M:%S"),
                })
                for key in ('started', 'finished', 'proc', 'snapshot', 'resume_from', 'resume_step',
                            'resume_optimizer', 'resume_scheduler', 'resource_fingerprint', 'config_fingerprint', 'error',
                            'stop_requested', 'remove_requested'):
                    job.pop(key, None)
                if is_train:
                    job['dataset'] = str(_job_dataset(src))
                _enqueue(job)
                self._send(dict(job, proc=None))
        elif url.path == '/api/resume':
            with _lock:
                src = _find_job(body.get('id'))
                if src is None or src.get('kind', 'train') not in ('train', 'pipeline', 'v2_pipeline') or src.get('status') not in ('failed', 'stopped'):
                    self._send({'error': '只能恢复已停止或失败的训练任务'}, 400)
                    return
                jobid = str(src['id'])
                if not jobid.isalnum():
                    self._send({'error': '旧任务编号无效'}, 400)
                    return
                steps = [step for step in checkpoints.checkpoint_steps(_job_dataset(src), jobid)
                         if step < int(src.get('steps') or 0)]
                if not steps:
                    self._send({'error': '没有低于任务总步数的配套续训断点'}, 400)
                    return
                jid = _next_id(str(_job_dataset(src)))
                name = re.sub(r'[\\/:*?"<>|]', '_', '%s_resume_%s' % (src['name'], jid))
                job = dict(src)
                job.pop('_order', None)
                job.update({'id': jid, 'kind': 'train', 'name': name, 'lora_name': re.sub(r'\s', '_', name),
                            'dataset': str(_job_dataset(src)),
                            'output_rel': os.path.join(str(_job_dataset(src)), 'training', name).replace('\\', '/'),
                            'resume_from': {'job': jobid, 'step': steps[0]},
                            'status': 'queued', 'exit_code': None, 'config': '', 'log': '',
                            'created': time.strftime('%Y-%m-%d %H:%M:%S')})
                for key in ('started', 'finished', 'proc', 'resume_step', 'resume_optimizer', 'resume_scheduler', 'resource_fingerprint', 'error'):
                    job.pop(key, None)
                _enqueue(job)
                self._send({'ok': True, 'id': jid, 'step': steps[0]})
        elif url.path == "/api/copy":
            src = _resolve_fs(str(body.get("src") or ""))
            dst_name = re.sub(r"[\\/:*?\"<>|]", "_", str(body.get("dst") or "").strip())
            stems = body.get("files") or body.get("stems") or []
            mode = str(body.get("mode") or "")
            if dst_name != os.path.basename(ACTIVE_DATASET):
                self._send({'error': '目标必须是当前工作数据集'}, 400)
                return
            if not src or not os.path.isdir(src):
                self._send({"error": "原图目录不存在（原目录只读，不会动它）"})
                return
            if not dst_name:
                self._send({"error": "目标数据集名不能为空"})
                return
            if not isinstance(stems, list) or not stems:
                self._send({"error": "没有勾选任何图"})
                return
            tdir = os.path.join(ROOT, dst_name, "待截图")
            os.makedirs(tdir, exist_ok=True)
            import glob as _glob2
            existing = sorted(os.path.basename(p) for p in
                              _glob2.glob(os.path.join(tdir, "[0-9][0-9][0-9].jpg")))
            if not mode:
                nums = [int(f[:3]) for f in existing]
                self._send({"need_choice": bool(existing), "existing": len(existing),
                            "next": (max(nums) + 1) if nums else 1})
                return
            if mode == "cancel":
                self._send({"ok": True, "cancelled": True})
                return
            if mode == 'overwrite':
                self._send({'error': '为保护已有审查成果，开发版只支持追加导入'}, 400)
                return
            if mode == 'append':
                policy.protect_source(Path(ACTIVE_DATASET), Path(src))
                paths, missing = [], []
                for stem in stems:
                    stem = str(stem)
                    if os.path.basename(stem) != stem or '\\' in stem:
                        self._send({'error': '原图文件名无效'}, 400)
                        return
                    if body.get('files'):
                        if Path(stem).suffix.lower() not in IMG_EXTS:
                            raise ValueError('不支持的原图格式')
                        candidate = os.path.join(src, stem)
                        match = candidate if os.path.isfile(candidate) else None
                    else:
                        matches = [os.path.join(src, stem + ext) for ext in IMG_EXTS if os.path.isfile(os.path.join(src, stem + ext))]
                        if len(matches) > 1:
                            raise ValueError('同名不同扩展名原图有歧义，请刷新后重选')
                        match = matches[0] if matches else None
                    if match:
                        paths.append(Path(match))
                    else:
                        missing.append(stem)
                try:
                    result = ds_store.import_originals(Path(ACTIVE_DATASET), paths)
                    self._send({'ok': True, 'copied': len(result['added']),
                                'missing': missing, 'duplicates': result['duplicates'],
                                'dst': os.path.join(dst_name, '待截图').replace('\\', '/')})
                except (OSError, ValueError) as exc:
                    self._send({'error': str(exc)}, 400)
                return
            if mode not in ("append", "overwrite"):
                self._send({"error": "未知模式"})
                return
            if mode == "overwrite" and existing:
                trash = os.path.join(ROOT, dst_name, "_trash_%s" % time.strftime("%Y%m%d_%H%M%S"))
                os.makedirs(trash, exist_ok=True)
                for f in existing:
                    try:
                        os.rename(os.path.join(tdir, f), os.path.join(trash, f))
                    except OSError:
                        pass
                existing = []
            nums = [int(f[:3]) for f in existing]
            nxt = (max(nums) + 1) if nums else 1
            mp = os.path.join(ROOT, dst_name, "_src_map.txt")
            copied, missing = [], []
            exts = (".jpg", ".jpeg", ".png", ".webp")
            import shutil as _sh
            with open(mp, "w" if mode == "overwrite" else "a", encoding="utf-8") as mf:
                if mode == "overwrite":
                    mf.write("# 源文件对照表（新编号 | 源文件名）\n")
                for st in stems:
                    sp = None
                    for e in exts:
                        c = os.path.join(src, st + e)
                        if os.path.isfile(c):
                            sp = c
                            break
                    if sp is None:
                        missing.append(st)
                        continue
                    nn = "%03d.jpg" % nxt
                    try:
                        _sh.copy2(sp, os.path.join(tdir, nn))
                    except OSError as e:
                        missing.append("%s(%s)" % (st, e))
                        continue
                    mf.write("%s | %s\n" % (nn, st + os.path.splitext(sp)[1]))
                    copied.append(nn)
                    nxt += 1
            self._send({"ok": True, "copied": len(copied), "missing": missing,
                        "dst": os.path.join(dst_name, "待截图").replace("\\", "/"),
                        "map": os.path.join(dst_name, "_src_map.txt").replace("\\", "/")})
        elif url.path == "/api/crop/confirm":
            rp = _resolve_fs(str(body.get("root") or ""))
            stem = os.path.basename(str(body.get("stem") or ""))
            if not os.path.isdir(rp) or not stem:
                self._send({"error": "参数错误"})
                return
            data = _load_crop_confirm(rp)
            if body.get("ok"):
                data[stem] = True
            else:
                data.pop(stem, None)
            _save_crop_confirm(rp, data)
            self._send({"ok": True, "confirmed": sum(1 for v in data.values() if v)})
        elif url.path == "/api/caption/confirm":
            dp = _resolve_fs(str(body.get("dir") or ""))
            name = os.path.basename(str(body.get("file") or ""))
            if not os.path.isdir(dp) or not name:
                self._send({"error": "参数错误"})
                return
            cf = os.path.join(dp, "_caption_confirm.json")
            try:
                data = json.load(open(cf, encoding="utf-8"))
            except (OSError, ValueError):
                data = {}
            if body.get("ok"):
                data[name] = True
                ds_store.clear_image_review(Path(ACTIVE_DATASET), Path(dp) / name)
            else:
                data.pop(name, None)
            ds_store.atomic_json(Path(cf), data)
            self._send({"ok": True, "confirmed": sum(1 for v in data.values() if v)})
        elif url.path == "/api/caption/save":
            dp = _resolve_fs(str(body.get("dir") or ""))
            name = os.path.basename(str(body.get("file") or ""))
            data = body.get("data") or {}
            if not os.path.isdir(dp) or not name or not isinstance(data, dict):
                self._send({"error": "参数错误"})
                return
            base = os.path.splitext(name)[0]
            jp = os.path.join(dp, base + ".vlm.json")
            if not os.path.isfile(jp):
                self._send({"error": "这张还没打标（无vlm.json）"})
                return
            allowed = ("pose", "clothing", "scene", "light", "gaze", "expression")
            try:
                cur = cp.read_json(jp)
            except ValueError:
                self._send({"error": "vlm.json 已损坏，先重打这张"})
                return
            if not isinstance(cur, dict):
                self._send({"error": "vlm.json 不是对象，先重打这张"}, 400)
                return
            for k in allowed:
                if k in data:
                    v = data[k]
                    if isinstance(v, dict) and all(isinstance(v.get(x, ''), str) for x in ('cn', 'en')):
                        cur[k] = {"cn": v.get('cn', ''), "en": v.get('en', '')}
                    elif isinstance(v, str):
                        cur[k] = v
                    else:
                        self._send({'error': '字段类型错误：' + k}, 400)
                        return
            metadata = cur.get('_meta')
            if isinstance(metadata, dict) and isinstance(metadata.get('review_warnings'), list):
                def resolved(warning):
                    field = warning.get('field') if isinstance(warning, dict) else None
                    pair = cur.get(field) if field in allowed and field in data else None
                    return isinstance(pair, dict) and all(pair.get(lang, '').strip() for lang in ('cn', 'en'))
                metadata['review_warnings'] = [w for w in metadata['review_warnings'] if not resolved(w)]
            try:
                cp.save_annotation(dp, name, cur)
                self._send({"ok": True})
            except (ValueError, OSError) as exc:
                self._send({'error': str(exc)}, 400)
        elif url.path == "/api/crop/rotate":
            rp = _resolve_fs(str(body.get("root") or ""))
            stem = os.path.basename(str(body.get("stem") or ""))
            which = str(body.get("which") or "both")
            try:
                deg = int(body.get("deg") or 90)
                assert deg in (90, 180, 270)
            except (ValueError, AssertionError):
                self._send({"error": "角度只能是90/180/270"})
                return
            targets = []
            for w in (("body", "face") if which == "both" else (which,)):
                fp = _find_crop_file(rp, stem, w)
                if fp:
                    targets.append(fp)
            if not targets:
                self._send({"error": "找不到裁剪文件"})
                return
            from PIL import Image as _PI
            from PIL import ImageOps as _PIO
            k = {90: _PI.ROTATE_90, 180: _PI.ROTATE_180, 270: _PI.ROTATE_270}[deg]
            done = []
            try:
                for fp in targets:
                    im = _PIO.exif_transpose(_PI.open(fp)).convert("RGB")
                    _crop_backup_copy(rp, fp)
                    ds_store.mark_image_changed(Path(rp), Path(fp))
                    confirm = _load_crop_confirm(rp)
                    confirm.pop(stem, None)
                    _save_crop_confirm(rp, confirm)
                    _save_jpeg_atomically(im.transpose(k), fp)
                    done.append(os.path.basename(fp))
            except Exception as e:
                self._send({"error": str(e)[:200]})
                return
            self._send({"ok": True, "rotated": done})
        elif url.path == "/api/crop/revert":
            rp = _resolve_fs(str(body.get("root") or ""))
            bdir = os.path.join(rp, "_crop_backup")
            if not os.path.isdir(bdir):
                self._send({"error": "没有备份可回退"})
                return
            snaps = sorted(os.listdir(bdir), reverse=True)
            if not snaps:
                self._send({"error": "没有备份可回退"})
                return
            import shutil as _sh
            restored = []
            seen = set()
            for snap_name in snaps:
                snap = os.path.join(bdir, snap_name)
                if not os.path.isdir(snap):
                    continue
                for dp, _, fns in os.walk(snap):
                    for fn in fns:
                        s = os.path.join(dp, fn)
                        rel = os.path.relpath(s, snap)
                        if rel in seen:
                            continue
                        seen.add(rel)
                        dst = os.path.join(rp, rel)
                        if not ds_store.within(Path(rp), Path(dst)):
                            self._send({'error': '备份路径指向数据集之外'}, 400)
                            return
                        policy.assert_writable(rp, dst)
                        if rel.replace('\\', '/') in cp.read_json(Path(rp) / '.project/deleted_images.json', {}):
                            continue
                        os.makedirs(os.path.dirname(dst), exist_ok=True)
                        if os.path.isfile(dst):
                            _crop_backup_copy(rp, dst)
                        if os.path.splitext(dst)[1].lower() in IMG_EXTS:
                            ds_store.mark_image_changed(Path(rp), Path(dst))
                        _sh.copy2(s, dst)
                        restored.append(rel.replace("\\", "/"))
            self._send({"ok": True, "snaps": len(snaps), "restored": restored})
        elif url.path == "/api/crop/clear":
            rp = _resolve_fs(str(body.get("root") or ""))
            if not os.path.isdir(rp):
                self._send({"error": "工作集不存在"})
                return
            import shutil as _sh
            trash = os.path.join(rp, "_trash_%s" % time.strftime("%Y%m%d_%H%M%S"))
            os.makedirs(trash, exist_ok=True)
            moved = []
            for sub in sorted(os.listdir(rp)):
                sp = os.path.join(rp, sub)
                if not os.path.isdir(sp) or sub.startswith(("_", ".")) or sub == "待截图":
                    continue
                if sub == "_crop_backup" or sub.startswith("_trash"):
                    continue
                _sh.move(sp, os.path.join(trash, sub))
                moved.append(sub)
            rp_json = os.path.join(rp, "_crop_report.json")
            if os.path.isfile(rp_json):
                _sh.move(rp_json, os.path.join(trash, "_crop_report.json"))
                moved.append("_crop_report.json")
            rc_json = os.path.join(rp, "_crop_confirm.json")
            if os.path.isfile(rc_json):
                os.remove(rc_json)
            self._send({"ok": True, "moved": moved,
                        "trash": os.path.basename(trash)})
        elif url.path == "/api/crop/delpart":
            rp = _resolve_fs(str(body.get("root") or ""))
            stem = os.path.basename(str(body.get("stem") or ""))
            which = str(body.get("which") or "")
            if which not in ("body", "face") or not os.path.isdir(rp) or not stem:
                self._send({"error": "参数错误"})
                return
            fp = _find_crop_file(rp, stem, which)
            if not fp:
                self._send({"error": "找不到文件"})
                return
            _assert_deletable()
            names = [Path(fp).relative_to(Path(ACTIVE_DATASET)).as_posix()]
            plan = cleanup.preview(Path(ACTIVE_DATASET), names)
            self._send(cleanup.execute(Path(ACTIVE_DATASET), names, plan['token']))
        elif url.path == "/api/crop/recrop":
            rp = _resolve_fs(str(body.get("root") or ""))
            stem = os.path.basename(str(body.get("stem") or ""))
            which = str(body.get("which") or "body")
            try:
                x0, y0, x1, y1 = [float(v) for v in body.get("box")]
                dw, dh = float(body.get("dw")), float(body.get("dh"))
                assert x1 > x0 and y1 > y0 and dw > 0 and dh > 0
            except (TypeError, ValueError, AssertionError):
                self._send({"error": "框坐标无效"})
                return
            try:
                rep, _ = _load_crop_report(rp)
            except (OSError, ValueError):
                self._send({"error": "没有截图报告"})
                return
            item = next((it for it in rep.get("items", [])
                         if os.path.splitext(it.get("file", ""))[0] == stem), None)
            if item is None or item.get("status") != "ok":
                self._send({"error": "报告里没有这张有效原图"})
                return
            target = _find_crop_file(rp, stem, which)
            if not target:
                self._send({"error": "找不到对应裁剪位"})
                return
            try:
                from PIL import Image as _PI
                from PIL import ImageOps as _PIO
                raw = _PIO.exif_transpose(
                    _PI.open(ds_store.resolve_original(Path(rp), rep, item["file"]))).convert("RGB")
                rot = int(item.get("rot_applied_ccw") or 0)
                if rot:
                    if rot not in (90, 180, 270):
                        raise ValueError('旋转角度无效')
                    raw = raw.rotate(rot, expand=True)
                W, H = raw.size
                sx, sy = W / dw, H / dh
                box = (int(max(0, x0 * sx)), int(max(0, y0 * sy)),
                       int(min(W, x1 * sx)), int(min(H, y1 * sy)))
                if box[2] <= box[0] or box[3] <= box[1]:
                    self._send({"error": "框超出图片范围"})
                    return
                _crop_backup_copy(rp, target)
                ds_store.mark_image_changed(Path(rp), Path(target))
                data = _load_crop_confirm(rp)
                data.pop(stem, None)
                _save_crop_confirm(rp, data)
                _save_jpeg_atomically(raw.crop(box), target)
                nw, nh = box[2] - box[0], box[3] - box[1]
                item["manual_box"] = [box[0], box[1], nw, nh]
                if which == "body":
                    item["body_size"] = [nw, nh]
                else:
                    item["face_size"] = [nw, nh]
                ds_store.atomic_json(Path(rp) / '_crop_report.json', rep)
            except Exception as e:
                self._send({"error": str(e)[:200]})
                return
            self._send({"ok": True, "size": [nw, nh]})
        elif url.path == "/api/remove":
            with _lock:
                target = _find_job(body.get('id'))
                _jobs[:] = [j for j in _jobs if not (j is target and j['status'] == 'queued')]
                _save_queue()
            self._send({"ok": True})
        elif url.path == "/api/clear_done":
            with _lock:
                _jobs[:] = [j for j in _jobs if j["status"] in ("queued", "running")]
                _save_queue()
            self._send({"ok": True})
        elif url.path == "/api/start":
            with _lock:
                has = any(j["status"] == "queued" for j in _jobs)
            if _running:
                self._send({"error": "已经在跑了"})
            elif not has:
                self._send({"error": "队列里没有等待中的任务"})
            else:
                start_queue()
                self._send({"ok": True})
        elif url.path == "/api/stop":
            stop_queue()
            self._send({"ok": True})
        elif url.path == "/api/open":
            with _lock:
                job = _find_job(body.get("id"))
            if job is None:
                self._send({"error": "no such job"}, 404)
                return
            try:
                full = str(_job_path(job, job["output_rel"]))
                os.startfile(full)  # noqa: S606 - 本机离线工具，路径来自本机队列
            except OSError as e:
                self._send({"error": str(e)}, 500)
                return
            self._send({"ok": True})
        else:
            self._send({"error": "not found"}, 404)

    def _add_task(self, b):
        """通用任务入队：qc/crop/caption/review/comfytest。返回 (dict, code)。"""
        if not isinstance(b, dict):
            return {"error": "参数错误"}, 400
        kind = b.get("kind", "")
        if kind == 'crop' and ACTIVE_DATASET and project_store.read(ACTIVE_DATASET)['goal'] != 'person':
            return v2_api.crop(sys.modules[__name__], b), 200
        if kind == 'qc':
            try:
                return start_qc(b), 200
            except (ValueError, OSError) as exc:
                return {'error': str(exc)}, 400
        if kind not in ("qc", "crop", "caption", "review", "comfytest", "translate"):
            return {"error": "未知任务类型"}, 400
        try:
            if kind == 'crop':
                require_active_path(str(b.get('src') or ''), writable=False)
                require_active_path(str(b.get('out') or ''))
            elif kind in ('caption', 'review', 'translate'):
                require_active_path(str(b.get('dir') or ''))
            elif kind == 'comfytest':
                require_active_path(str(b.get('lora') or ''))
                if b.get('outdir'):
                    require_active_path(str(b['outdir']))
            elif kind == 'qc':
                b['report_dir'] = ACTIVE_DATASET
        except ValueError as exc:
            return {'error': str(exc)}, 400
        name = re.sub(r"[\\/:*?\"<>|]", "_", str(b.get("name") or "").strip())

        def need_dir(key, label):
            p = _resolve_fs(str(b.get(key) or ""))
            if not p or not os.path.isdir(p):
                return None, "%s不存在" % label
            return p, ""

        if kind == "qc":
            src, err = need_dir("src", "原图目录")
            if err:
                return {"error": err}, 400
            ref = _resolve_fs(str(b.get("ref") or ""))
            if ref and not os.path.exists(ref):
                return {"error": "参考脸不存在"}, 400
            name = name or ("qc_%s" % time.strftime("%m%d_%H%M%S"))
            argv = [os.path.join(APP_ROOT, "scripts", "photo_qc.py"), "--src", src, "--out", name]
            if str(b.get("report_dir") or "").strip():
                argv += ["--report-dir", str(b["report_dir"])]
            if ref:
                argv += ["--ref", ref]
            if int(b.get("limit") or 0) > 0:
                argv += ["--limit", str(int(b["limit"]))]
            if b.get("no_rotate"):
                argv += ["--no-rotate"]
            target, out_rel = src, "logs"
        elif kind == "crop":
            src, err = need_dir("src", "原图目录")
            if err:
                return {"error": err}, 400
            stem = re.sub(r"[\\/:*?\"<>|\s]", "_", str(b.get("stem") or ""))
            if not stem:
                return {"error": "子目录名前缀组不能为空"}, 400
            oname = str(b.get("out") or "") or ("dataset_" + time.strftime("%m%d"))
            name = name or oname
            argv = [os.path.join(APP_ROOT, "scripts", "auto_crop.py"), "--src", src, "--out", _resolve_fs(oname),
                    "--stem", stem, "--area", str(b.get("area") or 1048576)]
            orientation = str(b.get('orientation') or 'person')
            if orientation not in ('auto', 'person', 'portrait', 'landscape'):
                return {'error': '裁剪比例无效'}, 400
            argv += ['--orientation', orientation]
            if str(b.get("skip") or "").strip():
                argv += ["--skip", str(b["skip"])]
            if int(b.get("limit") or 0) > 0:
                argv += ["--limit", str(int(b["limit"]))]
            if b.get("no_rotate"):
                argv += ["--no-rotate"]
            if b.get('repair_missing'):
                argv += ['--repair-missing', '--files', str(b.get('files') or '')]
            target, out_rel = src, oname
        elif kind == "caption":
            src, err = need_dir("dir", "图片目录")
            if err:
                return {"error": err}, 400
            if b.get("face_all"):
                try:
                    cp.face_folders(src)
                except ValueError as exc:
                    return {"error": str(exc)}, 400
            trig = str(b.get("trigger") or "").strip()
            if not trig:
                return {"error": "触发词不能为空"}, 400
            name = name or ("caption_%s" % time.strftime("%m%d_%H%M%S"))
            argv = [os.path.join(APP_ROOT, "scripts", "caption_vlm.py"), "--dir", src, "--trigger", trig,
                    "--model", str(b.get("model") or "8b"),
                    "--precision", str(b.get("precision") or "nf4"),
                    "--max-side", str(b.get("max_side") if b.get("max_side") is not None else 1024)]
            argv += ["--prompt-json", json.dumps(caption_prompts.selected(ACTIVE_DATASET), ensure_ascii=False)]
            if b.get("face_all"):
                argv += ["--face-all"]
            if str(b.get("files") or "").strip():
                argv += ["--files", str(b["files"])]
            if int(b.get("limit") or 0) > 0:
                argv += ["--limit", str(int(b["limit"]))]
            if b.get("dry_run"):
                argv += ["--dry-run"]
            if b.get("redo"):
                argv += ["--redo"]
            target, out_rel = src, os.path.relpath(src, ROOT).replace("\\", "/") \
                if src.startswith(ROOT) else src
        elif kind == "translate":
            src, err = need_dir("dir", "图片目录")
            if err: return {"error": err}, 400
            host = _ollama_host()
            names = _ollama_models(host)
            model = str(b.get('model') or '')
            if model not in names: return {'error': '请选择已安装的 Ollama 模型'}, 400
            name = name or ('translate_' + time.strftime('%m%d_%H%M%S'))
            argv = [os.path.join(APP_ROOT, 'scripts', 'translate_captions.py'), '--dir', src, '--host', host, '--model', model]
            target, out_rel = src, src
        elif kind == "review":
            src, err = need_dir("dir", "目录")
            if err:
                return {"error": err}, 400
            op = str(b.get("op") or "")
            if op == "apply-vlm":
                return {"error": "请使用审查页的整批预览与一键写入"}, 400
            if op not in ("scan", "contra", "aireview", "apply-terms", "apply-vlm"):
                return {"error": "未知审查操作"}, 400
            name = name or ("review_%s_%s" % (op, time.strftime("%m%d_%H%M%S")))
            argv = [os.path.join(APP_ROOT, "scripts", "review_center.py"), op, "--dir", src]
            if op in ("contra", "apply-vlm"):
                trig = str(b.get("trigger") or "").strip()
                if op == "apply-vlm" and not trig:
                    return {"error": "触发词不能为空"}, 400
                if trig:
                    argv += ["--trigger", trig]
            if op == "contra" and str(b.get("photo_report") or "").strip():
                argv += ["--photo-report", str(b["photo_report"])]
            if op in ("aireview", "apply-vlm"):
                argv += ["--bind", str(b.get("bind") or "")]
            if op == "apply-vlm":
                argv += ["--lang", str(b.get("lang") or "en")]
                if int(b.get("limit") or 0) > 0:
                    argv += ["--limit", str(int(b["limit"]))]
                if b.get("dry_run"):
                    argv += ["--dry-run"]
            if op == "apply-terms":
                if not str(b.get("terms") or "").strip():
                    return {"error": "删词不能为空"}, 400
                argv += ["--terms", str(b["terms"]), "--mode",
                         str(b.get("mode") or "strict")]
                if b.get("apply"):
                    argv += ["--apply"]
            if op == "apply-vlm" and b.get("apply"):
                argv += ["--apply"]
            target = src
            out_rel = os.path.relpath(src, ROOT).replace("\\", "/") \
                if src.startswith(ROOT) else src
        else:  # comfytest
            lora = _resolve_fs(str(b.get("lora") or ""))
            if not lora or not os.path.exists(lora):
                return {"error": "LoRA 文件不存在"}, 400
            prompt = str(b.get("prompt") or "").strip()
            if not prompt:
                return {"error": "提示词不能为空"}, 400
            addr = str(b.get("addr") or _load_settings().get("comfy_addr")
                       or "http://127.0.0.1:8188").strip()
            outdir = str(b.get("outdir") or "").strip() or \
                os.path.join(os.path.dirname(lora), "test_out")
            name = name or ("comfytest_%s" % time.strftime("%m%d_%H%M%S"))
            argv = [os.path.join(APP_ROOT, "scripts", "comfyui_test.py"), "--addr", addr, "--lora", lora,
                    "--prompt", prompt, "--steps", str(int(b.get("steps") or 8)),
                    "--seed", str(int(b.get("seed", 42))),
                    "--strength", str(float(b.get("strength", 0.9))), "--outdir", outdir]
            target, out_rel = lora, outdir
        with _lock:
            jid = _next_id()
            job = {"id": jid, "kind": kind, "name": name,
                   "dataset": target, "target": target, "output_rel": out_rel,
                   "argv": argv, "status": "queued", "exit_code": None,
                   "config": "", "log": "",
                   "created": time.strftime("%Y-%m-%d %H:%M:%S")}
            _enqueue(job)
            return dict(job), 200

    def _check_job(self, b, preview=False):
        if not isinstance(b, dict):
            return "参数错误"
        if not b.get("dataset") or not os.path.isdir(_resolve_fs(str(b["dataset"]))):
            return "数据集不存在"
        try:
            steps = int(b.get("steps", 0))
            sv = int(b.get("save_every", 0))
        except (TypeError, ValueError):
            return "步数/存档间隔必须是数字"
        if steps < 1 or sv < 1 or sv > steps:
            return "步数/存档间隔不合法"
        if not isinstance(b.get("repeats"), dict) or not b["repeats"]:
            return "至少勾一个子文件夹"
        if not isinstance(b.get("prompts"), list) \
                or not (1 <= len(b["prompts"]) <= 10) \
                or not all(isinstance(p, str) and p.strip() for p in b["prompts"]):
            return "验证图提示词要填 1~10 张"
        base = _resolve_fs(str(b["dataset"]))
        if Path(base).resolve() != Path(ACTIVE_DATASET).resolve():
            return '训练数据集必须是当前工作数据集'
        for sub in b["repeats"]:
            sp = os.path.join(base, str(sub))
            if not os.path.isdir(sp):
                return "子文件夹不存在: %s" % sub
            missing = cp.missing_captions(sp)
            if missing and not preview:
                return "%s 有 %d 张缺少同名 caption，请先打标、审查并全部写入（default.txt 不计入）" % (sub, len(missing))
        return ""

    def log_message(self, *a):
        pass


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=PORT)
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args()
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass
    global WORKSPACE_RESTORE_NOTE
    WORKSPACE_RESTORE_NOTE = restore_workspace()
    if WORKSPACE_RESTORE_NOTE:
        print(WORKSPACE_RESTORE_NOTE, flush=True)
    srv = None
    port = args.port
    # 上次的黑窗口没关会占住端口：自动顺延找空闲端口，避免新实例起不来还打开旧页面
    for _ in range(10):
        try:
            srv = Server(("127.0.0.1", port), Handler)
            break
        except OSError:
            port += 1
    if srv is None:
        print("端口 17860-17869 全被占用：请先关掉之前的训练台黑窗口再启动。", flush=True)
        sys.exit(2)
    url = "http://127.0.0.1:%d/v2/" % port
    print("Z-Image LoRA 训练台: %s" % url, flush=True)
    if port != args.port:
        print("注意：%d 被旧实例占着，已顺延到 %d。请关掉之前的黑窗口，只留一个。" % (args.port, port), flush=True)
    print("关闭此窗口会中断队列管理；退出前请等待任务完成或停止队列。", flush=True)
    if not args.no_browser:
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()


if __name__ == "__main__":
    main()
