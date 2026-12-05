"""Offline/LAN ComfyUI generation, shared by single tests and evaluation batches."""
import argparse
import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
WF = Path(__file__).resolve().parents[1] / 'workflows/test_zimage_api.json'


def validate_addr(addr):
    p = urllib.parse.urlsplit(addr)
    if p.scheme not in ('http', 'https') or not p.hostname or p.username or p.password or p.query or p.fragment:
        raise ValueError('ComfyUI 地址必须是没有账号、查询参数的 http(s) 地址')
    return addr.rstrip('/')


def api(addr, path, payload=None, timeout=30):
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(validate_addr(addr) + path, data=data, headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def api_get(addr, path, params=None, timeout=120):
    url = validate_addr(addr) + path
    if params: url += '?' + urllib.parse.urlencode(params)
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return r.read()


def load_workflow(path=None):
    graph = json.loads(Path(path or WF).read_text(encoding='utf-8-sig'))
    if not isinstance(graph, dict) or not graph or not all(isinstance(v, dict) and 'class_type' in v for v in graph.values()):
        raise ValueError('工作流必须是 ComfyUI API 格式，不是界面节点图')
    text = json.dumps(graph)
    for token in ('__LORA__', '__PROMPT__', '__SEED__', '__STEPS__', '__STRENGTH__', '__OUTPREFIX__'):
        if ('"' + token + '"') not in text:
            raise ValueError('工作流缺少完整字符串占位符：' + token)
    return graph


WORKSPACE_LOADERS = {
    'LoraLoader': 'ZLoraWorkspaceLoraLoader',
    'LoraLoaderModelOnly': 'ZLoraWorkspaceLoraLoaderModelOnly',
}


def workspace_workflow(graph):
    """Redirect candidate placeholders to the direct path loader."""
    result = {}
    for ident, node in graph.items():
        inputs = node.get('inputs', {})
        if inputs.get('lora_name') == '__LORA__':
            if node['class_type'] not in WORKSPACE_LOADERS:
                raise ValueError('候选 LoRA 占位符须放在 LoraLoader 或 LoraLoaderModelOnly 的 lora_name 中')
            node = dict(node, class_type=WORKSPACE_LOADERS[node['class_type']],
                        inputs=dict(inputs, lora_sha256='__LORA_SHA256__'))
        result[ident] = node
    if not any(node['class_type'] in WORKSPACE_LOADERS.values() for node in result.values()):
        raise ValueError('工作流缺少使用 __LORA__ 的 LoRA 加载节点')
    return result


def render_workflow(graph, values):
    def replace(v):
        if isinstance(v, dict): return {k: replace(x) for k, x in v.items()}
        if isinstance(v, list): return [replace(x) for x in v]
        if isinstance(v, str) and v.startswith('__') and v.endswith('__'):
            if v not in values: raise ValueError('未知工作流占位符：' + v)
            return values[v]
        return v
    return replace(graph)


def generate(addr, graph, outdir, submitted=None, timeout=1800):
    try:
        reply = api(addr, '/prompt', {'prompt': graph, 'client_id': 'zlora-evaluation'})
    except urllib.error.HTTPError as exc:
        if exc.code == 400:
            detail = exc.read(16384).decode('utf-8', errors='replace')
            raise ValueError('ComfyUI 拒绝工作流：' + detail) from exc
        raise
    if reply.get('node_errors') or not reply.get('prompt_id'):
        raise ValueError('ComfyUI 拒绝工作流：' + json.dumps(reply, ensure_ascii=False))
    ident = reply['prompt_id']
    if submitted: submitted(ident)
    started = time.monotonic()
    while time.monotonic() - started < timeout:
        history = api(addr, '/history/' + urllib.parse.quote(ident, safe='')).get(ident)
        if history:
            if history.get('status', {}).get('status_str') == 'error':
                raise RuntimeError('ComfyUI 执行失败：' + json.dumps(history.get('status'), ensure_ascii=False))
            outputs = [image for node in history.get('outputs', {}).values() for image in node.get('images', [])
                       if image.get('type', 'output') == 'output']
            if len(outputs) != 1:
                raise ValueError('评估工作流必须每次输出一张保存图片，实际：' + str(len(outputs)))
            out = outputs[0]
            data = api_get(addr, '/view', {k: out.get(k, '') for k in ('filename', 'subfolder', 'type')})
            from PIL import Image, ImageOps
            import io
            destination = Path(outdir) / 'image.png'
            destination.parent.mkdir(parents=True, exist_ok=True)
            with Image.open(io.BytesIO(data)) as im:
                ImageOps.exif_transpose(im).convert('RGB').save(destination)
            return destination, ident
        time.sleep(2)
    raise TimeoutError('等待 ComfyUI 超时；远端任务可能仍在运行，请核对 prompt_id=' + ident)


def values(settings, lora, prompt, seed, strength, prefix):
    return {'__LORA__': lora, '__PROMPT__': prompt, '__SEED__': seed, '__STEPS__': settings.get('steps', 8),
            '__STRENGTH__': strength, '__OUTPREFIX__': prefix, '__WIDTH__': settings.get('width', 1024),
            '__HEIGHT__': settings.get('height', 1024), '__UNET__': settings.get('unet', 'z_image_turbo_bf16.safetensors'),
            '__CLIP__': settings.get('clip', 'qwen_3_4b.safetensors'), '__VAE__': settings.get('vae', 'ae.safetensors')}


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('--addr', default='http://127.0.0.1:8188'); p.add_argument('--lora', required=True)
    p.add_argument('--prompt', required=True); p.add_argument('--steps', type=int, default=8)
    p.add_argument('--seed', type=int, default=42); p.add_argument('--strength', type=float, default=0.9)
    p.add_argument('--outdir', required=True); p.add_argument('--workflow')
    a = p.parse_args(argv)
    from data_policy import guard_environment_write
    guard_environment_write(Path(a.outdir))
    if not Path(a.lora).is_file(): raise ValueError('LoRA 不存在')
    import uuid
    output = Path(a.outdir) / ('test_' + uuid.uuid4().hex[:12])
    graph = render_workflow(load_workflow(a.workflow), values(vars(a), Path(a.lora).name, a.prompt, a.seed, a.strength, 'zlora_test'))
    image, ident = generate(a.addr, graph, output, lambda ident: print('ComfyUI prompt_id=' + ident, flush=True))
    print('已保存：' + str(image))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
