"""ComfyUI loaders for read-only access to approved LoRA workspace paths."""
import hashlib
import json
import re
from pathlib import Path, PurePosixPath, PureWindowsPath

PATHS = Path(__file__).with_name('paths.json')


def source_path(value):
    windows = PureWindowsPath(value)
    return windows if windows.is_absolute() else PurePosixPath(value)


def resolve_lora(value):
    if not PATHS.is_file():
        raise ValueError('请在 zlora_workspace_lora 下配置 paths.json（参照 paths.example.json）')
    mappings = json.loads(PATHS.read_text(encoding='utf-8-sig'))
    if not isinstance(mappings, dict) or not mappings:
        raise ValueError('paths.json 必须包含训练台目录到 ComfyUI 目录的映射')
    requested = source_path(value)
    if not requested.is_absolute() or '..' in requested.parts:
        raise ValueError('LoRA 必须是已配置目录中的绝对路径')
    matches = []
    for source, target in mappings.items():
        prefix = source_path(source)
        if not prefix.is_absolute() or not isinstance(target, str) or not Path(target).is_absolute():
            raise ValueError('paths.json 的源目录和目标目录都必须是绝对路径')
        try:
            relative = requested.relative_to(prefix)
        except ValueError:
            continue
        matches.append((len(prefix.parts), Path(target), relative.parts))
    if not matches:
        raise ValueError('LoRA 不在 paths.json 配置的目录中：' + value)
    _, directory, parts = max(matches, key=lambda entry: entry[0])
    directory = directory.resolve()
    path = directory.joinpath(*parts).resolve()
    if not path.is_relative_to(directory) or path.suffix.lower() != '.safetensors' or not path.is_file():
        raise ValueError('ComfyUI 无法读取所映射的 safetensors 文件：' + str(path))
    return path


def fingerprint(path):
    stat = path.stat()
    return (stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)


class WorkspaceLoraLoader:
    CATEGORY = 'model/loaders'
    FUNCTION = 'load_lora'
    RETURN_TYPES = ('MODEL', 'CLIP')

    def __init__(self):
        self.loaded = None

    @classmethod
    def INPUT_TYPES(cls):
        strength = ('FLOAT', {'default': 1.0, 'min': -100.0, 'max': 100.0, 'step': 0.01})
        return {'required': {
            'model': ('MODEL',), 'clip': ('CLIP',),
            'lora_name': ('STRING',), 'lora_sha256': ('STRING',),
            'strength_model': strength, 'strength_clip': strength,
        }}

    @classmethod
    def VALIDATE_INPUTS(cls, lora_name, lora_sha256):
        try:
            if not re.fullmatch('[0-9a-f]{64}', lora_sha256):
                raise ValueError('LoRA SHA256 无效')
            resolve_lora(lora_name)
        except (OSError, ValueError, TypeError) as exc:
            return str(exc)
        return True

    def load_lora(self, model, clip, lora_name, lora_sha256, strength_model, strength_clip):
        import comfy.sd
        import comfy.utils

        path = resolve_lora(lora_name)
        before = fingerprint(path)
        key = (path, before, lora_sha256)
        if self.loaded is None or self.loaded[0] != key:
            self.loaded = None
            sha = hashlib.sha256()
            with path.open('rb') as handle:
                for chunk in iter(lambda: handle.read(1024 * 1024), b''):
                    sha.update(chunk)
            if sha.hexdigest() != lora_sha256:
                raise ValueError('ComfyUI 读取的 LoRA 与本地候选 SHA256 不一致：' + str(path))
            if strength_model or strength_clip:
                weights = comfy.utils.load_torch_file(str(path), safe_load=True)
            else:
                weights = None
            if fingerprint(path) != before:
                raise ValueError('LoRA 在读取期间发生变化：' + str(path))
            if weights is not None:
                self.loaded = (key, weights)
        if strength_model == 0 and strength_clip == 0:
            return model, clip
        return comfy.sd.load_lora_for_models(model, clip, self.loaded[1], strength_model, strength_clip)


class WorkspaceLoraLoaderModelOnly(WorkspaceLoraLoader):
    FUNCTION = 'load_model_lora'
    RETURN_TYPES = ('MODEL',)

    @classmethod
    def INPUT_TYPES(cls):
        inputs = super().INPUT_TYPES()
        del inputs['required']['clip'], inputs['required']['strength_clip']
        return inputs

    def load_model_lora(self, model, lora_name, lora_sha256, strength_model):
        result, _ = self.load_lora(model, None, lora_name, lora_sha256, strength_model, 0)
        return (result,)


NODE_CLASS_MAPPINGS = {
    'ZLoraWorkspaceLoraLoader': WorkspaceLoraLoader,
    'ZLoraWorkspaceLoraLoaderModelOnly': WorkspaceLoraLoaderModelOnly,
}
