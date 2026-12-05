"""Offline evaluation adapters. Importing this module never loads a model."""
import hashlib
import math
import statistics
from pathlib import Path

IQA_FILES = {
    'musiq': 'musiq_koniq_ckpt-e95806b9.pth',
    'clipiqa': 'RN50.pt',
}
IQA_URLS = {
    'musiq': 'https://huggingface.co/chaofengc/IQA-PyTorch-Weights/resolve/main/musiq_koniq_ckpt-e95806b9.pth',
    'clipiqa': 'https://openaipublic.azureedge.net/clip/models/afeb0e10f9e5a86da6080e35cf09123aca3b358a0c3e3b6c78a7b63bc04b6762/RN50.pt',
}
IQA_SHA256 = {
    'musiq': 'e95806b9eae5f3814c410f574ba8e552362bd5bc63d758ed5b97860f5d6185aa',
    'clipiqa': 'afeb0e10f9e5a86da6080e35cf09123aca3b358a0c3e3b6c78a7b63bc04b6762',
}


def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def cosine(a, b):
    if a is None or b is None:
        return None
    if len(a) != len(b) or not a:
        raise ValueError('人脸特征维数不一致')
    values = list(a) + list(b)
    if not all(math.isfinite(float(x)) for x in values):
        raise ValueError('人脸特征包含无效数值')
    norm = math.sqrt(sum(x*x for x in a) * sum(x*x for x in b))
    if not norm:
        raise ValueError('人脸特征为零')
    return max(-1., min(1., sum(x*y for x, y in zip(a, b)) / norm))


def aggregate(matrix):
    rows = [statistics.median([x for x in row if x is not None])
            if any(x is not None for x in row) else None for row in matrix]
    valid = [v for v in rows if v is not None]
    return {'row_scores': rows, 'mean': statistics.mean(valid) if valid else None,
            'median': statistics.median(valid) if valid else None,
            'minimum': min(valid) if valid else None, 'valid': len(valid), 'total': len(rows)}


class FaceMetric:
    def __init__(self, resources):
        folder = Path(resources) / 'models/insightface/models/buffalo_l'
        files = [folder / n for n in ('det_10g.onnx', 'w600k_r50.onnx')]
        for p in files:
            if not p.is_file() or not p.stat().st_size:
                raise ValueError('缺少本地人脸模型：' + str(p))
        import onnxruntime as ort
        from insightface.app import FaceAnalysis
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        self.app = FaceAnalysis(name='buffalo_l', root=str(folder.parents[1]),
                                allowed_modules=['detection', 'recognition'],
                                providers=['CPUExecutionProvider'], sess_options=options)
        self.app.prepare(ctx_id=-1, det_size=(640, 640))
        self.metadata = {'name': 'InsightFace buffalo_l/w600k_r50', 'device': 'cpu',
                         'weights': {p.name: digest(p) for p in files},
                         'minimum_face_side': 48, 'minimum_detection_confidence': 0.6}

    def __call__(self, path):
        import numpy as np
        from PIL import Image, ImageOps
        with Image.open(path) as im:
            rgb = ImageOps.exif_transpose(im).convert('RGB')
            faces = self.app.get(np.asarray(rgb)[:, :, ::-1].copy())
        if len(faces) != 1:
            raise ValueError('没有检测到脸' if not faces else '检测到多张脸，未自动猜测目标人物')
        face = faces[0]
        x1, y1, x2, y2 = [float(x) for x in face.bbox]
        if min(x2-x1, y2-y1) < 48 or float(face.det_score) < 0.6:
            raise ValueError('脸过小或检测置信度不足')
        return {'embedding': face.normed_embedding.astype(float).tolist(),
                'bbox': [x1, y1, x2, y2], 'detection_confidence': float(face.det_score)}


class QualityMetric:
    def __init__(self, name, resources):
        path = Path(resources) / 'models/quality' / IQA_FILES[name]
        if not path.is_file() or not path.stat().st_size:
            raise ValueError('缺少本地评分模型：' + str(path))
        fingerprint = digest(path)
        if fingerprint != IQA_SHA256[name]:
            raise ValueError('评分模型 SHA256 不符，请使用说明中的官方权重：' + str(path))
        from importlib.metadata import version
        if version('pyiqa') != '0.1.13':
            raise ValueError('评分适配器需要 pyiqa==0.1.13；请使用独立评估环境，见评估说明')
        import torch
        # Explicit file paths bypass pyiqa/CLIP default download code entirely.
        if name == 'musiq':
            from pyiqa.archs.musiq_arch import MUSIQ
            self.model = MUSIQ(pretrained_model_path=str(path), num_class=1)
        else:
            from pyiqa.archs.clipiqa_arch import CLIPIQA
            self.model = CLIPIQA(model_type='clipiqa', backbone=str(path), pretrained=False)
        self.model = self.model.cpu().eval()
        torch.set_num_threads(2)
        self.metadata = {'name': name, 'implementation': 'pyiqa==0.1.13', 'device': 'cpu',
                         'weight': path.name, 'sha256': fingerprint, 'max_side': 1024,
                         'range': 'approximately 0–100 (not clamped)' if name == 'musiq' else '0–1',
                         'meaning': 'general perceptual quality, NOT oiliness or realism probability'}

    def __call__(self, path):
        import numpy as np
        import torch
        from PIL import Image, ImageOps
        with Image.open(path) as im:
            im = ImageOps.exif_transpose(im).convert('RGB')
            im.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
            tensor = torch.from_numpy(np.asarray(im).copy()).permute(2, 0, 1).float()[None] / 255.
        with torch.inference_mode():
            score = float(self.model(tensor).reshape(-1)[0])
        if not math.isfinite(score):
            raise ValueError('评分模型返回无效数值')
        return score
