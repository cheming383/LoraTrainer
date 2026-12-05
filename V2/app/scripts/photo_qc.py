# -*- coding: utf-8 -*-
"""Phase1 选片体检：只读扫描拍摄原图，逐张打分并给出 保留/复核/剔除 建议。

指标（全离线，CPU即可）：
- EXIF方向校正 + insightface buffalo_l 四角度投票找正（det_10g）
- 主脸框/脸宽px、清晰度（脸部拉普拉斯方差）、亮度/对比度
- 多脸标记、性别属性（genderage）vs caption性别词留给审查阶段
- 与参考脸的余弦相似度（w600k_r50 embedding，需 --ref）
输出：<out>_photo_report.json（源目录只读，不写不删）
用法：
  runtime\\python.exe scripts\\photo_qc.py --src example_photos --out dataset_example_qc --ref dataset\\15_mychar_face\\001.jpg [--limit 5]
"""
import argparse
import json
import math
import os
import sys
# Explicit sibling imports also work with embedded Python and isolated mode.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pathlib import Path
from dataset_store import atomic_json
from data_policy import inside, guard_environment_write

import cv2
import numpy as np
from PIL import Image, ImageOps

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IF_ROOT = os.path.join(os.environ.get("ZLORA_RESOURCES", os.path.abspath(os.path.join(BASE, "..", "resources"))), "models", "insightface")
IMG_EXTS = (".jpg", ".jpeg", ".png", ".webp")
VOTE_MAX_EDGE = 960
VOTE_SHORT_CIRCUIT = 0.75

_app = None


def get_app():
    global _app
    if _app is None:
        model_dir = Path(IF_ROOT) / 'models' / 'buffalo_l'
        required = ('det_10g.onnx', 'genderage.onnx', 'w600k_r50.onnx')
        missing = [name for name in required if not (model_dir / name).is_file() or (model_dir / name).stat().st_size == 0]
        if missing:
            raise RuntimeError('缺少本地人脸模型：' + str(model_dir) + ' / ' + ', '.join(missing) + '；请离线补齐，程序不会下载或修改资源目录')
        cv2.setNumThreads(2)
        from insightface.app import FaceAnalysis
        try:
            import onnxruntime as ort
            options = ort.SessionOptions()
            options.intra_op_num_threads = 2
            options.inter_op_num_threads = 1
        except ImportError:
            options = None
        _app = FaceAnalysis(name="buffalo_l", root=IF_ROOT,
                            providers=["CPUExecutionProvider"], sess_options=options)
        _app.prepare(ctx_id=-1, det_size=(640, 640))
    return _app


def blur_score(face_bgr):
    h, w = face_bgr.shape[:2]
    if h == 0 or w == 0:
        return 0.0
    s = 256.0 / w
    small = cv2.resize(face_bgr, (256, max(1, int(h * s))))
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def brightness_stats(bgr):
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    return float(gray.mean()), float(gray.std())


def vote_score(faces):
    if not faces:
        return -1.0
    best = -1.0
    for f in faces:
        try:
            x1, y1, x2, y2 = f.bbox
            area = max(0.0, (x2 - x1) * (y2 - y1))
            det = float(getattr(f, "det_score", 0.0) or 0.0)
            best = max(best, det * math.log10(1.0 + area))
        except Exception:
            continue
    return best


def auto_orient(app, bgr):
    h, w = bgr.shape[:2]
    s = min(1.0, VOTE_MAX_EDGE / max(h, w))
    small = cv2.resize(bgr, (int(w * s), int(h * s))) if s < 1.0 else bgr
    rots = [np.ascontiguousarray(np.rot90(small, k=k)) for k in range(4)]
    scores = {}
    sc0 = vote_score(app.get(rots[0]))
    scores[0] = round(sc0, 3)
    if sc0 >= VOTE_SHORT_CIRCUIT:
        return bgr, 0, scores
    best_k, best_sc = 0, sc0
    for k in (1, 2, 3):
        sc = vote_score(app.get(rots[k]))
        scores[k * 90] = round(sc, 3)
        if sc > best_sc:
            best_k, best_sc = k, sc
    if best_sc < 0:
        return bgr, 0, scores
    if best_k == 0:
        return bgr, 0, scores
    return np.ascontiguousarray(np.rot90(bgr, k=best_k)), best_k * 90, scores


def embedding_of(face):
    try:
        emb = face.normed_embedding
        return [round(float(v), 6) for v in emb]
    except Exception:
        return None


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="拍摄原图目录（只读）")
    ap.add_argument("--out", required=True, help="报告名前缀，如 dataset_example_qc")
    ap.add_argument("--report-dir", default="",
                    help="报告输出目录（默认 logs/；建议指向工作数据集文件夹）")
    ap.add_argument("--ref", default="", help="参考脸图片（算身份相似度，可选）")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--no-rotate", action="store_true")
    ap.add_argument("--blur-floor", type=float, default=40.0)
    args = ap.parse_args(argv)

    rdir = Path(args.report_dir or os.path.join(BASE, "logs")).resolve()
    source = Path(args.src).resolve()
    if inside(source, rdir):
        raise ValueError('体检报告不能写入源目录，源目录永久只读')
    if not args.out or Path(args.out).name != args.out or any(c in args.out for c in '/\\:*?"<>|'):
        raise ValueError('体检报告名称无效')
    report_path = rdir / (args.out + '_photo_report.json')
    progress_path = rdir / (args.out + '_photo_progress.jsonl')
    guard_environment_write(report_path)
    guard_environment_write(progress_path)
    rdir.mkdir(parents=True, exist_ok=True)
    files = sorted(f for f in os.listdir(args.src) if f.lower().endswith(IMG_EXTS))
    if args.limit > 0:
        files = files[:args.limit]
    # Append complete records; readers ignore a final incomplete line after interruption.
    with progress_path.open('x', encoding='utf-8') as stream:
        stream.write(json.dumps({'type': 'start', 'total': len(files), 'src': str(source)}, ensure_ascii=False) + '\n')
    def publish(record):
        with progress_path.open('a', encoding='utf-8') as stream:
            stream.write(json.dumps({'type': 'item', 'item': record}, ensure_ascii=False) + '\n')
            stream.flush()
    app = get_app()
    ref_emb = None
    if args.ref and os.path.exists(args.ref):
        try:
            rimg = np.asarray(Image.open(args.ref).convert("RGB"))[:, :, ::-1]
            rfaces = app.get(rimg)
            if rfaces:
                rfaces.sort(key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]),
                            reverse=True)
                ref_emb = embedding_of(rfaces[0])
        except Exception as e:
            print("参考脸读取失败: %s" % e)

    items = []
    for idx, name in enumerate(files, 1):
        path = os.path.join(args.src, name)
        rec = {"file": name, "status": "ok", "flags": []}
        try:
            img = Image.open(path)
            try:
                rec["exif_orientation"] = img.getexif().get(274)
            except Exception:
                rec["exif_orientation"] = None
            img = ImageOps.exif_transpose(img).convert("RGB")
        except Exception as e:
            rec.update(status="read-fail", error=str(e)[:200])
            items.append(rec); publish(rec)
            continue
        W, H = img.size
        rec["src_size"] = [W, H]
        bgr = np.asarray(img)[:, :, ::-1].copy()
        if args.no_rotate:
            bgr_corr, rot, scores = bgr, 0, {}
        else:
            bgr_corr, rot, scores = auto_orient(app, bgr)
        rec["rot_applied_ccw"] = rot
        rec["orient_scores"] = scores
        if rot:
            rec["flags"].append("需旋转%d°" % rot)
        faces = app.get(bgr_corr)
        if not faces:
            rec["status"] = "no-face"
            rec["flags"].append("无人脸->建议剔除")
            items.append(rec); publish(rec)
            print("[%d/%d] %s -> 无人脸" % (idx, len(files), name), flush=True)
            continue
        faces.sort(key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]),
                   reverse=True)
        fb = faces[0]
        x1, y1, x2, y2 = [float(v) for v in fb.bbox]
        fw, fh = x2 - x1, y2 - y1
        rec["face_bbox"] = [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)]
        rec["face_px"] = [round(fw, 1), round(fh, 1)]
        if len(faces) > 1:
            others = [(f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]) for f in faces[1:]]
            if others and max(others) > 0.4 * fw * fh:
                rec["flags"].append("多脸（次脸>40%）->复核")
        sx, sy = max(0, int(x1)), max(0, int(y1))
        ex, ey = min(bgr_corr.shape[1], int(x2)), min(bgr_corr.shape[0], int(y2))
        bl = blur_score(bgr_corr[sy:ey, sx:ex])
        rec["blur"] = round(bl, 1)
        if bl < args.blur_floor:
            rec["flags"].append("偏糊(%.0f)->复核" % bl)
        mean, std = brightness_stats(bgr_corr)
        rec["brightness"] = [round(mean, 1), round(std, 1)]
        if mean < 35:
            rec["flags"].append("过暗->复核")
        elif mean > 215:
            rec["flags"].append("过曝->复核")
        try:
            rec["sex"] = ("female" if int(fb.sex) == 0 else "male",
                          round(float(fb.age), 1))
        except Exception:
            rec["sex"] = None
        emb = embedding_of(fb)
        if emb and ref_emb:
            import numpy as _np
            sim = float(_np.dot(_np.array(emb), _np.array(ref_emb)))
            rec["ref_sim"] = round(sim, 4)
            if sim < 0.35:
                rec["flags"].append("与参考脸相似度低(%.2f)->复核是否本人" % sim)
        if any("剔除" in f for f in rec["flags"]):
            rec["verdict"] = "drop"
        elif rec["flags"]:
            rec["verdict"] = "review"
        else:
            rec["verdict"] = "keep"
        items.append(rec); publish(rec)
        print("[%d/%d] %s -> %s %s" % (idx, len(files), name, rec["verdict"],
                                       " ".join(rec["flags"])), flush=True)

    summary = {"total": len(items),
               "keep": sum(1 for r in items if r.get("verdict") == "keep"),
               "review": sum(1 for r in items if r.get("verdict") == "review"),
               "drop": sum(1 for r in items if r.get("verdict") in ("drop",) or r.get("status") in ("no-face", "read-fail"))}
    atomic_json(report_path, {"src": str(source), "summary": summary, "items": items})
    out_path = str(report_path)
    print("keep=%d review=%d drop=%d -> %s" % (summary["keep"], summary["review"],
                                                summary["drop"], out_path))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
