# -*- coding: utf-8 -*-
"""Phase2 自动截图：拍摄原图 -> 全身裁剪 + 脸部特写（已转正、已剥EXIF）。

复用 photo_qc 的 EXIF校正/四角度投票/主脸检测；裁剪框规则沿用已验收比例。
输出：<out>/10_<stem>/ 全身（保全身形延伸到图底，竖~2:3/横~3:2）
      <out>/15_<stem>_face/ 脸部特写（bbox外扩60%）
      <out>/_crop_report.json
用法：
  runtime\\python.exe scripts\\auto_crop.py --src example_photos --out dataset_example --stem mychar [--area 1048576] [--skip a,b] [--limit 5]
说明：--area 为桶目标面积，质量优先默认 1024*1024=1048576（报告里给出训后有效脸宽）。
"""
import argparse
import json
import os
import sys
# Explicit sibling imports also work with embedded Python and isolated mode.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
from PIL import Image
from pathlib import Path
from dataset_store import atomic_json, within

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import photo_qc

IMG_EXTS = (".jpg", ".jpeg", ".png", ".webp")
PORTRAIT_DIV = 1.65
LANDSCAPE_MUL = 1.5


def choose_person_orientation(fx, fy, detections):
    """Only use a confident, unambiguous person box containing the selected face."""
    candidates = []
    for x, y, w, h, score in detections:
        if score >= 0.5 and w > 0 and h > 0 and x <= fx <= x + w and y <= fy <= y + h * 0.6:
            candidates.append((x, y, w, h, score))
    if len(candidates) != 1:
        return None
    _, _, w, h, _ = candidates[0]
    return 'landscape' if w > h * 1.2 else 'portrait'


def person_orientation(bgr, fx, fy):
    """CPU HOG detector; unclear/missing detections deliberately fall back to image ratio."""
    import cv2
    height, width = bgr.shape[:2]
    scale = min(1.0, 800.0 / max(width, height))
    small = cv2.resize(bgr, (max(1, int(width * scale)), max(1, int(height * scale)))) if scale < 1 else bgr
    if small.shape[0] < 128 or small.shape[1] < 64:
        return None
    detector = cv2.HOGDescriptor()
    detector.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
    boxes, weights = detector.detectMultiScale(small, winStride=(8, 8), padding=(8, 8), scale=1.05)
    hits = [(float(x) / scale, float(y) / scale, float(w) / scale, float(h) / scale,
             float(np.asarray(score).reshape(-1)[0]))
            for (x, y, w, h), score in zip(boxes, weights)]
    return choose_person_orientation(fx, fy, hits)


def body_box(W, H, fx, fy, fw, fh, mode="auto"):
    head_w = fw * 1.2
    y0 = max(0, int((fy - fh / 2) - fh * 0.8))
    ch = H - y0
    if ch <= 0:
        ch, y0 = H, 0
    cw_need = head_w * 6.0
    if mode == "portrait" or (mode == "auto" and H >= W):
        orientation, cw_aspect = "portrait", ch / PORTRAIT_DIV
    else:
        orientation, cw_aspect = "landscape", ch * LANDSCAPE_MUL
    cw = int(min(max(cw_need, cw_aspect, 0.45 * W), W)) or W
    x0 = int(min(max(fx - cw / 2, 0), max(0, W - cw)))
    return x0, y0, cw, ch, orientation


def face_box(W, H, fx, fy, fw, fh):
    mw, mh = fw * 0.6, fh * 0.6
    fx0, fy0 = max(0, int(fx - fw / 2 - mw)), max(0, int(fy - fh / 2 - mh))
    fx1, fy1 = min(W, int(fx + fw / 2 + mw)), min(H, int(fy + fh / 2 + mh))
    fcw, fch = fx1 - fx0, fy1 - fy0
    if fch > 0 and fcw / fch < 5 / 6:
        want = fch * 5 / 6
        dx = want - fcw
        fx0, fx1 = max(0, fx0 - dx / 2), min(W, fx1 + dx / 2)
        fcw = fx1 - fx0
    return int(fx0), int(fy0), int(fcw), int(fch)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True, help="输出数据集根名，如 dataset_example")
    ap.add_argument("--stem", required=True, help="子目录名前缀组，如 body->10_<stem>")
    ap.add_argument("--area", type=float, default=1024 * 1024)
    ap.add_argument("--skip", default="")
    ap.add_argument("--files", default="")
    ap.add_argument("--repair-missing", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--no-rotate", action="store_true")
    ap.add_argument("--orientation", choices=("auto", "person", "portrait", "landscape"), default="person")
    args = ap.parse_args(argv)

    out_root = os.path.join(BASE, args.out) if not os.path.isabs(args.out) else args.out
    if not within(Path(out_root), Path(args.src)):
        raise ValueError("原图必须位于目标数据集内，才能保证数据集可移动")
    out_body = os.path.join(out_root, "10_" + args.stem)
    out_face = os.path.join(out_root, "15_" + args.stem + "_face")
    from data_policy import assert_writable, guard_environment_write
    guard_environment_write(Path(out_root) / '_crop_report.json')
    assert_writable(out_root, out_body)
    assert_writable(out_root, out_face)
    os.makedirs(out_body, exist_ok=True)
    os.makedirs(out_face, exist_ok=True)
    if Path(out_body).name in ('待截图', 'originals'):
        raise ValueError('不能写入原片目录')
    deleted_path = Path(out_root) / '.project' / 'deleted_images.json'
    deleted = json.loads(deleted_path.read_text(encoding='utf-8')) if deleted_path.exists() else {}
    skip = {s.strip() for s in args.skip.replace(".jpg", "").split(",") if s.strip()}

    files = sorted(f for f in os.listdir(args.src) if f.lower().endswith(IMG_EXTS))
    if args.files:
        requested = {x.strip() for x in args.files.split(',') if x.strip()}
        if any(Path(x).name != x or '\\' in x for x in requested):
            raise ValueError('指定的原图文件名无效')
        files = [name for name in files if name in requested]
    if args.limit > 0:
        files = files[:args.limit]
    report_path = Path(out_root) / "_crop_report.json"
    if report_path.exists():
        with report_path.open(encoding="utf-8") as f:
            report = json.load(f)
        if not isinstance(report, dict) or not isinstance(report.get("items"), list):
            raise ValueError("已有截图报告损坏，已停止以保护原数据")
        source_rel = report.get('src_rel') or '待截图'
        if (Path(out_root) / source_rel).resolve() != Path(args.src).resolve():
            raise ValueError('已有报告使用其他原图目录，不能混合追加截图')
        if report.get('area') is not None and float(report['area']) != args.area:
            raise ValueError('截图参数与已有报告不同，请使用原参数或新建数据集')
    else:
        report = {"items": []}
    if report.get('stem') and report['stem'] != args.stem:
        raise ValueError('子目录前缀与已有截图报告不同，请沿用原前缀')
    report['stem'] = args.stem
    items = report["items"]
    report["src_rel"] = os.path.relpath(args.src, out_root).replace("\\", "/")
    report["area"] = args.area
    by_file = {item.get("file"): item for item in items}
    if len(by_file) != len(items):
        raise ValueError('报告有重复文件名，已停止以保护已有成果')
    app = None
    missing_outputs = []

    def record(rec):
        previous = by_file.get(rec['file'])
        if previous is not None:
            items[items.index(previous)] = rec
        else:
            items.append(rec)
        by_file[rec['file']] = rec
        atomic_json(report_path, report)

    for idx, name in enumerate(files, 1):
        stem, _ = os.path.splitext(name)
        rec = {"file": name}
        if stem in skip:
            print("[%d/%d] %s -> 黑名单跳过" % (idx, len(files), name), flush=True)
            continue
        bp = os.path.join(out_body, stem + "_crop.jpg")
        fp = os.path.join(out_face, stem + "_face.jpg")
        previous = by_file.get(name, {})
        intentional = [Path(p).relative_to(out_root).as_posix() in deleted for p in (bp, fp)]
        already = previous.get('status') == 'ok' or os.path.exists(bp) or os.path.exists(fp) or any(intentional)
        if already and (not args.repair_missing or (os.path.exists(bp) and os.path.exists(fp))):
            missing = [str(Path(p).relative_to(out_root)) for p, excluded in zip((bp, fp), intentional)
                       if not os.path.exists(p) and not excluded]
            if missing:
                missing_outputs.extend(missing)
                print('已有记录但成品缺失，请人工检查或单独补做：' + ', '.join(missing), flush=True)
            print("[%d/%d] %s -> 已有结果，跳过并保留原状态" % (idx, len(files), name), flush=True)
            continue
        if app is None:
            app = photo_qc.get_app()
        try:
            from PIL import ImageOps
            img = ImageOps.exif_transpose(Image.open(os.path.join(args.src, name))).convert("RGB")
        except Exception as e:
            rec.update(status="read-fail", error=str(e)[:150]); record(rec)
            continue
        W, H = img.size
        bgr = np.asarray(img)[:, :, ::-1].copy()
        if args.no_rotate:
            bgr_corr, rot = bgr, 0
        else:
            bgr_corr, rot, _ = photo_qc.auto_orient(app, bgr)
        if rot:
            img = Image.fromarray(bgr_corr[:, :, ::-1])
            W, H = img.size
        faces = app.get(bgr_corr)
        if not faces:
            rec.update(status="no-face"); record(rec)
            print("[%d/%d] %s -> 无人脸跳过" % (idx, len(files), name), flush=True)
            continue
        faces.sort(key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]), reverse=True)
        x1, y1, x2, y2 = [float(v) for v in faces[0].bbox]
        fw, fh = x2 - x1, y2 - y1
        fx, fy = (x1 + x2) / 2, (y1 + y2) / 2
        orientation_mode = args.orientation
        orientation_method = orientation_mode
        if orientation_mode == 'person':
            try:
                orientation_mode = person_orientation(bgr_corr, fx, fy) or 'auto'
                orientation_method = 'person' if orientation_mode != 'auto' else 'image-fallback'
            except Exception as exc:
                print('人物方向检测失败，按原图方向处理，请人工检查：' + str(exc)[:120], flush=True)
                orientation_mode, orientation_method = 'auto', 'image-fallback'
        x0, y0, cw, ch, ori = body_box(W, H, fx, fy, fw, fh, orientation_mode)
        body = img.crop((x0, y0, x0 + cw, y0 + ch))
        fx0, fy0, fcw, fch = face_box(W, H, fx, fy, fw, fh)
        face = img.crop((fx0, fy0, fx0 + fcw, fy0 + fch))
        written = []
        for path, cropped in ((bp, body), (fp, face)):
            if os.path.exists(path):
                continue
            assert_writable(out_root, path)
            with open(path, 'xb') as f:
                cropped.save(f, format='JPEG', quality=95)
            written.append(path)
            deleted.pop(Path(path).relative_to(out_root).as_posix(), None)
            if Path(path).with_suffix('.txt').exists() or Path(path).with_suffix('.vlm.json').exists():
                from dataset_store import mark_image_changed
                mark_image_changed(Path(out_root), Path(path))
        if args.repair_missing:
            atomic_json(deleted_path, deleted)
            rec = dict(previous, file=name)
        sc = min(1.0, (args.area / (body.size[0] * body.size[1])) ** 0.5)
        rec.update(status="ok", rot_applied_ccw=rot, orientation=ori, orientation_method=orientation_method,
                   body_size=list(body.size), face_size=list(face.size),
                   eff_body_px=round(float(fw * sc), 1))
        if args.repair_missing:
            for key, path in (('body_size', bp), ('face_size', fp)):
                if path not in written and key in previous:
                    rec[key] = previous[key]
        record(rec)
        print("[%d/%d] %s -> %s %dx%d 脸~%dpx%s" % (
            idx, len(files), name, ori, body.size[0], body.size[1],
            rec["eff_body_px"], (" 转%d°" % rot if rot else "")), flush=True)

    ok = sum(1 for r in items if r.get("status") == "ok")
    if missing_outputs:
        print('注意：%d 个成品缺失，未自动覆盖或重建。' % len(missing_outputs), flush=True)
    print("完成 %d/%d -> %s" % (ok, len(items), out_root))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
