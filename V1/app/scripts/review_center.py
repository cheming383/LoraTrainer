# -*- coding: utf-8 -*-
"""Phase4 审查中心：词表速审 / 矛盾审查 / AI审查 / 删词执行 / VLM合并落盘。

全部只读先行，改动必须 --apply，且自动备份到 <dir>/_review_backup/<时间>/。
子命令：
  scan        词表速审：静态词表命中，只提示不修改
  contra      矛盾审查：性别对撞/互斥组/跨图服装离群/触发词检查
  aireview    AI审查：Qwen3-VL-8B 按 bind 开关逐条给删/留建议（需显存）
  apply-terms 删词框后端：--terms "裙,hat" --mode strict|regex --lang both|cn|en [--apply]
  apply-vlm   VLM合并：.vlm.json + 触发词 -> .txt（bind on 去服装，off 保留）
用法示例：
  runtime\\python.exe scripts\\review_center.py scan --dir dataset_example\\10_mychar
  runtime\\python.exe scripts\\review_center.py contra --dir dataset_example\\10_mychar --trigger mychar [--photo-report logs\\x_photo_report.json]
  runtime\\python.exe scripts\\review_center.py apply-terms --dir dataset_example\\10_mychar --terms "裙子,hat" --mode strict --apply
"""
import argparse
import json
import os
import re
import shutil
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import time

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GLOSSARY = os.path.join(BASE, "data", "glossary_outfit_zh_en.txt")
REVIEW_CFG = os.path.join(BASE, "configs", "vlm_review.yaml")


def load_yaml(path):
    import yaml
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_glossary():
    terms = []
    with open(GLOSSARY, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "|" not in line:
                continue
            en, zh = [x.strip() for x in line.split("|", 1)]
            if en:
                terms.append(en)
            if zh:
                terms.append(zh)
    return terms


def captions_of(folder):
    out = {}
    for fn in sorted(os.listdir(folder)):
        if fn.endswith(".txt"):
            with open(os.path.join(folder, fn), encoding="utf-8-sig") as f:
                out[fn] = f.read().strip()
    return out


def backup_captions(folder):
    dst = os.path.join(folder, "_review_backup", time.strftime("%Y%m%d_%H%M%S"))
    os.makedirs(dst, exist_ok=True)
    for fn in os.listdir(folder):
        if fn.endswith(".txt"):
            shutil.copy2(os.path.join(folder, fn), os.path.join(dst, fn))
    return dst


def cmd_scan(args):
    terms = load_glossary()
    caps = captions_of(args.dir)
    report = {}
    for fn, cap in caps.items():
        hits = []
        low = cap.lower()
        for t in terms:
            if re.search(r"[\u4e00-\u9fff]", t):
                if t in cap:
                    hits.append(t)
            else:
                if re.search(r"\b%s\b" % re.escape(t), cap, re.IGNORECASE):
                    hits.append(t)
        if hits:
            report[fn] = hits
    print(json.dumps({"mode": "scan", "files_flagged": len(report),
                      "detail": report}, ensure_ascii=False, indent=1))
    return 0


def cmd_contra(args):
    cfg = load_yaml(REVIEW_CFG)
    caps = captions_of(args.dir)
    issues = []

    def add(fn, kind, detail):
        issues.append({"file": fn, "type": kind, "detail": detail})

    # 触发词
    if args.trigger:
        for fn, cap in caps.items():
            if not cap.startswith(args.trigger):
                add(fn, "trigger", "开头不是触发词")
    trigs = {}
    for fn, cap in caps.items():
        head = cap.split(",")[0].split()[0] if cap else ""
        trigs.setdefault(head, []).append(fn)
    if len(trigs) > 1:
        add("(folder)", "trigger-mixed", "多种触发词头：%s" % sorted(trigs))

    # 互斥组
    for group in cfg.get("mutual_exclusion", []):
        for fn, cap in caps.items():
            hit = [g for g in group if g in cap]
            if len(hit) >= 2:
                add(fn, "contradiction", "互斥同现：%s" % hit)

    # 性别：caption 性别词 vs photo report 的 sex
    sex_map = {}
    if args.photo_report and os.path.exists(args.photo_report):
        try:
            rep = json.load(open(args.photo_report, encoding="utf-8"))
            for it in rep.get("items", []):
                if it.get("sex"):
                    sex_map[it["file"]] = it["sex"][0]
        except Exception as e:
            print("photo report 读取失败，跳过性别检查：%s" % e)
    if sex_map:
        img_of = {}
        for fn in caps:
            stem = os.path.splitext(fn)[0]
            for e in (".jpg", ".jpeg", ".png", ".webp"):
                for cand in (stem + e, stem.split("_")[0] + e):
                    p = os.path.join(os.path.dirname(args.dir), cand)
                    if os.path.exists(p):
                        img_of[fn] = cand
                        break
        for fn, cap in caps.items():
            src = img_of.get(fn)
            if not src or src not in sex_map:
                continue
            is_f = sex_map[src] == "female"
            bad = (cfg.get("gender_words_male", []) if is_f
                   else cfg.get("gender_words_female", []))
            hit = [w for w in bad if w in cap]
            if hit:
                add(fn, "gender", "脸属性=%s 但caption含 %s" % (sex_map[src], hit))

    # 跨图服装离群：用词表命中做 doc-freq
    terms = load_glossary()
    df = {}
    for fn, cap in caps.items():
        low = cap.lower()
        for t in terms:
            hit = (t in cap) if re.search(r"[\u4e00-\u9fff]", t) \
                else bool(re.search(r"\b%s\b" % re.escape(t), cap, re.IGNORECASE))
            if hit:
                df.setdefault(t, set()).add(fn)
    ratio = float(cfg.get("outlier_ratio", 0.2))
    n = max(1, len(caps))
    for t, files in sorted(df.items()):
        if len(files) / n < ratio and len(files) < n:
            add("(folder)", "outfit-outlier",
                "词「%s」仅 %d/%d 张有：%s" % (t, len(files), n, sorted(files)[:6]))
    print(json.dumps({"mode": "contra", "issues": len(issues),
                      "detail": issues}, ensure_ascii=False, indent=1))
    return 0


def match_terms(cap, terms, mode):
    """返回命中词表。strict：英文整词、中文精确短语；regex：用户正则。"""
    hits = []
    for t in terms:
        t = t.strip()
        if not t:
            continue
        if mode == "regex":
            try:
                if re.search(t, cap):
                    hits.append(t)
            except re.error:
                continue
        elif re.search(r"[\u4e00-\u9fff]", t):
            if t in cap:
                hits.append(t)
        else:
            if re.search(r"\b%s\b" % re.escape(t), cap, re.IGNORECASE):
                hits.append(t)
    return hits


def cmd_apply_terms(args):
    if args.terms.strip() == "@glossary":
        terms = load_glossary()
    else:
        terms = [t.strip() for t in args.terms.split(",") if t.strip()]
    caps = captions_of(args.dir)
    plan = {}
    for fn, cap in caps.items():
        hits = match_terms(cap, terms, args.mode)
        if hits:
            plan[fn] = hits
    if not args.apply:
        print(json.dumps({"mode": "apply-terms-preview", "terms": terms,
                          "affected": len(plan), "detail": plan},
                         ensure_ascii=False, indent=1))
        return 0
    bdir = backup_captions(args.dir)
    n = 0
    for fn, hits in plan.items():
        p = os.path.join(args.dir, fn)
        cap = open(p, encoding="utf-8").read()
        for t in hits:
            if args.mode == "regex":
                cap = re.sub(t, "", cap)
            elif re.search(r"[\u4e00-\u9fff]", t):
                cap = cap.replace(t, "")
            else:
                cap = re.sub(r"\b%s\b" % re.escape(t), "", cap, flags=re.IGNORECASE)
        cap = re.sub(r"[，,]{2,}", "，", cap).strip("，, ")
        open(p, "w", encoding="utf-8", newline="\n").write(cap + "\n")
        n += 1
    print("已删 %d 个文件，备份：%s" % (n, bdir))
    return 0


def cmd_apply_vlm(args):
    from caption_pipeline import preview, export_reviewed
    bind = args.bind or ('on' if load_yaml(REVIEW_CFG).get('bind_outfit', True) else 'off')
    try:
        plan = preview(args.dir, args.trigger, args.lang, bind)
        if not args.apply:
            print(json.dumps(plan, ensure_ascii=False, indent=2))
            return 1 if plan['errors'] else 0
        if not args.reviewed_token:
            raise ValueError('请先在页面加载整批最终文本，审核后一键写入；命令行需 --reviewed-token 与 --edits-json')
        edits = json.load(open(args.edits_json, encoding='utf-8')) if args.edits_json else {}
        result = export_reviewed(args.dir, args.trigger, args.lang, bind, args.reviewed_token, edits)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    except (ValueError, OSError, TypeError) as exc:
        print(json.dumps({'error': str(exc)}, ensure_ascii=False))
        return 1


def cmd_aireview(args):
    cfg = load_yaml(REVIEW_CFG)
    bind = args.bind if args.bind in ("on", "off") else (
        "on" if cfg.get("bind_outfit", True) else "off")
    rule = cfg.get("bind_rule_on" if bind == "on" else "bind_rule_off", "")
    system = cfg.get("ai_system_prompt", "").replace("{bind_rule}", rule)
    caps = captions_of(args.dir)
    files = sorted(caps)[:args.limit] if args.limit > 0 else sorted(caps)
    if args.dry_run:
        print("system prompt 预览：")
        print(system[:600])
        print("dry-run OK (%d files)" % len(caps))
        return 0
    sys.path.insert(0, os.path.join(BASE, "scripts"))
    import caption_vlm
    import torch
    precision = args.precision
    try:
        model, proc = caption_vlm.load_model(precision, None, args.model)
    except Exception as e:
        if precision == "int8" and ("memory" in str(e).lower() or "dispatch" in str(e).lower()
                                    or "cuda" in str(e).lower()):
            print("INT8 装不下，自动降 NF4")
            torch.cuda.empty_cache()
            precision = "nf4"
            model, proc = caption_vlm.load_model(precision, None, args.model)
        else:
            raise
    out = {}
    for idx, fn in enumerate(files, 1):
        user = "caption 如下（触发词开头）：\n%s" % caps[fn]
        msgs = [{"role": "system", "content": [{"type": "text", "text": system}]},
                {"role": "user", "content": [{"type": "text", "text": user}]}]
        inp = proc.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True,
                                       return_dict=True, return_tensors="pt").to(
                                           caption_vlm._input_device(model))
        with torch.no_grad():
            gen = model.generate(**inp, max_new_tokens=300, do_sample=False)
        text = proc.batch_decode(gen[:, inp["input_ids"].shape[1]:],
                                 skip_special_tokens=True)[0]
        try:
            s, e = text.find("["), text.rfind("]")
            verdicts = json.loads(text[s:e + 1]) if s >= 0 and e > s else [{"raw": text}]
        except Exception:
            verdicts = [{"raw": text}]
        out[fn] = verdicts
        print("[%d/%d] %s -> %d 条建议" % (idx, len(files), fn, len(verdicts)), flush=True)
    with open(os.path.join(args.dir, "_aireview.json"), "w", encoding="utf-8") as f:
        json.dump({"bind": bind, "detail": out}, f, ensure_ascii=False, indent=1)
    print("AI审查完成：%s" % os.path.join(args.dir, "_aireview.json"))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("scan"); p.add_argument("--dir", required=True)
    p = sub.add_parser("contra"); p.add_argument("--dir", required=True)
    p.add_argument("--trigger", default=""); p.add_argument("--photo-report", default="")
    p = sub.add_parser("aireview"); p.add_argument("--dir", required=True)
    p.add_argument("--bind", default="", choices=["", "on", "off"])
    p.add_argument("--model", default="8b", choices=["8b", "4b"])
    p.add_argument("--precision", default="int8", choices=["int8", "nf4"])
    p.add_argument("--limit", type=int, default=0); p.add_argument("--dry-run", action="store_true")
    p = sub.add_parser("apply-terms"); p.add_argument("--dir", required=True)
    p.add_argument("--terms", required=True); p.add_argument("--mode", default="strict",
                                                             choices=["strict", "regex"])
    p.add_argument("--apply", action="store_true")
    p = sub.add_parser("apply-vlm"); p.add_argument("--dir", required=True)
    p.add_argument("--trigger", required=True); p.add_argument("--bind", default="",
                                                               choices=["", "on", "off"])
    p.add_argument("--reviewed-token", default="")
    p.add_argument("--edits-json", default="")
    p.add_argument("--lang", default="cn", choices=["en", "cn"],
                   help="cn=中文写入.txt（默认），en=英文caption写入.txt")
    p.add_argument("--apply", action="store_true")
    args = ap.parse_args(argv)
    from data_policy import guard_environment_write
    guard_environment_write(os.path.join(args.dir, '_review_output.json'))
    return {"scan": cmd_scan, "contra": cmd_contra, "aireview": cmd_aireview,
            "apply-terms": cmd_apply_terms, "apply-vlm": cmd_apply_vlm}[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
