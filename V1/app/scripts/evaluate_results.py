"""Queued evaluation worker: fixed generation pairs, offline metrics, full matrix."""
import argparse
import csv
import json
import statistics
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import dataset_store as store
import data_policy as policy
from evaluation_metrics import FaceMetric, QualityMetric, aggregate, cosine, digest
from comfyui_test import api, generate, render_workflow, values, WORKSPACE_LOADERS


def score_report(report, root, face=None, quality=None, save=lambda: None):
    """Injected adapters make math/error handling testable without fake production scores."""
    quality = quality or {}
    embeddings = {}

    def inspect(record, reference=False):
        key = record.get('image')
        if not key:
            return None
        path = root / key
        if face:
            if key not in embeddings:
                try:
                    result = face(path)
                    record['face'] = {k: v for k, v in result.items() if k != 'embedding'}
                    embeddings[key] = result['embedding']
                    if result.get('bbox'):
                        from PIL import Image
                        with Image.open(path) as im:
                            crop = Path(key).with_name(Path(key).stem + '_face.png').as_posix()
                            im.crop(tuple(result['bbox'])).save(root / crop)
                            record['face_image'] = crop
                except Exception as exc:
                    record['face_error'] = str(exc)
                    embeddings[key] = None
            vector = embeddings[key]
        else:
            vector = None
        if not reference:
            record['quality'] = {}
            record['quality_errors'] = {}
            for name, metric in quality.items():
                try: record['quality'][name] = metric(path)
                except Exception as exc: record['quality_errors'][name] = str(exc)
        return vector

    refs = [inspect(r, True) for r in report['references']]
    report['reference_valid'] = sum(v is not None for v in refs)
    for candidate in report['candidates']:
        matrix = []
        for row in candidate['images']:
            embedding = inspect(row)
            matrix.append([cosine(embedding, ref) for ref in refs])
            save()
        candidate['matrix'] = matrix
        candidate['summary'] = aggregate(matrix)
        candidate['summary']['generation_errors'] = sum(bool(r.get('error')) for r in candidate['images'])
        candidate['summary']['quality'] = {}
        for name in quality:
            valid = [r.get('quality', {}).get(name) for r in candidate['images']]
            valid = [x for x in valid if x is not None]
            candidate['summary']['quality'][name] = {'mean': statistics.mean(valid) if valid else None,
                                                    'valid': len(valid), 'total': len(candidate['images'])}
        groups = {}
        for row, score in zip(candidate['images'], candidate['summary']['row_scores']):
            groups.setdefault(row.get('prompt', '已有图片'), []).append(score)
        candidate['by_prompt'] = [{'prompt': p, 'valid': len([s for s in scores if s is not None]),
                                   'total': len(scores), 'mean': statistics.mean([s for s in scores if s is not None])
                                   if any(s is not None for s in scores) else None} for p, scores in groups.items()]
        with (root / (candidate['id'] + '_matrix.csv')).open('w', encoding='utf-8-sig', newline='') as f:
            writer = csv.writer(f)
            # Spreadsheet formula characters in filenames are escaped for CSV export.
            def safe(s):
                s = str(s)
                return "'" + s if s.startswith(('=', '+', '-', '@', '\t', '\r')) else s
            writer.writerow(['generated/reference'] + [safe(r['name']) for r in report['references']] + ['row_median'])
            for row, cells, score in zip(candidate['images'], matrix, candidate['summary']['row_scores']):
                writer.writerow([safe(row['name'])] + ['' if x is None else x for x in cells] + ['' if score is None else score])
        save()

    # Only fixed generation pairs may be compared across candidates. Existing folders
    # have no guaranteed correspondence even when filenames happen to match.
    if report.get('mode') == 'generate' and report['candidates']:
        maps = []
        for c in report['candidates']:
            maps.append({(r.get('prompt_template'), r.get('seed')): score
                         for r, score in zip(c['images'], c['summary']['row_scores']) if score is not None})
        common = set.intersection(*(set(m) for m in maps))
        for c, scores in zip(report['candidates'], maps):
            c['summary']['paired_count'] = len(common)
            c['summary']['paired_mean'] = statistics.mean(scores[k] for k in common) if common else None
        save()


def run(manifest_path, resources):
    manifest_path = Path(manifest_path).resolve()
    root = manifest_path.parent
    dataset = root.parents[2]
    if root.parent.name != 'evaluations' or root.parent.parent.name != '.project':
        raise ValueError('评估必须存放在数据集 .project/evaluations 下')
    policy.assert_writable(dataset, root)
    spec = json.loads(manifest_path.read_text(encoding='utf-8'))
    # Retry retains the immutable inputs, but produces a distinct attempt directory/report.
    import time
    attempt = root / ('attempt_' + str(time.time_ns()))
    attempt.mkdir()
    report = {'id': spec['id'], 'status': 'running', 'mode': spec['mode'], 'references': spec['references'],
              'candidates': [], 'errors': [], 'metrics': {}, 'notes': spec['notes'],
              'manifest_sha256': digest(manifest_path), 'aggregation': spec['aggregation'], 'attempt': attempt.name}

    def save():
        if not dataset.is_dir(): raise OSError('输出数据集已断开')
        policy.assert_writable(dataset, root / 'report.json')
        store.atomic_json(root / 'report.json', report)
        store.atomic_json(attempt / 'report.json', report)

    face, quality = None, {}
    direct_lora = spec.get('schema', 1) >= 2
    save()
    try:
        for name in spec['metrics']:
            try:
                metric = FaceMetric(resources) if name == 'face' else QualityMetric(name, resources)
                if name == 'face': face = metric
                else: quality[name] = metric
                report['metrics'][name] = metric.metadata
            except Exception as exc:
                report['errors'].append(name + ' 不可用：' + str(exc))
        save()
        if face is None and not quality:
            raise ValueError('所有已选评分都不可用，请补齐评估环境/模型；未提交生成任务')
        if spec['mode'] == 'generate':
            addr = spec['generation']['addr']
            report['comfy_system'] = api(addr, '/system_stats')
            if direct_lora:
                loaders = {node['class_type'] for node in spec['workflow'].values()} & set(WORKSPACE_LOADERS.values())
                for loader in sorted(loaders):
                    if loader not in api(addr, '/object_info/' + loader):
                        raise ValueError('请先在 ComfyUI 安装并配置工作集 LoRA 加载节点，重启 ComfyUI 后重试。见比较页说明。')
        for candidate in spec['candidates']:
            rowset = dict(candidate, images=[])
            report['candidates'].append(rowset)
            if spec['mode'] == 'existing':
                rowset['images'] = [dict(item) for item in candidate['inputs']]
                continue
            path = Path(candidate['path'])
            if not path.is_absolute(): path = dataset / path
            # Validate each checkpoint before submitting any of its samples.
            try:
                stat = path.stat()
                before = (stat.st_size, stat.st_mtime_ns)
                rowset['model_sha256'] = digest(path)
                stat = path.stat()
                if (stat.st_size, stat.st_mtime_ns) != before:
                    raise ValueError('候选模型读取期间被修改，请重新评估')
            except (OSError, ValueError) as exc:
                rowset['model_error'] = str(exc)
                before = None
            for pi, prompt_template in enumerate(spec['prompts']):
                prompt = prompt_template.replace('{trigger}', candidate['trigger'])
                for seed in spec['seeds']:
                    label = 'p%02d_s%s' % (pi+1, seed)
                    row = {'name': label, 'prompt': prompt, 'prompt_template': prompt_template, 'seed': seed}
                    rowset['images'].append(row)
                    save()
                    try:
                        if before is None: raise ValueError(rowset['model_error'])
                        if (path.stat().st_size, path.stat().st_mtime_ns) != before:
                            raise ValueError('候选模型执行期间被修改，请重新评估')
                        settings = spec['generation']
                        lora = str(path.resolve()) if direct_lora else candidate['remote_lora']
                        parameters = values(settings, lora, prompt, seed, candidate['strength'],
                                            'zlora_eval/' + spec['id'] + '/' + candidate['id'] + '/' + label)
                        if direct_lora:
                            parameters['__LORA_SHA256__'] = rowset['model_sha256']
                        graph = render_workflow(spec['workflow'], parameters)
                        workflow_file = attempt / (candidate['id'] + '_' + label + '.json')
                        store.atomic_json(workflow_file, graph)
                        row['workflow'] = workflow_file.relative_to(root).as_posix()
                        def submitted(ident):
                            row['prompt_id'] = ident; save()
                            print(candidate['label'] + ' ' + label + ' prompt_id=' + ident, flush=True)
                        image, ident = generate(settings['addr'], graph, attempt / candidate['id'] / label, submitted)
                        row['image'] = image.relative_to(root).as_posix()
                        row['sha256'] = digest(image)
                    except Exception as exc:
                        row['error'] = str(exc)
                        report['errors'].append(candidate['label'] + ' / ' + label + '：' + str(exc))
                        # A timeout must not enqueue the rest behind an unknown remote task.
                        if isinstance(exc, TimeoutError): raise
                    save()
        report['status'] = 'scoring'; save()
        score_report(report, root, face, quality, save)
        report['status'] = 'partial' if report['errors'] or any(
            r.get('face_error') or r.get('quality_errors') for c in report['candidates'] for r in c['images']) else 'completed'
        if face and not report.get('reference_valid'):
            report['errors'].append('没有有效参考脸，身份分数不可用')
            report['status'] = 'partial'
        save()
        print('评估报告：' + str(root / 'report.json'), flush=True)
        return 0 if report['status'] == 'completed' else 1
    except Exception as exc:
        report['status'] = 'failed'; report['errors'].append(str(exc)); save()
        raise


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--manifest', required=True)
    p.add_argument('--resources', required=True)
    a = p.parse_args()
    return run(a.manifest, a.resources)


if __name__ == '__main__':
    raise SystemExit(main())
