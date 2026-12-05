"""Small HTTP integration for the test-generation panel; no GPU imports."""
import json
import mimetypes
import sys
import time
from pathlib import Path
import evaluation_store as evaluations


def get(gui, handler, route, query):
    def param(k): return (query.get(k) or [''])[0]
    try:
        if route == '/api/evaluation/catalog':
            requested = param('dataset')
            dataset = gui.ACTIVE_DATASET
            if requested:
                dataset = Path(gui._resolve_fs(requested)).resolve()
                if not dataset.is_dir():
                    raise ValueError('其他工作集目录不存在')
            handler._send({'candidates': evaluations.catalog(dataset), 'prompts': evaluations.DEFAULT_PROMPTS,
                           'dataset': Path(dataset).name if dataset else '',
                           'resources': evaluations.resources_status(gui.RESOURCE_ROOT)})
        elif route == '/api/evaluation/runs':
            handler._send({'runs': evaluations.list_runs(gui.ACTIVE_DATASET) if gui.ACTIVE_DATASET else []})
        elif route in ('/api/evaluation/report', '/api/evaluation/file'):
            if not gui.ACTIVE_DATASET: raise ValueError('请先选择工作集')
            root = evaluations.run_root(gui.ACTIVE_DATASET, param('id'))
            if route.endswith('/report'):
                report = json.loads((root / 'report.json').read_text(encoding='utf-8'))
                manifest = json.loads((root / 'manifest.json').read_text(encoding='utf-8'))
                report['manifest'] = manifest
                # A terminated process cannot finish its report. Overlay actual queue state.
                with gui._lock:
                    jobs = [j for j in gui._jobs if j.get('evaluation_id') == param('id') and
                            gui._same_dataset(j.get('_dataset', ''), gui.ACTIVE_DATASET)]
                if jobs: report['queue_status'] = jobs[-1]['status']
                handler._send(report)
            else:
                p = root / param('file')
                gui.policy.no_links(root, p)
                if not gui.ds_store.within(root, p) or p.suffix.lower() not in ('.png', '.jpg', '.csv', '.json'):
                    raise ValueError('报告文件路径无效')
                data = p.read_bytes()
                handler.send_response(200)
                handler.send_header('Content-Type', mimetypes.guess_type(str(p))[0] or 'application/octet-stream')
                handler.send_header('Content-Length', str(len(data)))
                handler.send_header('Cache-Control', 'no-store')
                handler.end_headers(); handler.wfile.write(data)
        else:
            handler._send({'error': 'not found'}, 404)
    except (OSError, ValueError, TypeError, KeyError) as exc:
        handler._send({'error': str(exc)}, 400)


def post(gui, handler, route, body):
    if route == '/api/evaluation/images':
        handler._send({'images': [{'path': str(p), 'name': p.name} for p in evaluations.image_paths(
            [gui._resolve_fs(str(x)) for x in body.get('paths', [])])]})
        return
    if route != '/api/evaluation/start':
        handler._send({'error': 'not found'}, 404); return
    payload = dict(body)
    payload['references'] = [gui._resolve_fs(str(p)) for p in body.get('references', [])]
    payload['candidates'] = [dict(c, path=gui._resolve_fs(str(c.get('path') or ''))) for c in body.get('candidates', [])]
    if payload.get('generation', {}).get('workflow'):
        payload['generation'] = dict(payload['generation'], workflow=gui._resolve_fs(payload['generation']['workflow']))
    root, manifest = evaluations.prepare(gui.ACTIVE_DATASET, payload)
    with gui._lock:
        job = {'id': gui._next_id(), 'kind': 'evaluation', 'name': '比较_' + manifest['id'],
               'dataset': gui.ACTIVE_DATASET, 'target': str(root), 'output_rel': str(root),
               'evaluation_id': manifest['id'], 'status': 'queued', 'exit_code': None, 'config': '', 'log': '',
               'created': time.strftime('%Y-%m-%d %H:%M:%S'),
               'argv': [str(Path(gui.APP_ROOT) / 'scripts/evaluate_results.py'), '--manifest', str(root / 'manifest.json'),
                        '--resources', gui.RESOURCE_ROOT]}
        gui._enqueue(job)
    if body.get('start', True): gui.start_queue()
    handler._send({'id': manifest['id'], 'job': job['uid'], 'reference_count': len(manifest['references'])})
