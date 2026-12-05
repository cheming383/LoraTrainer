"""Thin V2 HTTP boundary; portable storage and execution live in separate modules."""
import copy
import json
import math
import mimetypes
import re
import time
import uuid
from pathlib import Path
import caption_pipeline as cp
import caption_prompts
import checkpoint_store
import dataset_store as ds
import data_policy as policy
import project_store as projects
import group_export
import goal_policy
from group_caption import caption_options
import comparison_plan
import training_outputs
from backend_registry import REGISTRY


def active(host):
    if not host.ROOT or not host.ACTIVE_DATASET:raise ValueError('请先打开workspace并选择工作集')
    root=Path(host.ACTIVE_DATASET).resolve()
    if not root.is_dir():raise ValueError('工作集磁盘不可用')
    return root


def send_file(handler,path):
    raw=path.read_bytes();handler.send_response(200)
    handler.send_header('Content-Type',mimetypes.guess_type(str(path))[0] or 'application/octet-stream')
    handler.send_header('Cache-Control','no-store');handler.send_header('Content-Length',str(len(raw)))
    handler.end_headers();handler.wfile.write(raw)


def get(host,handler,path,qs):
    if path in ('/v2','/v2/') or path.startswith('/v2/assets/'):
        name='index.html' if path in ('/v2','/v2/') else path.removeprefix('/v2/assets/')
        if name not in ('index.html','styles.css','app.js','training-matrix.js'):raise ValueError('页面不存在')
        send_file(handler,Path(host.APP_ROOT)/'ui/v2'/name);return
    if path=='/api/v2/state':
        root=Path(host.ROOT) if host.ROOT else None
        rows=[] if not root or not root.is_dir() else [{'name':p.name,'goal':projects.goal_of(p)} for p in sorted(root.iterdir()) if projects.recognized(p)]
        handler._send({'workspace':host.ROOT,'active':Path(host.ACTIVE_DATASET).name if host.ACTIVE_DATASET else '',
                       'datasets':rows,'goals':goal_policy.describe(),'version':host.GUI_VER});return
    if path=='/api/v2/backends':
        handler._send({'backends':[dict(d,check=REGISTRY.get(d['id']).check(host.RESOURCE_ROOT)) for d in REGISTRY.describe()],
                       'resources':host.RESOURCE_ROOT});return
    if path=='/api/v2/queue':
        with host._lock:
            rows=[]
            for job in host._jobs:
                visible={k:v for k,v in job.items() if k not in ('proc','v2_assets','v2_project','caption_plan','comparison_plan','pipeline_spec')}
                visible['snapshot_summary']={'backend_id':job.get('backend_id'),'backend_revision':job.get('backend_revision'),
                    'goal':job.get('v2_project',{}).get('goal'),'groups':job.get('v2_project',{}).get('groups',[]),
                    'images':len(job.get('v2_assets',job.get('caption_plan',{}).get('assets',[]))),
                    'cells':job.get('comparison_plan',{}).get('count',0),'steps':job.get('steps'),'rank':job.get('rank'),'accum':job.get('accum')}
                visible['caption_model']=job.get('caption_plan',{}).get('model','');rows.append(visible)
            handler._send({'running':host._running,'jobs':rows,'warnings':dict(host._queue_warnings)})
        return
    if path=='/api/v2/project':handler._send(projects.public(active(host)));return
    if path=='/api/v2/catalog':
        root=active(host)
        name=(qs.get('dataset') or [''])[0]
        dataset=ds.dataset_path(Path(host.ROOT), name) if name else root
        if not projects.recognized(dataset):
            raise ValueError('找不到指定工作集')
        handler._send({'files':comparison_plan.catalog(host.ROOT, dataset)});return
    if path=='/api/v2/training-samples':
        root=active(host)
        if qs.get('dataset') and qs['dataset'] != [root.name]:
            raise ValueError('当前工作集已切换')
        handler._send(training_outputs.validation_samples(root));return
    if path=='/api/v2/training-sample':
        root=active(host)
        if qs.get('dataset') != [root.name]:
            raise ValueError('当前工作集已切换')
        file=training_outputs.image_path(root, (qs.get('file') or [''])[0])
        send_file(handler,file);return
    if path=='/api/v2/comparisons':
        root=active(host);base=root/'.project/evaluations';items=[]
        if base.is_dir():
            for p in sorted(base.glob('v2_*/manifest.json'),reverse=True):
                policy.no_links(root,p);doc=cp.read_json(p)
                items.append({'id':p.parent.name,'count':doc['count'],'done':sum(c['status']=='done' for c in doc['cells']),
                              'failed':sum(c['status']=='failed' for c in doc['cells']),
                              'url':'/api/v2/report?dataset='+root.name+'&file='+p.parent.relative_to(root).as_posix()+'/index.html'})
        handler._send({'items':items});return
    if path=='/api/v2/report':
        name=(qs.get('dataset') or [''])[0];root=ds.dataset_path(Path(host.ROOT),name)
        rel=(qs.get('file') or [''])[0];file=root/rel
        policy.no_links(root,file)
        if not ds.within(root/'.project/evaluations',file) or file.suffix not in ('.html','.json','.png') or not file.is_file():raise ValueError('比较产物不存在')
        # Relative image and JSON links need a stable directory URL; use the route below.
        handler.send_response(302);handler.send_header('Location','/api/v2/artifacts/'+name+'/'+rel);handler.end_headers();return
    if path.startswith('/api/v2/artifacts/'):
        from urllib.parse import unquote
        parts=unquote(path.removeprefix('/api/v2/artifacts/')).split('/',1)
        if len(parts)!=2:raise ValueError('产物路径无效')
        root=ds.dataset_path(Path(host.ROOT),parts[0]);file=root/parts[1];policy.no_links(root,file)
        if not ds.within(root/'.project/evaluations',file) or file.suffix not in ('.html','.json','.png') or not file.is_file():raise ValueError('产物不存在')
        send_file(handler,file);return
    handler._send({'error':'接口不存在'},404)


def enqueue(host,root,kind,name,fields):
    with host._lock:
        jid=host._next_id(str(root));job={'schema_version':2,'id':jid,'kind':kind,'name':name,'dataset':str(root),'target':str(root),
                                       'dataset_id':ds.metadata(root)['id'],
                                       'output_rel':str(root),'status':'queued','exit_code':None,'created':time.strftime('%Y-%m-%d %H:%M:%S')}
        job.update(fields);host._bind_job(job,dataset=root);host._enqueue(job)
    return dict(job)


def crop(host,body):
    root=active(host);stem=str(body.get('stem','')).strip()
    if not re.fullmatch(r'[^\\/:*?"<>|\s.][^\\/:*?"<>|\s]*',stem) or stem in ('.','..'):raise ValueError('请输入有效的截图目录前缀')
    return enqueue(host,root,'whole_crop','整图保留 '+stem,{'stem':stem})


def caption(host,body):
    root=active(host);doc=projects.read(root);groups={g['id']:g for g in doc['groups']}
    selected=set(body.get('images') or []);scope=body.get('group','all');folder=body.get('folder','all')
    rows=[];default=caption_prompts.selected(root, doc['goal'])
    for image in projects.asset_paths(root):
        rel=image.relative_to(root).as_posix();g=groups[doc['memberships'][rel]]
        if scope!='all' and g['id']!=scope or folder!='all' and image.parent.name!=folder or selected and rel not in selected:continue
        if body.get('face_all') and 'face' not in image.parent.name.lower():continue
        if not g['trigger'].strip():raise ValueError('请先保存组触发词：'+g['name'])
        rows.append({'source':rel,'group_id':g['id'],'trigger':g['trigger'].strip(),
                     'face':doc['goal']=='person' and 'face' in image.parent.name.lower(),
                     'prompts':goal_policy.prompts(g,default),'image_sha256':ds.digest(image),
                     'annotation_sha256':cp.file_hash(image.with_suffix('.vlm.json'))})
    limit=max(0,int(body.get('limit') or 0))
    if limit:rows=rows[:limit]
    if not rows:raise ValueError('当前范围没有可打标图片')
    model = body.get('model', '4b')
    precision = body.get('precision', 'nf4')
    settings = caption_options(body)
    if model not in ('4b', '8b') or precision not in ('nf4', 'int8'):
        raise ValueError('打标模型或量化精度无效')
    host._compute_python('caption')
    if not host._vlm_model_ready(host.RESOURCE_ROOT,model):raise ValueError('未找到完整 Qwen3-VL '+model+' 模型，请按资源说明放置')
    return enqueue(host,root,'group_caption','按组打标 '+str(len(rows))+' 张',{'caption_plan':{'assets':rows,'redo':bool(body.get('redo')),'model':model,'precision':precision,**settings}})


def training_resolutions(value):
    parts = value.split('+') if isinstance(value, str) else []
    if not parts or len(set(parts)) != len(parts) or any(part not in ('512', '768', '1024') for part in parts):
        raise ValueError('请选择 512、768、1024 中的一项或多项')
    return sorted(map(int, parts))


def train(host,body,preview=False,root=None,planning=False):
    root=Path(root).resolve() if root else active(host);doc=projects.read(root);projects.validate(root,doc)
    backend=REGISTRY.get(str(body.get('backend_id','')))
    if not backend.descriptor['trainable']:raise ValueError(backend.descriptor['status'])
    assets=[] if planning else group_export.training_assets(root,doc)
    def integer(key,default,lo,hi):
        n=body.get(key,default)
        if isinstance(n,bool) or float(n)!=int(n) or not lo<=int(n)<=hi:raise ValueError(key+'超出范围')
        return int(n)
    steps=integer('steps',2500,1,1000000);save=integer('save_every',250,1,steps)
    rank=integer('rank',16,1,256);accum=integer('accum',1,1,128)
    lr=float(body.get('lr','1e-4'))
    if not math.isfinite(lr) or not 0<lr<=0.01:raise ValueError('学习率范围无效')
    resolution = '+'.join(map(str, training_resolutions(body.get('resolution_label', '512+768+1024'))))
    prompts=body.get('prompts',[])
    if not isinstance(prompts,list) or not 1<=len(prompts)<=10 or not all(isinstance(p,str) and p.strip() for p in prompts):raise ValueError('请填写1至10条验证提示词')
    name=str(body.get('name','')).strip()
    if not name or name in ('.','..') or re.search(r'[\\/:*?"<>|\x00-\x1f]',name) or name.endswith(('.',' ')):raise ValueError('训练任务名无效')
    output=root/'training'/name;policy.assert_writable(root,output)
    if output.exists() or any(j.get('status') in ('queued','running') and Path(j.get('output_rel',''))==output for j in host._jobs):raise ValueError('已有同名输出或排队任务，请换任务名')
    repeats={'g_'+a['group_id']:a['repeat'] for a in assets}
    job={'dataset':str(root),'_dataset':str(root),'name':name,'output_rel':str(output),'lora_name':re.sub(r'\s','_',name),
         'backend_id':backend.descriptor['id'],'steps':steps,'save_every':save,'resolution_label':resolution,'rank':rank,'accum':accum,'lr':lr,
         'repeats':repeats,'prompts':[p.strip() for p in prompts],'sample_names':['sample%d'%(i+1) for i in range(len(prompts))],
         'v2_assets':assets,'v2_project':copy.deepcopy(doc),'lang':'cn','trigger':'','allow_unconfirmed':body.get('allow_unconfirmed') is True}
    check=backend.check(host.RESOURCE_ROOT)
    warnings=projects.family_warnings(doc)
    if preview:return {'config':host.build_config(dict(job,snapshot='.project/jobs/PREVIEW/input')),'check':check,'warnings':warnings,
                       'images':len(assets),'weighted_images':sum(a['repeat'] for a in assets),'groups':len(repeats)}
    if not check['ok']:raise ValueError('模型/训练器资源不完整：'+', '.join(check['missing']))
    pending=[a['source'] for a in assets if Path(a['source']).name in ds.pending_reviews(root,root/Path(a['source']).parent)]
    if (pending or warnings) and not job['allow_unconfirmed']:return {'needs_confirmation':True,'pending':pending,'message':('\n'.join(warnings)+'\n' if warnings else '')+'图片修改后尚未确认标注或留出族重叠，仍使用当前图片和已写入txt加入训练？'}
    host._compute_python('train')
    if callable(getattr(backend,'revision',None)):job['backend_revision']=backend.revision(host.RESOURCE_ROOT)
    if planning:return job
    return enqueue(host,root,'train',name,job)


def pipeline(host,body):
    import v2_pipeline
    root=active(host);doc=projects.read(root);projects.validate(root,doc)
    if projects.asset_paths(root) or cp.images(root/'待截图'):raise ValueError('自动流程仅用于空工作集，已有成果请用各页面接续')
    primary=body.get('group');face=body.get('face_group') or primary;groups={g['id']:g for g in doc['groups']}
    for gid in (primary,face):
        if gid not in groups or groups[gid]['use']!='train' or not groups[gid]['trigger'].strip():raise ValueError('请选择已保存触发词的训练组')
    source=Path(str(body.get('source',''))).expanduser()
    if not str(body.get('source','')).strip() or not source.is_absolute() or not source.is_dir():raise ValueError('自动流程源目录须为本机实际绝对路径')
    model=body.get('caption_model','4b')
    if model not in ('4b','8b') or not host._vlm_model_ready(host.RESOURCE_ROOT,model):raise ValueError('缺少选定的完整Qwen3-VL模型')
    host._compute_python('caption')
    if doc['goal']=='person':
        host._compute_python('qc');host._compute_python('crop')
    job=train(host,dict(body,allow_unconfirmed=True),root=root,planning=True)
    policy.protect_source(root,source)
    job['source']=str(source.resolve());job['pipeline_spec']={'project':copy.deepcopy(doc),'group':primary,'face_group':face,
        'caption_model':model,'default_prompt':caption_prompts.selected(root, doc['goal']), 'caption_options':caption_options(body),'stages':v2_pipeline.stages(doc['goal'])}
    return enqueue(host,root,'v2_pipeline',job['name'],job)


def post(host,handler,path,body):
    if path in ('/api/v2/queue/stop', '/api/v2/queue/remove'):
        handler._send(host.change_queue_job(body.get('id'), path.rsplit('/', 1)[1]))
        return
    if path=='/api/v2/evaluation-review':
        root=ds.dataset_path(Path(host.ROOT),str(body.get('dataset','')))
        ident=str(body.get('id',''))
        if not re.fullmatch(r'v2_[A-Za-z0-9_-]+',ident):raise ValueError('比较编号无效')
        folder=root/'.project/evaluations'/ident;policy.assert_writable(root,folder/'review.json')
        plan=cp.read_json(folder/'manifest.json')
        valid={c['id'] for c in plan['cells']};reviews=body.get('reviews')
        if not isinstance(reviews,dict) or set(reviews)-valid:raise ValueError('评估格范围无效')
        for value in reviews.values():
            if not isinstance(value,dict) or value.get('rating') not in ('','符合目标','部分符合','不符合') or not isinstance(value.get('note'),str) or len(value['note'])>10000:raise ValueError('人工评估内容无效')
        with cp.folder_lock(folder):ds.atomic_json(folder/'review.json',reviews)
        handler._send({'ok':True});return
    if path=='/api/v2/select':
        if not host.ROOT:raise ValueError('请先打开workspace')
        root=ds.dataset_path(Path(host.ROOT),str(body.get('name','')))
        if not projects.recognized(root):raise ValueError('请选择已存在的工作集')
        host.select_dataset(root.name);settings=host._load_settings();settings['workdir']=root.name;host._save_settings(settings)
        handler._send({'ok':True});return
    if path=='/api/v2/create':
        if not host.ROOT:raise ValueError('请先打开workspace')
        root=projects.create(host.ROOT,body.get('goal'),str(body.get('name','')).strip())
        host.select_dataset(root.name);settings=host._load_settings();settings['workdir']=root.name;host._save_settings(settings)
        handler._send(projects.public(root));return
    root=active(host)
    if body.get('_dataset_name') and body['_dataset_name']!=root.name:raise ValueError('工作集已切换，请重新加载页面后操作')
    if path=='/api/v2/catalog/path':
        handler._send({'files':comparison_plan.external_catalog(host.ROOT, body.get('path', ''))});return
    if path == '/api/v2/queue/cleanup':
        with host._lock:
            jobs = [job for job in host._jobs if host._same_dataset(job.get('_dataset'), str(root))]
            if any(job['status'] == 'running' for job in jobs):
                raise ValueError('当前工作集还有任务在执行，结束后可清理续训文件')
            handler._send(checkpoint_store.cleanup(root, jobs, apply=body.get('apply') is True))
        return
    if path=='/api/v2/project':
        handler._send({'project':projects.save(root,body['project'],body['token'])});return
    if path=='/api/v2/review':handler._send(group_export.preview(root,body.get('group','all'),body.get('folder','all'),body.get('source','annotation')));return
    if path=='/api/v2/export':
        plan=group_export.preview(root,body.get('group','all'),body.get('folder','all'),body.get('source','annotation'))
        pending=[r['id'] for r in plan['rows'] if Path(r['id']).name in ds.pending_reviews(root,root/Path(r['id']).parent)]
        if pending and body.get('allow_unconfirmed') is not True:
            handler._send({'needs_confirmation':True,'pending':pending,'message':'有图片修改后尚未确认标注，仍要写入本次审查文本？确认标记保持不变。'});return
        handler._send(group_export.export(root,body.get('group','all'),body.get('folder','all'),body['token'],body['edits'],body.get('source','annotation')));return
    if path=='/api/v2/pipeline':handler._send(pipeline(host,body));return
    if path=='/api/v2/caption':handler._send(caption(host,body));return
    if path=='/api/v2/crop':handler._send(crop(host,body));return
    if path in ('/api/v2/train','/api/v2/train-preview'):handler._send(train(host,body,path.endswith('preview')));return
    if path in ('/api/v2/comparison-preview','/api/v2/comparison'):
        plan=comparison_plan.build(host.ROOT,body,REGISTRY)
        if path.endswith('preview'):handler._send({'count':plan['count'],'settings':plan['settings']});return
        ident='v2_'+time.strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:8];rel='.project/evaluations/'+ident
        handler._send(enqueue(host,root,'comparison','比较 '+str(plan['count'])+' 格',{'comparison_plan':plan,'comparison_rel':rel,'output_rel':str(root/rel)}));return
    handler._send({'error':'接口不存在'},404)
