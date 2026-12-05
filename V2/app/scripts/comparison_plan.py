"""Reference-free checkpoint and two-LoRA comparison plans. No inference imports."""
import itertools
import math
import json
import re
from pathlib import Path
import dataset_store as ds
import project_store as projects
from data_policy import no_links
from training_outputs import OUTPUT_DIRS, regular_files


def source_info(workspace,file):
    if not ds.within(workspace, file):
        match = re.search(r'_(\d{6,})$', file.stem)
        return {'dataset': '', 'dataset_id': '', 'run': file.parent.name, 'backend_id': '',
                'parameters': {}, 'step': int(match[1]) if match else None}
    rel=file.relative_to(workspace);dataset=Path(workspace)/rel.parts[0]
    info={'dataset':rel.parts[0],'dataset_id':'','run':'','backend_id':'','parameters':{},'step':None}
    identity=dataset/'.project/dataset.json'
    try:
        no_links(dataset, identity)
        if identity.is_file():info['dataset_id']=json.loads(identity.read_text(encoding='utf-8-sig')).get('id','')
    except (OSError, ValueError, AttributeError):
        pass
    if len(rel.parts)>3 and rel.parts[1] in ('training','output'):info['run']=rel.parts[2]
    queue=dataset/'.project/logs/gui_queue.json'
    try:
        no_links(dataset, queue)
        if queue.is_file():
            jobs=json.loads(queue.read_text(encoding='utf-8-sig'))
            job=next((j for j in reversed(jobs) if isinstance(j, dict) and j.get('name')==info['run']
                      and j.get('kind','train') in ('train','pipeline','v2_pipeline')),None)
            if job:
                info['backend_id']=job.get('backend_id') or 'zimage_turbo'
                info['parameters']={k:job[k] for k in ('rank','accum','lr','steps','resolution_label','backend_revision') if k in job}
    except (OSError, ValueError, TypeError):
        pass
    match=re.search(r'_(\d{6,})$',file.stem)
    if match:info['step']=int(match.group(1))
    return info


def catalog(workspace, dataset=None):
    root = Path(workspace).resolve()
    datasets = [Path(dataset)] if dataset is not None else sorted(root.iterdir())
    found = []
    for dataset in datasets:
        if not projects.recognized(dataset) or dataset.parent != root:
            continue
        no_links(root, dataset)
        for sub in OUTPUT_DIRS:
            base=dataset/sub
            if not base.is_dir():continue
            no_links(dataset, base)
            for file in sorted(regular_files(base, {'.safetensors'})):
                found.append({'path':file.relative_to(root).as_posix(),'dataset':dataset.name,
                              'run':file.relative_to(dataset).parts[1] if len(file.relative_to(dataset).parts)>2 else sub,
                              'bytes':file.stat().st_size})
    return found


def source_path(workspace, value, external=False):
    root = Path(workspace).resolve()
    file = Path(value)
    if not file.is_absolute():
        if '..' in file.parts or file.anchor:
            raise ValueError('LoRA 相对路径无效：' + value)
        file = root / file
        no_links(root, file)
    elif external is True:
        if '..' in file.parts:
            raise ValueError('请填写明确的 LoRA 绝对路径')
        no_links(Path(file.anchor), file)
    else:
        raise ValueError('绝对路径须通过「追加来源」指定：' + value)
    if file.suffix.lower() != '.safetensors' or not file.is_file():
        raise ValueError('找不到 LoRA 权重文件：' + value)
    return file


def external_catalog(workspace, value):
    root = Path(workspace).resolve()
    location = Path(str(value).strip())
    if not location.is_absolute() or '..' in location.parts:
        raise ValueError('请填写 LoRA 文件或输出目录的绝对路径')
    no_links(Path(location.anchor), location)
    files = sorted(regular_files(location, {'.safetensors'})) if location.is_dir() else [
        source_path(root, str(location), external=True)]
    if not files:
        raise ValueError('指定目录没有找到 LoRA 权重')
    return [{'path': file.relative_to(root).as_posix() if ds.within(root, file) else str(file),
             'external': not ds.within(root, file), 'dataset': '指定路径', 'run': file.parent.name,
             'bytes': file.stat().st_size} for file in files]


def build(workspace, body, registry):
    root=Path(workspace).resolve();backend=registry.get(body.get('backend_id',''))
    if not callable(getattr(backend,'inference_graph',None)):raise ValueError('此后端未实现比较推理')
    mode=body.get('mode','checkpoints');prompts=body.get('prompts');seeds=body.get('seeds')
    if not isinstance(prompts,list) or not 1<=len(prompts)<=100 or not all(isinstance(p,str) and p.strip() for p in prompts):raise ValueError('需要1至100条提示词')
    if not isinstance(seeds,list) or not 1<=len(seeds)<=100 or not all(type(s) is int and 0<=s<2**64 for s in seeds):raise ValueError('种子必须是非负64位整数')
    def number(key,default,lo,hi,integer=False):
        v=body.get(key,default)
        if isinstance(v,bool):raise ValueError(key+'无效')
        n=int(v) if integer else float(v)
        if not math.isfinite(n) or not lo<=n<=hi:raise ValueError(key+'超出范围')
        return n
    settings={'width':number('width',768,64,4096,True),'height':number('height',1024,64,4096,True),
              'steps':number('steps',backend.descriptor['sample_steps'],1,200,True),'cfg':number('cfg',backend.descriptor['cfg'],0,30),
              'negative':str(body.get('negative','')),'unet':str(body.get('unet','')).strip(),
              'clip':str(body.get('clip','qwen_3_4b.safetensors')).strip(),'vae':str(body.get('vae','ae.safetensors')).strip()}
    if settings['width']%16 or settings['height']%16:raise ValueError('宽高须为16的倍数')
    if not settings['unet'] or not settings['clip'] or not settings['vae']:raise ValueError('请填写ComfyUI实际主模型、文本编码器、VAE文件名')
    def source(value):
        if not isinstance(value,dict):raise ValueError('LoRA文件选择无效')
        rel=str(value.get('path',''))
        file=source_path(root, rel, value.get('external') is True)
        info=source_info(root,file);known=info['backend_id']
        if known and known!=backend.descriptor['id'] and not body.get('allow_cross_backend'):raise ValueError('源LoRA后端为'+known+'，与比较底模不一致；若专门测试跨底模兼容，请明确勾选跨底模测试')
        if not known and not body.get('allow_unknown_backend'):raise ValueError('无法从训练记录确认此LoRA底模：'+rel+'；请核对后勾选未知来源兼容确认')
        external = not ds.within(root, file)
        return {'path':str(file) if external else file.relative_to(root).as_posix(),
                'external':external,'sha256':ds.digest(file),'remote_name':str(value.get('remote_name','')).strip(),'provenance':info}
    combos=[]
    if mode=='checkpoints':
        choices=body.get('checkpoints',[])
        if not isinstance(choices,list) or not choices:raise ValueError('请选择实际检查点文件')
        strength=number('strength',1,-3,3)
        combos=[{'label':str(c.get('path','')),'loras':[dict(source(c),weight=strength)]} for c in choices]
    elif mode=='weights':
        a,b=source(body.get('a')),source(body.get('b'))
        if a['path']==b['path']:raise ValueError('A和B须为两个不同的LoRA文件')
        def weights(key):
            vals=body.get(key,[])
            if not isinstance(vals,list) or not 1<=len(vals)<=20:raise ValueError('每组需要1至20个权重')
            vals=[float(x) for x in vals]
            if any(not math.isfinite(x) or abs(x)>3 for x in vals):raise ValueError('权重范围为-3至3')
            return list(dict.fromkeys(vals))
        wa,wb=weights('weights_a'),weights('weights_b')
        combos=[{'label':'A %g × B %g'%(x,y),'loras':[dict(a,weight=x),dict(b,weight=y)]} for x,y in itertools.product(wa,wb)]
        if body.get('controls'):
            combos += [{'label':'A only %g'%x,'loras':[dict(a,weight=x)]} for x in wa]
            combos += [{'label':'B only %g'%y,'loras':[dict(b,weight=y)]} for y in wb]
    else:raise ValueError('比较类型无效')
    if body.get('base'):combos.insert(0,{'label':'Base / 不加载LoRA','loras':[]})
    count=len(combos)*len(prompts)*len(seeds)
    if count>5000:raise ValueError('本次比较超过5000格，请缩小矩阵')
    cells=[dict(id='c%05d'%i,combo=combo,prompt=prompt,seed=seed,status='pending') for i,(combo,prompt,seed) in enumerate(itertools.product(combos,prompts,seeds),1)]
    return {'schema_version':1,'backend_id':backend.descriptor['id'],'mode':mode,'settings':settings,
            'addr':str(body.get('addr','http://127.0.0.1:8188')).strip(),'cells':cells,'count':count}
