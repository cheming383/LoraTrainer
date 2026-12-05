"""ComfyUI inference adapter; persist each completed/failed cell and retry failures only."""
import argparse
import sys
import html
import json
import time
from pathlib import Path

# Embedded Windows Python runs with safe_path enabled.
if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))

import caption_pipeline as cp
import dataset_store as ds
import data_policy as policy
from comparison_plan import source_path
from comfyui_test import api, generate, validate_addr
from backend_registry import REGISTRY


def graph(settings,cell,remote,base=False):
    g={'1':{'class_type':'UNETLoader','inputs':{'unet_name':settings['unet'],'weight_dtype':'default'}},
       '2':{'class_type':'CLIPLoader','inputs':{'clip_name':settings['clip'],'type':'lumina2','device':'default'}},
       '3':{'class_type':'VAELoader','inputs':{'vae_name':settings['vae']}},
       '5':{'class_type':'CLIPTextEncode','inputs':{'clip':['2',0],'text':cell['prompt']}},
       '6':{'class_type':'CLIPTextEncode','inputs':{'clip':['2',0],'text':settings['negative']}},
       '7':{'class_type':'EmptySD3LatentImage','inputs':{'width':settings['width'],'height':settings['height'],'batch_size':1}},
       '8':{'class_type':'ModelSamplingAuraFlow','inputs':{'model':['1',0],'shift':6.0 if base else 3.0}},
       '9':{'class_type':'KSampler','inputs':{'model':['8',0],'positive':['5',0],'negative':['6',0],'latent_image':['7',0],
             'seed':cell['seed'],'steps':settings['steps'],'cfg':settings['cfg'],'sampler_name':'res_multistep','scheduler':'simple','denoise':1.0}},
       '10':{'class_type':'VAEDecode','inputs':{'samples':['9',0],'vae':['3',0]}},
       '11':{'class_type':'SaveImage','inputs':{'images':['10',0],'filename_prefix':'LoraTrainerV2/'+cell['id']}}}
    current=['1',0]
    for i,src in enumerate(cell['combo']['loras'],20):
        if src['weight']==0:continue
        node=str(i);g[node]={'class_type':'LoraLoaderModelOnly','inputs':{'model':current,'lora_name':remote[src['path']],'strength_model':src['weight']}};current=[node,0]
    g['8']['inputs']['model']=current
    return g


def resolve_name(source,names):
    if source.get('remote_name'):
        if source['remote_name'] not in names:raise ValueError('ComfyUI未找到指定LoRA：'+source['remote_name'])
        return source['remote_name']
    norm=lambda s:str(s).replace('\\','/')
    exact=[n for n in names if norm(n)==norm(source['path'])]
    matches=exact or [n for n in names if norm(n).split('/')[-1]==Path(source['path']).name]
    if len(matches)!=1:raise ValueError('ComfyUI LoRA映射缺失或同名歧义：'+source['path']+'。请在ComfyUI配置workspace搜索路径，或指定准确remote_name；不会自动复制权重。')
    return matches[0]


def validate_weights(file):
    """Read only the safetensors header; malformed inputs fail before GPU submission."""
    with Path(file).open('rb') as stream:
        size=int.from_bytes(stream.read(8),'little')
        if not 2<=size<=16*1024*1024 or size+8>Path(file).stat().st_size:raise ValueError('safetensors头部无效：'+str(file))
        header=json.loads(stream.read(size))
    tensors=[v for k,v in header.items() if k!='__metadata__']
    if not tensors or any(not isinstance(v,dict) or not isinstance(v.get('data_offsets'),list) for v in tensors):raise ValueError('文件不包含safetensors张量：'+str(file))
    return header.get('__metadata__',{})


def report(out,plan):
    columns=list(dict.fromkeys(c['combo']['label'] for c in plan['cells']))
    rows=list(dict.fromkeys((c['prompt'],c['seed']) for c in plan['cells']))
    lookup={(c['combo']['label'],c['prompt'],c['seed']):c for c in plan['cells']}
    content=[]
    for prompt,seed in rows:
        cells=[]
        for label in columns:
            c=lookup[(label,prompt,seed)];rel=c['id']+'/image.png'
            im='<a href="'+rel+'"><img width="180" loading="lazy" src="'+rel+'"></a>' if c['status']=='done' else html.escape(c.get('error',c['status']))
            controls='<details><summary>人工目标评估</summary><select data-rating="'+c['id']+'"><option value="">尚未评估</option><option>符合目标</option><option>部分符合</option><option>不符合</option></select><textarea data-note="'+c['id']+'" placeholder="人物/动作/饰品贴合/风格等具体观察"></textarea></details>'
            cells.append('<td>'+im+'<p>'+c['id']+' · '+html.escape(c['status'])+'</p>'+controls+'</td>')
        content.append('<tr><th>'+html.escape(prompt)+'<br>seed '+str(seed)+'</th>'+''.join(cells)+'</tr>')
    script="""<script>
const own=decodeURIComponent(location.pathname).split('/artifacts/')[1]?.split('/')[0];
fetch('review.json').then(r=>r.ok?r.json():{}).then(d=>{for(const [id,v] of Object.entries(d)){let s=document.querySelector('[data-rating="'+id+'"]'),n=document.querySelector('[data-note="'+id+'"]');if(s)s.value=v.rating;if(n)n.value=v.note;}}).catch(()=>{});
async function save(){let reviews={};document.querySelectorAll('[data-rating]').forEach(s=>reviews[s.dataset.rating]={rating:s.value,note:document.querySelector('[data-note="'+s.dataset.rating+'"]').value});try{let r=await fetch('/api/v2/evaluation-review',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({dataset:own,id:location.pathname.split('/').slice(-2)[0],reviews})});let d=await r.json();document.getElementById('msg').textContent=d.error||'人工评估已保存';}catch(e){document.getElementById('msg').textContent=e.message;}}
</script>"""
    cp.atomic_text(out/'index.html','<!doctype html><meta charset="utf-8"><title>LoRA比较矩阵</title><style>body{background:#f4f6f2;color:#26332f;font:14px sans-serif}table{border-collapse:collapse}th,td{min-width:200px;max-width:280px;border:1px solid #dce4df;padding:12px;vertical-align:top}th{background:#e3eee5;position:sticky;top:0}td p{font-size:12px}img{max-width:100%;height:240px;object-fit:contain}textarea{display:block;width:95%;height:80px;margin-top:8px}</style><h1>LoRA比较矩阵</h1><p>列为检查点或权重配置，行为固定提示词与种子。<a href="manifest.json">完整参数、来源摘要及实际映射</a>。失败格从公共队列重试。</p><button onclick="save()">保存全部人工评估</button><span id="msg">通过运行中的训练台打开才能保存，离线HTML仍可查看比较图。</span><div style="overflow:auto"><table><tr><th>提示词 / 种子</th>'+''.join('<th>'+html.escape(x)+'</th>' for x in columns)+'</tr>'+''.join(content)+'</table></div>'+script)


def run(workspace,out,api_fn=api,generate_fn=generate,registry=REGISTRY):
    root=Path(workspace).resolve();out=Path(out).resolve();plan=cp.read_json(out/'manifest.json');addr=validate_addr(plan['addr'])
    # Verify immutable source hashes before any request. Existing successful cells are retained.
    sources={s['path']:s for c in plan['cells'] for s in c['combo']['loras']}
    for rel,src in sources.items():
        file=source_path(root, rel, src.get('external') is True)
        if ds.digest(file)!=src['sha256']:raise ValueError('比较源权重已改变或不可用：'+rel)
        src['safetensors_metadata']=validate_weights(file)
    info=api_fn(addr,'/object_info/LoraLoaderModelOnly') if sources else {}
    names=info.get('LoraLoaderModelOnly',{}).get('input',{}).get('required',{}).get('lora_name',[[]])[0]
    remote={rel:resolve_name(src,names) for rel,src in sources.items()}
    adapter=registry.get(plan['backend_id']);failures=0
    plan['remote_mapping']=remote
    for c in plan['cells']:
        if c['status']=='done' and (out/c['id']/'image.png').is_file():continue
        c.update(status='running',started=time.strftime('%Y-%m-%d %H:%M:%S'));ds.atomic_json(out/'manifest.json',plan)
        try:
            cell_out=out/c['id'];cell_out.mkdir(exist_ok=True)
            workflow=adapter.inference_graph(plan['settings'],c,remote)
            ds.atomic_json(cell_out/'workflow.json',workflow)
            def submitted(prompt_id):
                c['prompt_id']=prompt_id;ds.atomic_json(out/'manifest.json',plan)
            image,prompt_id=generate_fn(addr,workflow,cell_out,submitted=submitted)
            c.update(status='done',prompt_id=prompt_id,image_sha256=ds.digest(Path(image)));c.pop('error',None)
        except Exception as exc:c.update(status='failed',error=str(exc));failures+=1
        c['finished']=time.strftime('%Y-%m-%d %H:%M:%S');ds.atomic_json(out/'manifest.json',plan);report(out,plan)
        print(c['id']+' '+c['status'],flush=True)
    return 1 if failures else 0

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--workspace',required=True);p.add_argument('--out',required=True);a=p.parse_args()
    policy.guard_environment_write(Path(a.out)/'manifest.json')
    raise SystemExit(run(a.workspace,a.out))
