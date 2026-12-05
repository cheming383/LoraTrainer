"""Backend capabilities and configuration translation. No torch, network or UI imports."""
import copy
import json
from pathlib import Path
import checkpoint_store

class Registry:
    def __init__(self):self.adapters={}
    def register(self,adapter):
        ident=adapter.descriptor['id']
        if ident in self.adapters:raise ValueError('后端重复：'+ident)
        self.adapters[ident]=adapter
    def get(self,ident):
        if ident not in self.adapters:raise ValueError('不支持的模型后端：'+ident)
        return self.adapters[ident]
    def describe(self):return [copy.deepcopy(a.descriptor) for a in self.adapters.values()]

class ToolkitBackend:
    def __init__(self,ident,name,model,adapter=None,experimental=False):
        self.model=model;self.assistant=adapter
        self.descriptor={'id':ident,'name':name,'engine':'ai-toolkit','trainable':True,'experimental':experimental,
                         'resolution_multiple':16,'sample_steps':30 if experimental else 8,'cfg':4 if experimental else 1,
                         'status':'实验适配，需目标GPU验证' if experimental else '已接入；V2目标GPU回归待测',
                         'resources':['models/'+model]+(['models/adapter/'+adapter] if adapter else [])+['ai-toolkit/run.py']}
    def paths(self,resources):return [Path(resources)/s for s in self.descriptor['resources']]
    def execute(self,job,host):return host._run_train(job)
    def check(self,resources):
        missing=[str(p) for p in self.paths(resources) if not p.exists()]
        model=Path(resources)/'models'/self.model
        for s in ['model_index.json','scheduler','transformer','text_encoder','tokenizer','vae']:
            if not (model/s).exists():missing.append(str(model/s))
        for component in ('transformer','text_encoder','vae'):
            folder=model/component
            indexes=list(folder.glob('*.index.json'))
            if indexes:
                try:
                    parts=set(json.loads(indexes[0].read_text(encoding='utf-8'))['weight_map'].values())
                    if not parts:raise ValueError('empty weight map')
                    for name in parts:
                        if Path(name).name!=name or not (folder/name).is_file() or not (folder/name).stat().st_size:missing.append(str(folder/name))
                except (ValueError,KeyError,TypeError):missing.append(str(indexes[0])+'（索引无效）')
            elif not any(p.is_file() and p.stat().st_size for pattern in ('*.safetensors','*.bin') for p in folder.glob(pattern)):
                missing.append(str(folder)+'（缺少权重）')
        return {'ok':not missing,'missing':missing,'note':'只检查文件结构，非GPU或权重内容验证'}
    def model_config(self,resources):
        cfg={'name_or_path':str(Path(resources)/'models'/self.model),'arch':'zimage','quantize':True,'low_vram':False}
        if self.assistant:cfg['assistant_lora_path']=str(Path(resources)/'models/adapter'/self.assistant)
        else:cfg.update(low_vram=True,quantize_te=True)
        return cfg
    def configure(self,base,job,resources):
        cfg=copy.deepcopy(base);p=cfg['config']['process'][0];p['model']=self.model_config(resources)
        p['sample'].update(sample_steps=self.descriptor['sample_steps'],guidance_scale=self.descriptor['cfg'])
        if self.descriptor['experimental']:p['train']['timestep_type']='weighted'
        return cfg
    def inference_graph(self,settings,cell,remote):
        from comparison_runner import graph
        return graph(settings,cell,remote,base=self.descriptor['id']=='zimage_base')
    def fingerprint(self,resources):
        roots=self.paths(resources)+[Path(resources)/'ai-toolkit'/x for x in ('jobs','toolkit','extensions','extensions_built_in')]
        return checkpoint_store.tree_digest(roots)
    def revision(self,resources):
        """Fast enqueue inventory; the runner still hashes complete contents before training."""
        import caption_pipeline as cp
        root=Path(resources);rows=[]
        for base in self.paths(root)+[root/'ai-toolkit'/x for x in ('jobs','toolkit','extensions','extensions_built_in')]:
            files=[base] if base.is_file() else sorted(p for p in base.rglob('*') if p.is_file() and '__pycache__' not in p.parts)
            for file in files:
                stat=file.stat();rows.append([file.relative_to(root).as_posix(),stat.st_size,cp.file_hash(file) if file.suffix in ('.py','.json','.yaml','.yml') else None])
        return cp.digest(rows)

class Candidate:
    descriptor={'id':'qwen_image_21','name':'Qwen Image 2.1','engine':'unconfigured','trainable':False,'experimental':True,'status':'候选：尚未验证此训练引擎版本与16GB环境','resources':[]}
    def check(self,resources):return {'ok':False,'missing':[],'note':self.descriptor['status']}

REGISTRY=Registry()
REGISTRY.register(ToolkitBackend('zimage_turbo','Z-Image Turbo','Z-Image-Turbo','zimage_turbo_training_adapter_v2.safetensors'))
REGISTRY.register(ToolkitBackend('zimage_base','Z-Image Base','Z-Image',experimental=True))
REGISTRY.register(Candidate())
