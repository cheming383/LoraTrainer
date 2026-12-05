"""Versioned portable goals, groups and per-asset membership. No model dependencies."""
import copy
import json
import re
from pathlib import Path
import caption_pipeline as cp
import dataset_store as ds
import data_policy as policy

PREFIXES={'person':'charDataset','action':'actionDataset','clothing':'outfitDataset','object':'objectDataset','style':'styleDataset','custom':'customDataset'}
LABELS={'person':'人物 / 角色','action':'动作 / 姿态','clothing':'服装','object':'饰品 / 物品','style':'风格','custom':'自定义 / 多概念'}
RESERVED={'待截图','originals','training','output','resources','app','dev','workspace'}


def recognized(path):
    p=Path(path)
    return p.is_dir() and not p.is_symlink() and (p.name.startswith('dataset') or any(p.name.startswith(x) for x in PREFIXES.values()) or (p/'.project/dataset.json').is_file())


def goal_of(root):
    """Workspace discovery must not hash images or scan all captions in every dataset."""
    path=Path(root)/'.project/project.json';policy.no_links(root,path)
    if path.is_file():return cp.read_json(path).get('goal','custom')
    return next((k for k,v in PREFIXES.items() if Path(root).name.startswith(v)),'person')


def asset_paths(root):
    root=Path(root).resolve(); result=[]
    for folder in sorted(root.iterdir()):
        if not folder.is_dir() or folder.name.startswith(('.', '_')) or folder.name in RESERVED or folder.is_symlink():continue
        for img in cp.images(folder):
            policy.no_links(root,img)
            if not ds.within(root,img):raise ValueError('成品路径越界')
            result.append(img)
    return result


def trigger_of(img):
    txt=img.with_suffix('.txt')
    if txt.is_file():
        text=txt.read_text(encoding='utf-8-sig').strip()
        return re.split(r'[\s,，]',text,1)[0] if text else ''
    jp=img.with_suffix('.vlm.json')
    if jp.is_file():
        doc=cp.read_json(jp,{})
        return str(doc.get('_meta',{}).get('trigger') or '')
    return ''


def read(root):
    root=Path(root).resolve();path=root/'.project/project.json'
    policy.no_links(root,path)
    if path.is_file():
        doc=cp.read_json(path)
        if not isinstance(doc,dict) or doc.get('schema_version')!=1:raise ValueError('工作集配置版本不支持或损坏')
        doc=copy.deepcopy(doc)
    else:
        goal=next((k for k,v in PREFIXES.items() if root.name.startswith(v)),'person')
        doc={'schema_version':1,'goal':goal,'backend_id':'','groups':[],'memberships':{},'legacy':True}
    imgs=asset_paths(root)
    groups=doc.setdefault('groups',[]);members=doc.setdefault('memberships',{})
    # Infer legacy groups without writing or changing any original caption.
    for folder in sorted({i.parent for i in imgs}):
        rows=[i for i in imgs if i.parent==folder]
        trigs={trigger_of(i) for i in rows}-{''}
        gid='legacy_'+cp.digest(folder.name)[:12]
        if not any(g['id']==gid for g in groups) and any(i.relative_to(root).as_posix() not in members for i in rows):
            groups.append({'id':gid,'name':folder.name,'trigger':next(iter(trigs)) if len(trigs)==1 else '',
                           'repeat':1,'use':'train','prompt':'','extra':'','bind': 'on' if doc['goal']=='person' else 'off','lang':'cn',
                           'legacy_folder':folder.name,'needs_trigger_review':len(trigs)>1})
        for img in rows:members.setdefault(img.relative_to(root).as_posix(),gid)
    if not groups:groups.append({'id':'g1','name':'主要训练组','trigger':'','repeat':1,'use':'train','prompt':'','extra':'','bind':'on' if doc['goal']=='person' else 'off','lang':'cn'})
    return doc


def validate(root,doc):
    if not isinstance(doc,dict) or doc.get('schema_version')!=1 or doc.get('goal') not in PREFIXES:raise ValueError('工作集类型或版本无效')
    if not isinstance(doc.get('backend_id',''),str):raise ValueError('模型后端标识无效')
    groups=doc.get('groups');members=doc.get('memberships')
    if not isinstance(groups,list) or not groups or not isinstance(members,dict):raise ValueError('至少需要一个训练分组')
    ids=set()
    for g in groups:
        if not isinstance(g,dict) or not re.fullmatch(r'[A-Za-z0-9_-]+',str(g.get('id',''))) or g['id'] in ids:raise ValueError('分组ID重复或无效')
        ids.add(g['id'])
        if not str(g.get('name','')).strip() or g.get('use') not in ('train','holdout'):raise ValueError('组名或用途无效')
        if isinstance(g.get('repeat'),bool) or not isinstance(g.get('repeat'),int) or g['repeat']<1:raise ValueError('重复次数须为正整数')
        trig=g.get('trigger','')
        if not isinstance(trig,str) or any(x in trig for x in '\r\n,，'):raise ValueError('触发词不能含逗号或换行')
        for key in ('prompt','extra'):
            if not isinstance(g.get(key,''),str):raise ValueError('组提示词须为文本')
        if g.get('lang','cn') not in ('cn','en') or g.get('bind','off') not in ('on','off'):raise ValueError('语言或服装绑定无效')
    existing={i.relative_to(root).as_posix() for i in asset_paths(root)}
    for rel,meta in doc.get('assets_meta',{}).items():
        policy.assert_writable(root,Path(root)/rel)
        if rel not in members or not isinstance(meta,dict):raise ValueError('素材来源记录无效')
        if not isinstance(meta.get('family',''),str) or len(meta.get('family',''))>200:raise ValueError('参考族标记无效')
    for rel,gid in members.items():
        if gid not in ids:raise ValueError('图片所属组不存在，请先重分配：'+str(rel))
        if rel not in existing:
            # Keep deleted asset membership only as a tombstone; reject path escape.
            policy.assert_writable(root,Path(root)/rel)
            if len(Path(rel).parts)!=2 or Path(rel).suffix.lower() not in cp.IMAGE_EXTS:raise ValueError('成品引用无效')
    return doc


def save(root,doc,expected):
    root=Path(root).resolve()
    with cp.folder_lock(root):
        before=read(root)
        if cp.digest(before)!=expected:raise ValueError('工作集分组已变化，请重新加载后保存')
        validate(root,doc)
        out=copy.deepcopy(doc);out['legacy']=False
        for group in out['groups']:
            group['trigger']=group['trigger'].strip();group['name']=group['name'].strip()
        target=root/'.project/project.json';policy.assert_writable(root,target)
        ds.atomic_json(target,out)
    return read(root)


def create(workspace,goal,name):
    if goal not in PREFIXES:raise ValueError('工作集类型无效')
    if not name.startswith(PREFIXES[goal]) or name==PREFIXES[goal] or name.endswith(('.', ' ')) or re.search(r'[<>:"/\\|?*\x00-\x1f]',name):raise ValueError('名称必须以'+PREFIXES[goal]+'开头且符合Windows目录规则')
    root=Path(workspace).resolve();policy.assert_not_source(root)
    if any(p.name.casefold()==name.casefold() for p in root.iterdir()):raise ValueError('已有同名工作集，不能覆盖')
    target=ds.dataset_path(root,name);policy.no_links(root,target);target.mkdir()
    ds.metadata(target);(target/'待截图').mkdir()
    doc=read(target);doc.update(goal=goal,legacy=False)
    doc['groups'][0]['bind']='on' if goal=='person' else 'off'
    ds.atomic_json(target/'.project/project.json',doc)
    return target


def public(root):
    root=Path(root).resolve();doc=read(root);rows=[]
    for image in asset_paths(root):
        rel=image.relative_to(root).as_posix();jp=image.with_suffix('.vlm.json')
        stat=image.stat()
        rows.append({'id':rel,'path':str(image),'group_id':doc['memberships'].get(rel),'annotation':cp.read_json(jp,{}) if jp.exists() else {},
                     'text':image.with_suffix('.txt').read_text(encoding='utf-8-sig') if image.with_suffix('.txt').exists() else '',
                     'confirmed':bool(cp.read_json(image.parent/'_caption_confirm.json',{}).get(image.name)),
                     'image_version':str(stat.st_mtime_ns)+'-'+str(stat.st_size)})
    return {'name':root.name,'project':doc,'token':cp.digest(doc),'assets':rows}


def family_warnings(doc):
    uses={g['id']:g['use'] for g in doc['groups']};families={}
    for rel,meta in doc.get('assets_meta',{}).items():
        family=meta.get('family','').strip()
        if family:families.setdefault(family,set()).add(uses.get(doc['memberships'].get(rel)))
    return ['参考族“'+name+'”同时分在训练与留出组；近重复图会使留出评估偏高，建议整族分配。' for name,values in families.items() if 'train' in values and 'holdout' in values]
