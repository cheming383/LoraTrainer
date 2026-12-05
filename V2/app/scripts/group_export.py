"""Reviewed per-group caption export with stale-preview checks and rollback."""
import copy
import re
from pathlib import Path
import caption_pipeline as cp
import project_store as projects
import dataset_store as store
import data_policy as policy


def preview(root,group='all',folder='all',source_mode='annotation'):
    if source_mode not in ('annotation','text'):raise ValueError('预览来源无效')
    root=Path(root).resolve();doc=projects.read(root);groups={g['id']:g for g in doc['groups']};rows=[];errors=[];state=[]
    for img in projects.asset_paths(root):
        rel=img.relative_to(root).as_posix();g=groups.get(doc['memberships'].get(rel))
        if not g or group!='all' and group!=g['id'] or folder!='all' and folder!=img.parent.name:continue
        paths=[img,img.with_suffix('.vlm.json'),img.with_suffix('.txt'),img.parent/'_caption_exports.json']
        fingerprints=[cp.file_hash(p) for p in paths];state.append([rel,fingerprints])
        try:
            trigger=g['trigger'].strip()
            if not trigger:raise ValueError('请为所属组填写触发词')
            old=img.with_suffix('.txt').read_text(encoding='utf-8-sig').strip() if img.with_suffix('.txt').exists() else ''
            jp=img.with_suffix('.vlm.json')
            annotation = None
            warnings = []
            if jp.is_file() and source_mode == 'annotation':
                annotation = cp.read_json(jp)
                if isinstance(annotation, dict):
                    metadata = annotation.get('_meta')
                    if isinstance(metadata, dict) and isinstance(metadata.get('review_warnings'), list):
                        warnings = [item['field'] for item in metadata['review_warnings']
                                    if isinstance(item, dict) and item.get('field') in cp.FIELDS]
            source=cp.digest([g,fingerprints[0],fingerprints[1]])
            records=cp.read_json(img.parent/'_caption_exports.json',{})
            saved=records.get(img.name,{})
            if saved.get('v2_source')==source:caption=saved['caption']
            elif jp.is_file() and source_mode=='annotation':
                caption,_=cp.compose(annotation,trigger,g.get('lang','cn'),g.get('bind','off'))
                if g.get('extra','').strip():caption=trigger+' '+g['extra'].strip()+' '+caption[len(trigger):].lstrip(' ,，')
            elif old:
                # Keep manual legacy captions; change only an exact known old trigger prefix.
                known=projects.trigger_of(img)
                if known and re.match('^'+re.escape(known)+r'(?=$|[\s,，])',old):
                    tail=old[len(known):].lstrip(' ,，');extra=g.get('extra','').strip()
                    if extra and (tail==extra or tail.startswith(extra+' ')):extra=''
                    caption=' '.join(x for x in (trigger,extra,tail) if x)
                else:caption=old
            elif jp.is_file():
                caption,_=cp.compose(cp.read_json(jp),trigger,g.get('lang','cn'),g.get('bind','off'))
                if g.get('extra','').strip():caption=trigger+' '+g['extra'].strip()+' '+caption[len(trigger):].lstrip(' ,，')
            else:raise ValueError('没有txt或可读标注，请先打标/人工编辑')
            rows.append({'id':rel,'image':str(img),'group_id':g['id'],'group':g['name'],'trigger':trigger,'use':g['use'],'old':old,'caption':caption,'source':source,'review_warnings':warnings})
        except (ValueError,TypeError,KeyError) as exc:errors.append(rel+'：'+str(exc))
    return {'rows':rows,'errors':errors,'group':group,'folder':folder,'source':source_mode,'token':cp.digest([doc,group,folder,source_mode,state])}


def export(root,group,folder,token,edits,source_mode='annotation'):
    root=Path(root).resolve()
    with cp.folder_lock(root):
        plan=preview(root,group,folder,source_mode)
        if plan['errors']:raise ValueError('; '.join(plan['errors']))
        if token!=plan['token']:raise ValueError('图片、分组或标注已变化，请重新预览')
        if set(edits)!=set(r['id'] for r in plan['rows']):raise ValueError('提交的图片范围不完整')
        outputs={};records={}
        for row in plan['rows']:
            text=edits[row['id']]
            if not isinstance(text,str) or not text.strip() or not re.match('^'+re.escape(row['trigger'])+r'(?=$|[\s,，])',text.strip()):raise ValueError('最终文本须以所属组触发词开头：'+row['id'])
            img=root/row['id'];policy.assert_writable(root,img.with_suffix('.txt'))
            outputs[img.with_suffix('.txt')]=text.strip()+'\n'
            rec=records.setdefault(img.parent,copy.deepcopy(cp.read_json(img.parent/'_caption_exports.json',{})))
            rec[img.name]={'v2_source':row['source'],'caption':text.strip()}
        for parent,rec in records.items():outputs[parent/'_caption_exports.json']=__import__('json').dumps(rec,ensure_ascii=False,indent=2)+'\n'
        before={p:p.read_bytes() if p.exists() else None for p in outputs}
        try:
            for p,text in outputs.items():cp.atomic_text(p,text)
        except Exception:
            for p,raw in before.items():
                if raw is None:p.unlink(missing_ok=True)
                else:cp.atomic_text(p,raw.decode('utf-8'))
            raise
    return {'written':len(plan['rows'])}


def training_assets(root,doc):
    """Capture exact captions + hashes at enqueue; later edits cannot change the job."""
    root=Path(root).resolve();gs={g['id']:g for g in doc['groups']};rows=[]
    for image in projects.asset_paths(root):
        rel=image.relative_to(root).as_posix();g=gs.get(doc['memberships'].get(rel))
        if not g:raise ValueError('成品未分组：'+rel)
        if g['use']=='holdout':continue
        text=image.with_suffix('.txt').read_text(encoding='utf-8-sig').strip() if image.with_suffix('.txt').exists() else ''
        if not g['trigger'] or not re.match('^'+re.escape(g['trigger'])+r'(?=$|[\s,，])',text):raise ValueError('请先按组审查写入txt：'+rel)
        rows.append({'source':rel,'group_id':g['id'],'repeat':g['repeat'],'caption':text,'image_sha256':store.digest(image)})
    if not rows:raise ValueError('没有参与训练的图片')
    return rows
