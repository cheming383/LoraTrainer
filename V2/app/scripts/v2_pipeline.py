"""Goal-aware automatic workflow, using the same caption/export/training services."""
import copy
import sys
from pathlib import Path
import caption_pipeline as cp
import dataset_store as ds
import project_store as projects
import group_export
import goal_policy
from backend_registry import REGISTRY


def stages(goal):
    return ['CPU人脸体检、选keep' if goal=='person' else 'CPU整图体检、选keep','追加复制原片',
            '身体/脸部截图' if goal=='person' else '整图保留（不裁脸、不转正）','按组打标','自动全文写入（未经人工审查）','按本页参数训练']


def execute(host,job):
    root=host._job_dataset(job);spec=job['pipeline_spec'];source=Path(job['source']);script=Path(host.APP_ROOT)/'scripts'
    base=root/'.project/jobs'/job['id'];base.mkdir(parents=True,exist_ok=True)
    if projects.asset_paths(root) or cp.images(root/'待截图'):raise ValueError('自动流程仅用于空工作集；中断成果保留，请用各页面接续，避免覆盖')
    def stage(name,program,args,kind=None):
        if host.job_stop_requested(job):return 'stopped'
        job['stage']=name;host._save_queue()
        python=host._compute_python(kind) if kind else sys.executable
        proc,pump,log=host._spawn(job,[python,str(script/program)]+args,[name])
        job['proc']=proc
        return host._wait_proc(job,proc,pump,log)
    goal=spec['project']['goal'];report_dir=base/'qc'
    general=goal!='person'
    result=stage(stages(goal)[0],'general_media.py' if general else 'photo_qc.py',
                 ['--src',str(source),'--out','auto','--report-dir',str(report_dir)]+(['--qc','--no-rotate'] if general else []),None if general else 'qc')
    if result!='done':return result
    report=cp.read_json(report_dir/'auto_photo_report.json');selected=[]
    for item in report['items']:
        if item.get('verdict')!='keep':continue
        name=item['file']
        if Path(name).name!=name or '\\' in name:raise ValueError('体检源文件名无效')
        selected.append(source/name)
    if not selected:raise ValueError('没有keep图片，流程停止；可在选片页面人工审查并接续')
    if host.job_stop_requested(job):return 'stopped'
    ds.import_originals(root,selected)
    result=stage(stages(goal)[2],'general_media.py' if general else 'auto_crop.py',
                 ['--dataset',str(root),'--stem','pipeline'] if general else
                 ['--src',str(root/'待截图'),'--out',str(root),'--stem','pipeline','--area','1048576','--orientation','person'],None if general else 'crop')
    if result!='done':return result
    current=projects.read(root);before={g['id']:g for g in spec['project']['groups']}
    if any(next((g for g in current['groups'] if g['id']==ident),None)!=old for ident,old in before.items()):raise ValueError('自动流程期间分组被修改，保留成果，请人工接续')
    doc=copy.deepcopy(spec['project']);doc['memberships']={}
    rows=[]
    for image in projects.asset_paths(root):
        rel=image.relative_to(root).as_posix();gid=spec['face_group'] if goal=='person' and 'face' in image.parent.name.lower() else spec['group']
        group=before[gid];doc['memberships'][rel]=gid
        rows.append({'source':rel,'group_id':gid,'trigger':group['trigger'],'face':goal=='person' and 'face' in image.parent.name.lower(),
                     'prompts':goal_policy.prompts(group,spec['default_prompt']),'image_sha256':ds.digest(image),
                     'annotation_sha256':cp.file_hash(image.with_suffix('.vlm.json'))})
    if not rows:raise ValueError('没有生成可打标成品')
    projects.save(root,doc,cp.digest(current))
    manifest=base/'caption_plan.json';ds.atomic_json(manifest,{'assets':rows,'job_id':job['id'],'redo':False,'model':spec['caption_model'],'precision':'nf4',**spec.get('caption_options', {'max_side':1024})})
    result=stage('按组打标','group_caption.py',['--dataset',str(root),'--manifest',str(manifest)],'caption')
    if result!='done':return result
    if host.job_stop_requested(job):return 'stopped'
    plan=group_export.preview(root)
    group_export.export(root,'all','all',plan['token'],{r['id']:r['caption'] for r in plan['rows']})
    job['stage']='训练（自动标注未经人工审查）';job['v2_assets']=group_export.training_assets(root,doc);job['v2_project']=doc
    job['repeats']={'g_'+a['group_id']:a['repeat'] for a in job['v2_assets']};host._save_queue()
    job['kind']='train'
    try:
        result=REGISTRY.get(job['backend_id']).execute(job,host)
        if result=='done':host._rename_samples(job)
        return result
    finally:job['kind']='v2_pipeline'
