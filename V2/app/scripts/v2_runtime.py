"""Queue worker dispatch. The queue does not know model-specific configuration."""
import sys
from pathlib import Path
import dataset_store as ds
import caption_pipeline as cp
import data_policy as policy


def execute(host,job):
    root=host._job_dataset(job);kind=job['kind'];script=Path(host.APP_ROOT)/'scripts'
    base=root/'.project/jobs'/job['id'];policy.assert_writable(root,base);base.mkdir(parents=True,exist_ok=True)
    if kind=='group_caption':
        manifest=base/'caption_plan.json';ds.atomic_json(manifest,dict(job['caption_plan'],job_id=job['id']))
        argv=[host._compute_python('caption'),str(script/'group_caption.py'),'--dataset',str(root),'--manifest',str(manifest)]
    elif kind=='whole_crop':
        argv=[sys.executable,str(script/'general_media.py'),'--dataset',str(root),'--stem',job['stem']]
    elif kind=='comparison':
        output=root/job['comparison_rel'];policy.assert_writable(root,output);output.mkdir(parents=True,exist_ok=True)
        manifest=output/'manifest.json'
        if not manifest.exists():ds.atomic_json(manifest,job['comparison_plan'])
        else:
            old=cp.read_json(manifest)
            # Only the statuses/images may differ on a retry, not the frozen plan.
            if old.get('settings')!=job['comparison_plan']['settings'] or old.get('backend_id')!=job['comparison_plan']['backend_id']:raise ValueError('比较清单与任务快照不一致')
        argv=[sys.executable,str(script/'comparison_runner.py'),'--workspace',job['_workspace'],'--out',str(output)]
    else:raise ValueError('未注册V2任务：'+kind)
    proc,pump,log=host._spawn(job,argv,['V2 '+kind+'，任务绑定：'+str(root)])
    job['proc']=proc
    return host._wait_proc(job,proc,pump,log)
