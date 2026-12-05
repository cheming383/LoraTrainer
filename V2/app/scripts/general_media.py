"""CPU-only inspection and whole-image derivative creation; no face assumptions."""
import argparse
import sys
import json
from pathlib import Path

# Embedded Windows Python runs with safe_path enabled.
if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from PIL import Image, ImageOps, ImageFilter, ImageStat
import caption_pipeline as cp
import dataset_store as ds
import data_policy as policy


def inspect(source, report_dir, name, limit=0):
    source, out = Path(source).resolve(), Path(report_dir).resolve()
    if ds.within(source, out):raise ValueError('源目录永久只读')
    policy.guard_environment_write(out / 'report.json')
    out.mkdir(parents=True, exist_ok=True)
    files = cp.images(source)
    if limit: files = files[:limit]
    items = []
    with (out / (name + '_photo_progress.jsonl')).open('x', encoding='utf-8') as stream:
        stream.write(json.dumps({'type':'start','total':len(files),'src':str(source)})+'\n');stream.flush()
        for i, image in enumerate(files, 1):
            rec={'file':image.name,'status':'ok','flags':[],'rot_applied_ccw':0}
            try:
                with Image.open(image) as im:
                    im=ImageOps.exif_transpose(im).convert('RGB');rec['src_size']=list(im.size)
                    gray=im.convert('L');gray.thumbnail((1024,1024))
                    edge=gray.filter(ImageFilter.FIND_EDGES)
                    if gray.width>4 and gray.height>4:edge=edge.crop((2,2,gray.width-2,gray.height-2))
                    # Deliberately distinct from the facial Laplacian score.
                    rec['blur']=round(ImageStat.Stat(edge).var[0],1)
                    mean=ImageStat.Stat(gray).mean[0];rec['brightness']=[round(mean,1),round(ImageStat.Stat(gray).stddev[0],1)]
                    if rec['blur']<40:rec['flags'].append('整图边缘较少/可能模糊，人工复核')
                    if mean<35 or mean>215:rec['flags'].append('曝光需复核')
                    rec['verdict']='review' if rec['flags'] else 'keep'
            except Exception as exc:rec.update(status='read-fail',verdict='drop',error=str(exc))
            items.append(rec);stream.write(json.dumps({'type':'item','item':rec},ensure_ascii=False)+'\n');stream.flush()
            print('[%d/%d] %s -> %s'%(i,len(files),image.name,rec['verdict']),flush=True)
    ds.atomic_json(out/(name+'_photo_report.json'),{'src':str(source),'items':items,'summary':{k:sum(r.get('verdict')==k for r in items) for k in ('keep','review','drop')},'mode':'general','blur_method':'Pillow FIND_EDGES variance, 1024 thumbnail; not facial Laplacian'})


def whole(dataset, stem):
    root=Path(dataset).resolve();source=root/'待截图';folder=root/('10_'+stem)
    if not stem or Path(stem).name!=stem or any(c in stem for c in '/\\:*?"<>|'):raise ValueError('目录前缀无效')
    policy.assert_writable(root,folder);folder.mkdir(exist_ok=True)
    report_file=root/'_crop_report.json';report=cp.read_json(report_file,{'items':[]})
    if report.get('stem',stem)!=stem:raise ValueError('请沿用已有截图目录前缀')
    report.update(stem=stem,src_rel='待截图',mode='whole')
    previous={r['file']:r for r in report['items']};deleted=cp.read_json(root/'.project/deleted_images.json',{})
    for image in cp.images(source):
        dest=folder/(image.stem+'_crop.jpg');rel=dest.relative_to(root).as_posix()
        # Never recreate a deleted derivative or overwrite a manual crop.
        if previous.get(image.name,{}).get('status')=='ok' or dest.exists() or rel in deleted:continue
        with Image.open(image) as raw:
            im=ImageOps.exif_transpose(raw).convert('RGB')
            with dest.open('xb') as out:im.save(out,'JPEG',quality=95)
        report['items']=[r for r in report['items'] if r.get('file')!=image.name]
        report['items'].append({'file':image.name,'stem':image.stem,'status':'ok','body_size':list(im.size),
                                'rot_applied_ccw':0,'orientation':'original','mode':'whole'})
        ds.atomic_json(report_file,report)
        print(image.name+' -> '+rel,flush=True)
    ds.atomic_json(report_file,report)


def main():
    p=argparse.ArgumentParser();p.add_argument('--qc',action='store_true');p.add_argument('--src');p.add_argument('--out');p.add_argument('--report-dir');p.add_argument('--limit',type=int,default=0);p.add_argument('--ref');p.add_argument('--no-rotate',action='store_true');p.add_argument('--dataset');p.add_argument('--stem')
    a=p.parse_args()
    if a.qc:inspect(a.src,a.report_dir,a.out,a.limit)
    else:whole(a.dataset,a.stem)

if __name__=='__main__':main()
