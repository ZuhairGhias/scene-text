"""Prepare reproducible CS521 on-device quality batches and evaluate actual outputs."""
import argparse
import hashlib
import io
import json
import math
from pathlib import Path
import sys
import tarfile

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
CACHE=Path('/mnt/c/Users/zuhai/AppData/Local/Temp/cs521-gpu-full-icdar-v2')
SCENE=Path.home()/'workspaces/cs521-scene-text'
FROZEN=SCENE/'results/icdar2015_validation'
def digest(path):
    with path.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def rows_and_ids(count):
    prep=json.loads((CACHE/'prepared.json').read_text())
    assert prep['manifest_sha256']==digest(FROZEN/'dataset_manifest.json')
    assert prep['cpu_sha256']==digest(SCENE.parent/'cs521-dbnet-cpu-traces/results/cpu_dispatch/stock.vmfb')
    rows=prep['entries']; manifest=json.loads((FROZEN/'dataset_manifest.json').read_text())
    assert len(rows)==len(manifest)==500
    assert all((r['id'],r['annotation_sha256'],r['image_sha256'])==(m['id'],m['annotation_sha256'],m['image_sha256']) for r,m in zip(rows,manifest))
    indices=[i*499//(count-1) for i in range(count)] if count>1 else [0]
    return prep,[rows[i] for i in indices]
def different_polygons(reference, candidate, minimum=None):
    from collections import defaultdict
    def grouped(boxes):
        groups=defaultdict(list)
        for b in boxes:
            if minimum is None or b['score']>=minimum:
                key=tuple(sorted(tuple(x) for x in b['quad']))
                groups[key].append(b)
        return groups
    refs,news=grouped(reference),grouped(candidate)
    gone=[];added=[]
    for key in sorted(set(refs)|set(news)):
        overlap=min(len(refs[key]),len(news[key]))
        gone.extend(refs[key][overlap:]); added.extend(news[key][overlap:])
    return {'reference_only':gone,'candidate_only':added}

def prepare(count):
    prep,rows=rows_and_ids(count)
    dst=HERE/f'inputs-{count}.tar.gz'
    tmp=dst.with_suffix('.partial')
    with tarfile.open(tmp,'w:gz',compresslevel=1) as t:
        for i,r in enumerate(rows):
            src=CACHE/(r['id']+'.f32')
            assert src.stat().st_size==737280 and digest(src)==r['input_sha256']
            t.add(src,arcname=f'{i:04}.f32',recursive=False)
    tmp.replace(dst)
    print('packed',dst,dst.stat().st_size,flush=True)
def evaluate(archive,module,count,out,reference_archive=None,reference_module=None):
    import numpy as np
    sys.path.insert(0,str(ROOT/'rtx-optimization'))
    import quality24 as q
    from quality500 import scores_and_quads
    from detector_evaluation import quality_guard
    prep,selected=rows_and_ids(count)
    pixel_maps={}
    if reference_archive:
        if not reference_module: raise ValueError('Supply the actual Pixel reference VMFB')
        with tarfile.open(reference_archive,'r:*') as t:
            named={Path(m.name).name:m for m in t.getmembers() if m.isfile()}
            _,refrows=rows_and_ids(len(named))
            wanted={r['id'] for r in selected}
            for i,r in enumerate(refrows):
                if r['id'] in wanted:
                    arr=np.frombuffer(t.extractfile(named[f'{i:04}.out']).read(),dtype='<f4').reshape(1,192,320)
                    assert arr.shape==(1,192,320) and arr.dtype==np.float32 and np.isfinite(arr).all()
                    pixel_maps[r['id']]=arr[0]
        assert set(pixel_maps)=={r['id'] for r in selected}
    base={}; candidate={}; details={}; records=[]
    with tarfile.open(archive,'r:*') as t:
        tables={Path(m.name).name:m for m in t.getmembers() if m.isfile()}
        assert set(tables)=={f'{i:04}.out' for i in range(count)}
        for i,r in enumerate(selected):
            name=r['id']
            saved=CACHE/(name+'.npy')
            assert r['reference_sha256']==digest(saved)
            y=np.frombuffer(t.extractfile(tables[f'{i:04}.out']).read(),dtype='<f4').reshape(1,192,320)
            assert y.shape==(1,192,320) and y.dtype==np.float32 and np.isfinite(y).all()
            actual=y[0]; ref=pixel_maps[name] if reference_archive else np.load(saved)
            h,w=r['meta']['resized_hw']
            boxes,_=q.extract_boxes(actual[:h,:w],r['meta'])
            base[name]=q.extract_boxes(ref[:h,:w],r['meta'])[0] if reference_archive else r['cpu_boxes']
            candidate[name]=boxes
            records.append(dict(id=name,gt=r['gt']))
            details[name]=dict(q.differences(actual,ref),box_match=q.compare_boxes(base[name],boxes),
                score_match=scores_and_quads(base[name],boxes),quad_changes=different_polygons(base[name],boxes),kept_quad_changes=different_polygons(base[name],boxes,.50))
    scores=[q.evaluate_predictions(records,p,score_threshold=.50)['fixed'] for p in [base,candidate]]
    summary={'images':len(selected),'pixels':len(selected)*192*320,'reference_scores':scores[0],'candidate_scores':scores[1],'project_metric_guard':quality_guard(*scores),'max_abs':max(v['max_abs'] for v in details.values()),
        'pixels_outside_tolerance':sum(v['outside_tolerance'] for v in details.values()),'mask_flips':sum(v['mask_flips'] for v in details.values()),
        'images_with_box_mismatch':sum(v['box_match']['status']!='PASS' for v in details.values()),
        'unpaired_boxes':sum(v['score_match']['unpaired'] for v in details.values()),'unequal_paired_quads':sum(v['score_match']['unequal_quads'] for v in details.values()),
        'score_threshold_crossings':sum(v['score_match']['matched_threshold_crossings'] for v in details.values())}
    summary['reference_box_count']=sum(map(len,base.values()))
    summary['candidate_box_count']=sum(map(len,candidate.values()))
    for phase in ['quad_changes','kept_quad_changes']:
        summary[phase]={key:sum(len(d[phase][key]) for d in details.values()) for key in ['reference_only','candidate_only']}
        summary[phase]['affected_images']=[n for n,d in details.items() if any(d[phase].values())]
    out.write_text(json.dumps(dict(reference='Pixel Vulkan FP32 stock-im2col per-image maps' if reference_archive else 'Stock FP32 IREE CPU, per-image reference maps',reference_archive_sha256=digest(reference_archive) if reference_archive else None,reference_vmfb_sha256=digest(reference_module) if reference_module else prep['cpu_sha256'],source='Pixel PowerVR Vulkan detector outputs',selection=f'{count} equally spaced entries including endpoints in 500 frozen ICDAR 2015 manifest',manifest_sha256=prep['manifest_sha256'],stock_sha256=prep['cpu_sha256'],candidate_sha256=digest(module),candidate=module.name,raw_output_archive_sha256=digest(archive),
        runner_sha256=digest(HERE/'quality-runner-flush'),evaluator_sha256={n:digest(FROZEN/'scripts_used'/n) for n in ['detector_evaluation.py','dbnet.py']},
        thresholds={'map_atol':.0001,'map_rtol':.0001,'mask':.3,'box':.5},summary=summary,images=details),indent=2,allow_nan=False)+'\n')
    print(json.dumps(summary))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['prepare','evaluate']); p.add_argument('count',type=int,choices=range(1,501),metavar='count')
    p.add_argument('--archive',type=Path);p.add_argument('--module',type=Path);p.add_argument('--out',type=Path)
    p.add_argument('--reference-archive',type=Path);p.add_argument('--reference-module',type=Path)
    a=p.parse_args()
    if a.action=='prepare': prepare(a.count)
    elif all((a.archive,a.module,a.out)): evaluate(a.archive,a.module,a.count,a.out,a.reference_archive,a.reference_module)
    else: p.error('evaluate needs --archive, --module, and --out')
