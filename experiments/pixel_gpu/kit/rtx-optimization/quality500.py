"""Validate DBNet on all 500 images in the project's frozen ICDAR 2015 manifest."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
STEM = 's2-neck-s3-stage4-phase'
BINARY = HERE / (STEM + '.vmfb')
MANIFEST_NAME = 'cs521-gpu-full-icdar-v2'
WINDOWS = os.name == 'nt'
CACHE = (Path(os.environ['TEMP']) if WINDOWS else Path('/mnt/c/Users/zuhai/AppData/Local/Temp')) / MANIFEST_NAME


def sha(file):
    with file.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def prepare():
    import numpy as np
    import quality24 as q
    q.cv2.setNumThreads(1)
    q.torch.set_num_threads(1)
    q.rt.flags.parse_flags('--task_topology_group_count=4')
    config = q.rt.Config('local-task')
    stock = q.rt.load_vm_module(q.rt.VmModule.mmap(config.vm_instance, str(q.CPU_MODEL)), config)
    data = q.CS / 'data/icdar2015'
    rows = json.loads(q.MANIFEST.read_text())
    assert len(rows) == len({r['id'] for r in rows}) == 500
    CACHE.mkdir(exist_ok=True)
    start = time.perf_counter()
    prepared = []
    for i,row in enumerate(rows):
        image_id = row['id']
        jpg = data / 'images' / (image_id+'.jpg')
        gt = data / 'annotations' / ('gt_'+image_id+'.txt')
        assert sha(jpg) == row['image_sha256'] and sha(gt) == row['annotation_sha256']
        image = q.cv2.imread(str(jpg), q.cv2.IMREAD_COLOR | q.cv2.IMREAD_IGNORE_ORIENTATION)
        ml, ms = (320, 192) if image.shape[1] >= image.shape[0] else (192, 320)
        tensor, meta = q.prepare_image(image, max_long=ml, max_short=ms)
        padded = np.zeros((1,3,192,320), np.float32)
        h,w = tensor.shape[2:]
        padded[:,:,:h,:w] = tensor.numpy()
        inp = CACHE/(image_id+'.f32')
        tmp = CACHE/(image_id+'.tmp')
        padded.tofile(tmp)
        tmp.replace(inp)
        ref = q.probability(stock, padded)
        refpath = CACHE/(image_id+'.npy')
        np.save(refpath, ref)
        vh,vw = meta['resized_hw']
        boxes,_ = q.extract_boxes(ref[:vh,:vw],meta)
        prepared.append(dict(row, meta=meta, cpu_boxes=boxes, gt=q.parse_gt(gt.read_text(encoding='utf-8-sig')),
                             input_sha256=sha(inp), reference_sha256=sha(refpath)))
        if i+1 in [5,25,100,250,500]:
            print('prepared',i+1,round(time.perf_counter()-start,1),'s',flush=True)
    q.write_json(CACHE/'prepared.json',dict(entries=prepared,manifest_sha256=sha(q.MANIFEST),cpu_sha256=sha(q.CPU_MODEL)))


def gpu():
    import numpy as np
    runner = HERE.parent/'rtx-vulkan'/'iree-run-module.exe'
    dump = subprocess.check_output([runner,'--dump_devices=vulkan'],text=True)
    block, = [b for b in dump.split('# --device=') if '\nname: NVIDIA GeForce RTX 2080 SUPER\n' in b]
    uri = block.splitlines()[0].strip()
    assert 'type: discrete-gpu' in block
    ids=json.loads((CACHE/'ids.json').read_text())
    cmd=[runner,'--device='+uri,'--module='+str(BINARY),'--function=dbnet']
    started=time.perf_counter()
    for i,image_id in enumerate(ids):
        inp=CACHE/(image_id+'.f32')
        wait=time.monotonic()
        while not inp.is_file():
            if time.monotonic()-wait>120:
                raise RuntimeError(f'CPU inputs paused at {image_id}')
            time.sleep(.15)
        output=CACHE/(image_id+'-gpu.npy')
        subprocess.run(cmd+['--input=1x3x192x320xf32=@'+str(inp),'--output=@'+str(output)],check=True,stdout=subprocess.DEVNULL)
        y=np.load(output)
        if y.shape!=(1,192,320) or y.dtype!=np.float32 or not np.isfinite(y).all():
            raise ValueError(image_id)
        if i+1 in [5,25,100,250,500]:
            print('gpu',i+1,round(time.perf_counter()-started,1),'s',flush=True)
    (CACHE/'gpu.json').write_text(json.dumps(dict(uri=uri,model_sha256=sha(BINARY),runner_sha256=sha(runner),count=len(ids))))


def scores_and_quads(cpu_boxes, gpu_boxes):
    """Pair by polygon IoU, then check coordinate identity and detection confidence."""
    import numpy as np
    from scipy.optimize import linear_sum_assignment
    from shapely.geometry import Polygon
    a = [Polygon(x['quad']) for x in cpu_boxes]
    b = [Polygon(x['quad']) for x in gpu_boxes]
    pairs = []
    if a and b:
        iou = np.array([[x.intersection(y).area / x.union(y).area for y in b] for x in a])
        i,j = linear_sum_assignment(-iou)
        pairs = list(zip(i,j))
    deltas = [abs(cpu_boxes[i]['score'] - gpu_boxes[j]['score']) for i,j in pairs]
    cuts = sum((cpu_boxes[i]['score'] >= .50) != (gpu_boxes[j]['score'] >= .50) for i,j in pairs)
    def quad_key(box):
        return sorted(tuple(point) for point in box['quad'])
    unequal = sum(quad_key(cpu_boxes[i]) != quad_key(gpu_boxes[j]) for i,j in pairs)
    return dict(matched=len(pairs), unpaired=len(a)+len(b)-2*len(pairs), unequal_quads=unequal,
                max_abs_confidence_delta=max(deltas,default=0.0), matched_threshold_crossings=cuts)


def evaluate():
    import numpy as np
    import quality24 as q
    prepared=json.loads((CACHE/'prepared.json').read_text())
    gpu_meta=json.loads((CACHE/'gpu.json').read_text())
    assert gpu_meta['model_sha256']==sha(BINARY) and prepared['manifest_sha256']==sha(q.MANIFEST)
    entries=prepared['entries']
    rows,cpu,gpu_boxes={},{},{}
    records=[]
    for r in entries:
        name=r['id']
        refpath=CACHE/(name+'.npy')
        assert sha(refpath)==r['reference_sha256'] and sha(CACHE/(name+'.f32'))==r['input_sha256']
        ref=np.load(refpath)
        actual=np.load(CACHE/(name+'-gpu.npy'))[0]
        vh,vw=r['meta']['resized_hw']
        boxes,_=q.extract_boxes(actual[:vh,:vw],r['meta'])
        cpu[name]=r['cpu_boxes']
        gpu_boxes[name]=boxes
        records.append(dict(id=name,gt=r['gt']))
        rows[name]=dict(q.differences(actual,ref),box_match=q.compare_boxes(cpu[name],boxes),scores=scores_and_quads(cpu[name],boxes))
    base_score=q.evaluate_predictions(records,cpu,score_threshold=.50)['fixed']
    new_score=q.evaluate_predictions(records,gpu_boxes,score_threshold=.50)['fixed']
    summary=dict(images=len(rows),pixels=len(rows)*192*320, max_abs=max(x['max_abs'] for x in rows.values()),mask_flips=sum(x['mask_flips'] for x in rows.values()),outside_tolerance=sum(x['outside_tolerance'] for x in rows.values()),images_with_box_mismatch=sum(x['box_match']['status']!='PASS' for x in rows.values()),minimum_iou=min(x['box_match']['minimum_iou'] for x in rows.values() if x['box_match']['minimum_iou'] is not None),cpu_box_count=sum(map(len,cpu.values())),gpu_box_count=sum(map(len,gpu_boxes.values())),stock_fixed_scores=base_score,candidate_fixed_scores=new_score)
    summary['matched_polygon_pairs'] = sum(x['scores']['matched'] for x in rows.values())
    summary['unpaired_boxes'] = sum(x['scores']['unpaired'] for x in rows.values())
    summary['unequal_quad_coordinates'] = sum(x['scores']['unequal_quads'] for x in rows.values())
    summary['maximum_box_confidence_difference'] = max(x['scores']['max_abs_confidence_delta'] for x in rows.values())
    summary['matched_box_threshold_crossings'] = sum(x['scores']['matched_threshold_crossings'] for x in rows.values())
    out=dict(candidate=STEM,reference='project stock CPU FP32 DBNet',image_selection='all 500 frozen ICDAR 2015 manifest entries, 192x320',thresholds=dict(atol=1e-4,rtol=1e-4,pixel=.3,box=.5),gpu=gpu_meta,cpu_sha256=prepared['cpu_sha256'],manifest_sha256=prepared['manifest_sha256'],summary=summary,images=rows)
    q.write_json(HERE/'quality500.json',out)
    print(json.dumps(summary),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['prepare','gpu','evaluate'])
    action=p.parse_args().action
    if action=='prepare':
        import quality24 as q
        CACHE.mkdir(exist_ok=True)
        (CACHE/'ids.json').write_text(json.dumps([r['id'] for r in json.loads(q.MANIFEST.read_text())]))
        prepare()
    elif action=='gpu':
        gpu()
    else:
        evaluate()
