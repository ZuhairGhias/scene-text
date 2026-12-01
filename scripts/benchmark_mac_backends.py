"""Same-input macOS CPU/Metal pilot; stock whole-model FP16, not a research pass.

Run from the repository root. Saves commands, raw samples, outputs and diagnostics.
The demo is unlabeled: box agreement and pixel drift do not establish detection F1.
"""
import argparse
import os
import signal
import time
import json
from importlib.metadata import version
from pathlib import Path
import platform
import subprocess
import sys
from datetime import datetime, timezone

import numpy as np
from shapely.geometry import Polygon
from dbnet import ROOT, MODEL_PATH, extract_boxes, sha256


def run(command, folder, label, commands):
    command = list(map(str, command))
    item = {"command": command, "label": label}
    commands.append(item)
    (folder / 'commands.json').write_text(json.dumps(commands, indent=2))
    print(label, flush=True)
    with (folder / (label + '.log')).open('w') as log:
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                                   start_new_session=True)
        start = time.monotonic()
        peak_kib = 0
        try:
            while process.poll() is None:
                rows = subprocess.check_output(['ps', '-axo', 'pgid=,rss='], text=True)
                rss = sum(int(parts[1]) for line in rows.splitlines()
                          if len(parts := line.split()) == 2 and int(parts[0]) == process.pid)
                peak_kib = max(peak_kib, rss)
                if rss > 2 * 1024 * 1024:
                    raise RuntimeError(f'{label}: stopped at 2 GiB process-group RSS limit')
                if time.monotonic() - start > 180:
                    raise RuntimeError(f'{label}: stopped at 180-second limit')
                time.sleep(1)
        except BaseException:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGKILL)
            process.wait()
            raise
        item['peak_process_group_rss_mib'] = peak_kib / 1024
        result = process
    item['returncode'] = result.returncode
    (folder / 'commands.json').write_text(json.dumps(commands, indent=2))
    if result.returncode:
        raise RuntimeError(f'{label} failed; inspect {folder / (label + ".log")}')


def diagnostics(actual, expected, metadata):
    if actual.shape != expected.shape or not np.isfinite(actual).all():
        raise ValueError('Invalid output shape or nonfinite output')
    actual = actual.astype(np.float32)
    a, b = actual > 0.3, expected > 0.3
    union = np.logical_or(a, b).sum()
    boxes, _ = extract_boxes(actual, metadata)
    reference, _ = extract_boxes(expected, metadata)
    # Order-independent mutual nearest IoU is a diagnostic, not a dataset scorer.
    ious = np.array([[Polygon(x['quad']).intersection(Polygon(y['quad'])).area /
                      Polygon(x['quad']).union(Polygon(y['quad'])).area
                      for y in reference] for x in boxes])
    matched = []
    if boxes and reference:
        for i, j in enumerate(ious.argmax(axis=1)):
            if ious[:, j].argmax() == i:
                matched.append(float(ious[i, j]))
    strict = bool(np.allclose(actual, expected, rtol=1e-4, atol=1e-4))
    return {'max_absolute_difference': float(np.abs(actual-expected).max()),
            'mean_absolute_difference': float(np.abs(actual-expected).mean()),
            'maps_close_rtol_1e4_atol_1e4': strict,
            'pixels_flipped_percent': float(np.mean(a != b)*100),
            'binary_map_iou': float(np.logical_and(a,b).sum()/union) if union else 1.,
            'regions': len(boxes), 'reference_regions': len(reference),
            'mutual_matches': len(matched),
            'minimum_mutual_box_iou': min(matched) if matched else None,
            'fp32_correctness_pass': strict and len(boxes)==len(reference)==len(matched)
                and (not matched or min(matched)>=0.99)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--config', choices=['cpu_fp32','cpu_fp16','metal_fp32','metal_fp16'], required=True)
    parser.add_argument('--baseline', type=Path, required=True)
    parser.add_argument('--mlir', type=Path, required=True)
    parser.add_argument('--explicit-fp16', action='store_true', help='Use an explicitly typed f16 graph with f32 ABI; do not apply demotion.')
    args = parser.parse_args()
    if args.explicit_fp16 and not args.config.endswith('fp16'):
        parser.error('--explicit-fp16 requires an fp16 configuration')
    if np.load(args.baseline/'input.npy', mmap_mode='r').size > 3 * 192 * 320:
        parser.error('Resource-limited pilot accepts at most 192x320 RGB pixels')
    folder = args.output.resolve()
    if folder.exists() and any(folder.iterdir()):
        raise ValueError('Use a fresh output folder')
    folder.mkdir(parents=True, exist_ok=True)
    (folder/'runner_used.py').write_bytes(Path(__file__).read_bytes())
    baseline = args.baseline.resolve()
    mlir = args.mlir.resolve()
    reference = json.loads((baseline/'profile.json').read_text())
    previous = {'checkpoint_sha256':reference['metadata']['checkpoint_sha256'],
                'input_sha256':sha256(baseline/'input.npy')}
    if sha256(MODEL_PATH) != previous['checkpoint_sha256']:
        raise ValueError('Checkpoint changed')
    if sha256(baseline/'input.npy') != previous['input_sha256']:
        raise ValueError('Input changed')
    tools = Path(sys.executable).parent
    metal = args.config.startswith('metal')
    fp16 = args.config.endswith('fp16')
    commands = []
    report = {'configuration': args.config, 'started_utc':datetime.now(timezone.utc).isoformat(),
              'platform':platform.platform(), 'machine':platform.machine(),
              'reference_metadata':reference['metadata'],
              'versions':{x:version(x) for x in ['iree-base-compiler','iree-base-runtime','numpy']},
              'source_sha256':sha256(Path(__file__)), 'input_sha256':previous['input_sha256'],
              'mlir_sha256':sha256(mlir),
              'sessions':[], 'status':'RUNNING',
              'resource_limits':{'child_group_rss_mib':2048,'command_timeout_seconds':180,'sampling_seconds':1,'note':'Sampled host RSS is not a hard limit or a measurement of all Metal allocations.'},
              'workers':None if metal else 2,
              'input_shape':reference['metadata']['input_shape'],
              'scope':'Warm VM invocation including output allocations. Input preparation, transfer to host, file IO, preprocessing and box extraction are outside timing.',
              'quality_note':'One unlabeled demo: no precision/recall/F1 claim.',
              'precision_note':('Explicit whole-model f16 export with f32 boundary casts.' if args.explicit_fp16 else 'Stock unconditional demotion; ABI must be validated.') if fp16 else 'Unchanged f32 model and ABI.'}
    try:
        module = folder/'model.vmfb'
        command = [tools/'iree-compile', mlir, '--iree-opt-level=O3']
        if metal:
            command += ['--iree-hal-target-backends=metal-spirv',
                        '--iree-metal-compile-to-metallib=false']
        else:
            command += ['--iree-hal-target-backends=llvm-cpu',
                        '--iree-llvmcpu-target-cpu=host']
        if fp16 and not args.explicit_fp16:
            command.append('--iree-input-demote-f32-to-f16')
        run([*command,'-o',module],folder,'compile',commands)
        report['module_sha256']=sha256(module)
        input_path=baseline/'input.npy'
        runtime=[f'--module={module}',f'--device={"metal" if metal else "local-task"}',
                 '--function=dbnet',f'--input=@{input_path}']
        if not metal:
            runtime.append('--task_topology_group_count=2')
        run([tools/'iree-run-module',*runtime,f'--output=@{folder/"probability.npy"}'],folder,'check',commands)
        actual=np.load(folder/'probability.npy')[0]
        report['output_dtype']=str(actual.dtype)
        expected=np.load(baseline/'probability.npy')
        report['diagnostics']=diagnostics(actual,expected,reference['metadata'])
        if not fp16 and not report['diagnostics']['fp32_correctness_pass']:
            raise ValueError('FP32 correctness check failed; do not benchmark')
        for session in range(1,3):
            path=folder/f'benchmark_{session}.json'
            run([tools/'iree-benchmark-module',*runtime,'--batch_size=1',
                 '--benchmark_min_warmup_time=0.2','--benchmark_min_time=1x',
                 '--benchmark_repetitions=3','--benchmark_format=json',
                 f'--benchmark_out={path}'],folder,f'benchmark_{session}',commands)
            rows=json.loads(path.read_text())['benchmarks']
            scale={'ns':1e-6,'us':1e-3,'ms':1.,'s':1000.}
            samples=[r['real_time']*scale[r['time_unit']] for r in rows if r.get('run_type')=='iteration']
            if len(samples)!=3 or not np.isfinite(samples).all():
                raise ValueError('Missing/invalid timing samples')
            report['sessions'].append({'samples_ms':samples,'median_ms':float(np.median(samples)),
                                       'min_ms':min(samples),'max_ms':max(samples)})
        report['median_ms']=float(np.median([x for s in report['sessions'] for x in s['samples_ms']]))
        report['status']='PASS_PILOT'
    except Exception as error:
        report['status']='FAIL'
        report['error']=str(error)
        raise
    finally:
        (folder/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
        print(json.dumps(report.get('sessions',[])),flush=True)


if __name__=='__main__':
    main()
