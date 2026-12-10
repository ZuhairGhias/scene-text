"""Verify saved diagnostic evidence and produce a compact summary, without rerunning models."""
import argparse
import collections
import hashlib
import json
import math
from pathlib import Path
import re
import statistics
import numpy as np

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('evidence', type=Path)
parser.add_argument('--output', required=True, type=Path)
args = parser.parse_args()
r = args.evidence

def stats(values):
    assert values and all(math.isfinite(v) and v > 0 for v in values)
    return dict(count=len(values), median_ms=statistics.median(values),
                mean_ms=statistics.mean(values), min_ms=min(values), max_ms=max(values))

def timing(path, expected):
    data = json.loads(path.read_text())
    rows = [x for x in data['benchmarks'] if x.get('run_type') == 'iteration'
            and '/process_time/' in x['name']]
    assert len(rows) == expected, path
    assert all(x['iterations'] == 1 and x['time_unit'] == 'ms'
               and not x.get('error_occurred', False) for x in rows), path
    return [x['real_time'] for x in rows]

summary = {'controls': {}, 'comparisons': {}, 'profiles': {}, 'memory': {}, 'small_outputs': {}}
controls = []
for i in range(1, 5):
    values = timing(r / f'control-{i}.json', 3)
    summary['controls'][str(i)] = stats(values)
    controls += values
summary['control_pooled'] = stats(controls)
for size in ['small', 'full']:
    for mode in ['generic', 'native']:
        key = f'{size}-{mode}'
        entry = {}
        for knob in [0, 1]:
            sessions = [timing(r / f'compare-{size}-{mode}-{knob}-{s}.json', 3) for s in ['a', 'b']]
            entry[str(knob)] = {**stats(sum(sessions, [])), 'session_medians_ms': [statistics.median(x) for x in sessions]}
        entry['median_latency_change_percent'] = 100 * (entry['1']['median_ms'] / entry['0']['median_ms'] - 1)
        entry['mean_latency_change_percent'] = 100 * (entry['1']['mean_ms'] / entry['0']['mean_ms'] - 1)
        summary['comparisons'][key] = entry
        for knob in [0, 1]:
            path = r / f'profile-{size}-k{knob}-{mode}.json'
            call = timing(path, 1)[0]
            rows = json.loads(path.read_text())['benchmarks']
            groups = collections.defaultdict(float)
            dispatches = []
            for row in rows:
                name = row['name']
                if '/process_time/' in name:
                    continue
                assert row['time_unit'] == 'ms' and not row.get('error_occurred', False)
                kind = ('convolution_matmul' if 'conv_' in name or 'matmul' in name else
                        'boundary_cast' if 'f32xf16' in name or 'f16xf32' in name else
                        'copy_transpose' if any(x in name for x in ['memcpy', 'copy', 'transpose']) else 'other')
                groups[kind] += row['real_time']
                dispatches.append({'name': name, 'kind': kind, 'ms': row['real_time']})
            assert dispatches, path
            summary['profiles'][f'{key}-{knob}'] = {'single_call_ms': call, 'profile_group_ms': dict(groups), 'dispatches': dispatches}
for path in sorted(r.glob('diag-*-memory.txt')):
    text = path.read_text()
    entry = {'samples': text.count('SAMPLE ')}
    assert entry['samples'] > 10
    for field in ['VmHWM', 'VmRSS', 'VmSwap', 'Rss', 'Pss', 'Private_Dirty', 'MemAvailable']:
        values = [int(x) for x in re.findall(r'^' + field + r':\s+(\d+)', text, re.M)]
        assert values, (path, field)
        entry[field] = {'min_kib': min(values), 'max_kib': max(values), 'median_kib': statistics.median(values)}
    cpus = collections.defaultdict(set)
    for line in text.splitlines():
        match = re.match(r'^(\d+) \((.*?)\) (.*)$', line)
        if match and len(match[3].split()) > 36:
            cpus[match[2]].add(int(match[3].split()[36]))  # /proc stat field 39
    entry['sampled_guest_processor_ids_by_thread_name'] = {k: sorted(v) for k, v in cpus.items()}
    summary['memory'][path.stem] = entry
for mode in ['generic', 'native']:
    a = np.load(r / 'small' / f'whole-k0-{mode}-output.npy')
    b = np.load(r / 'small' / f'whole-k1-{mode}-output.npy')
    assert a.shape == b.shape == (1, 192, 320)
    assert np.isfinite(a).all() and np.isfinite(b).all()
    summary['small_outputs'][mode] = dict(finite=True, max_abs_difference=float(np.abs(a-b).max()),
        mean_abs_difference=float(np.abs(a-b).mean()), threshold_pixel_changes=int(((a>.3)!=(b>.3)).sum()),
        allclose_rtol_atol_1e4=bool(np.allclose(a,b,rtol=1e-4,atol=1e-4)))
summary['limits'] = ['No host physical-core residency trace: Xcode unavailable, powermetrics requires administrator authentication.',
    'Memory profiling is separate from latency: one instrumented process per variant, two measured calls plus time-based warmup.',
    'Each isolated stage profile has one measured call and a separate profiling pass; not a repeated latency study.',
    'Six whole-model timing samples per variant and size; all outliers retained.',
    'Guest CPU IDs do not identify physical M1 Pro P/E cores; no affinity or QoS control applied.',
    'No full-resolution new labeled quality evaluation.']
summary['artifact_hashes'] = {}
for path in sorted(r.rglob('*')):
    if path.is_file() and path.suffix in ['.json','.jsonl','.txt','.log','.py','.sh','.npy','.vmfb']:
        summary['artifact_hashes'][str(path.relative_to(r))] = {'bytes': path.stat().st_size,
            'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
args.output.write_text(json.dumps(summary, indent=2) + '\n')
print('Verified 12 control samples, 48 comparison samples, 8 dispatch profiles, 4 memory captures and 4 output maps.')
print(json.dumps(summary['small_outputs'], indent=2))
