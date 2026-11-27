#!/usr/bin/env python3
"""Package trusted, preprocessed float32 inputs and reference outputs for the APK."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import struct
import zipfile

CONTRACTS = {'addition-v1': ([4], [4], 2), 'dbnet-small-v1': ([1,3,192,320], [1,192,320], 1)}
MAX_CASES = 64
MAX_BYTES = 128 * 1024 * 1024

def text(value):
    if not isinstance(value, str) or not value.strip() or len(value) > 256:
        raise ValueError('Expected nonempty text (at most 256 characters)')
    return value

def identity(value):
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,63}', text(value)):
        raise ValueError('Invalid versioned identity: ' + value)
    return value

def package(definition, output):
    definition, output = Path(definition), Path(output)
    source = json.loads(definition.read_text())
    manifest = dict(format_version=1, pack_id=identity(source['pack_id']), name=text(source['name']), fixtures=[])
    cases = source['fixtures']
    if not isinstance(cases, list) or not 1 <= len(cases) <= MAX_CASES:
        raise ValueError('Pack must contain 1 to 64 cases')
    entries, seen, total = {}, set(), 0
    for case in cases:
        ident = identity(case['id'])
        if ident in seen: raise ValueError('Duplicate fixture identity: ' + ident)
        seen.add(ident)
        contract = case['contract']
        if contract not in CONTRACTS: raise ValueError('Unknown compatibility contract')
        shape, out_shape, count = CONTRACTS[contract]
        provenance = case['provenance']
        for key in ('source','reference_model','preprocessing'): text(provenance[key])
        inputs = case['inputs']
        if not isinstance(inputs, list) or len(inputs) != count: raise ValueError('Input count mismatch')
        record = dict(id=ident, name=text(case['name']), contract=contract, dtype='float32',
                      input_shape=shape, output_shape=out_shape, provenance=provenance, inputs=[], input_sha256=[])
        for i, path in enumerate(inputs + [case['reference']]):
            data = (definition.parent / path).read_bytes()
            expected = math.prod(shape if i < count else out_shape) * 4
            if len(data) != expected: raise ValueError('Tensor size mismatch: ' + str(path))
            if any(not math.isfinite(x[0]) for x in struct.iter_unpack('<f',data)):
                raise ValueError('Nonfinite tensor: ' + str(path))
            name = f'{ident}-{i}.f32'; entries[name] = data; total += len(data)
            if total > MAX_BYTES: raise ValueError('Pack exceeds 128 MiB')
            digest = hashlib.sha256(data).hexdigest()
            if i < count: record['inputs'].append(name); record['input_sha256'].append(digest)
            else: record['reference']=name; record['reference_sha256']=digest
        manifest['fixtures'].append(record)
    raw=json.dumps(manifest,indent=2).encode()
    if len(raw)>65536 or total+len(raw)>MAX_BYTES: raise ValueError('Pack too large')
    # Validate everything before touching the destination; exclusive creation preserves existing files.
    with zipfile.ZipFile(output,'x',zipfile.ZIP_DEFLATED) as z:
        z.writestr('manifest.json',raw)
        for name,data in entries.items(): z.writestr(name,data)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('definition',type=Path); p.add_argument('--output',required=True,type=Path)
    a=p.parse_args()
    try: package(a.definition,a.output)
    except (ValueError,KeyError,TypeError,OSError) as e: p.exit(2,f'Fixture pack rejected: {e}\n')
    print(a.output)
if __name__=='__main__':main()
