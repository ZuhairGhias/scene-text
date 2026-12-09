"""Recompile both saved graphs with native ARM FP16 enabled; run after timing stops."""
import argparse
import json
import subprocess
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('output', type=Path)
args = parser.parse_args()
for knob in (0, 1):
    command = json.loads((args.output / f'knob{knob}_compile_command.json').read_text())
    command = [x.replace(f'knob{knob}_executables', f'knob{knob}_fullfp16_executables') for x in command]
    command[-1] = str((args.output / f'knob{knob}_fullfp16.vmfb').resolve())
    if Path(command[-1]).exists():
        raise FileExistsError(command[-1])
    command.insert(-2, '--iree-llvmcpu-target-cpu-features=+fullfp16')
    (args.output / f'knob{knob}_fullfp16_compile_command.json').write_text(json.dumps(command, indent=2))
    with (args.output / f'knob{knob}_fullfp16_compile.log').open('w') as log:
        subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
