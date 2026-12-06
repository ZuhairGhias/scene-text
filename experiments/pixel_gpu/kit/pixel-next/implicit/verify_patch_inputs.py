"""Check one 320-pixel FP32 module against the project's archived numerical references in software Vulkan."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify(module, samples, kit):
    home = Path.home() / "workspaces/cs521-scene-text/.venv/bin"
    env = dict(os.environ, VK_ICD_FILENAMES="/usr/share/vulkan/icd.d/lvp_icd.json",
               VK_DRIVER_FILES="/usr/share/vulkan/icd.d/lvp_icd.json", LP_NUM_THREADS="4")
    runner = home / "iree-run-module"
    gpu = subprocess.check_output([runner, "--dump_devices=vulkan"], env=env, text=True)
    if "llvmpipe" not in gpu.lower():
        raise RuntimeError("Expected Mesa software Vulkan")
    manifest = json.loads((samples / "prepared.json").read_text())
    by_id = {row["id"]:row for row in manifest["entries"]}
    cases = [("frozen", kit/"input.f32", kit/"reference.f32")]
    # Eight uniformly spaced numeric IDs and one previously precision-sensitive image.
    for number in sorted({*range(1, 499, 71), 260}):
        key = f"img_{number}"
        data, ref = samples/(key+".f32"), samples/(key+".npy")
        if digest(data) != by_id[key]["input_sha256"] or digest(ref) != by_id[key]["reference_sha256"]:
            raise ValueError(f"Archived sample hash mismatch: {key}")
        cases.append((key,data,ref))
    result = {"module_sha256":digest(module), "driver":"Mesa llvmpipe", "images":{}}
    with tempfile.TemporaryDirectory(prefix="cs521-patch-quality-") as scratch:
        out = Path(scratch) / "out.f32"
        for key,data,ref in cases:
            subprocess.run([runner, "--device=vulkan", "--module="+str(module), "--function=dbnet",
                            "--input=1x3x192x320xf32=@"+str(data), "--output=@"+str(out)],
                           check=True, env=env, capture_output=True, timeout=180)
            used = np.fromfile(out,dtype="<f4").reshape(192,320)
            expect = np.load(ref,allow_pickle=False) if ref.suffix==".npy" else np.fromfile(ref,dtype="<f4").reshape(192,320)
            if expect.shape!=used.shape or not np.isfinite(used).all() or used.min()<0 or used.max()>1:
                raise ValueError(key+" invalid probability map")
            delta=np.abs(used-expect)
            result["images"][key]={"output_sha256":digest(out), "max_abs_vs_reference":float(delta.max()),
                                   "pixels_outside_tolerance":int(np.count_nonzero(delta>1e-4+1e-4*np.abs(expect))),
                                   "mask_flips_vs_reference":int(np.count_nonzero((used>np.float32(.30))!=(expect>np.float32(.30))))}
    return result


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("module",type=Path)
    p.add_argument("samples",type=Path)
    p.add_argument("kit",type=Path)
    args=p.parse_args()
    print(json.dumps(verify(args.module,args.samples,args.kit),indent=2))

