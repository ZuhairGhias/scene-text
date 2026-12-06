"""Compare the two actual Pixel-targeted binaries using the installed software Vulkan ICD."""
import hashlib
import json
import os
import subprocess
import tempfile
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
KIT=HERE.parent.parent
BIN=Path(os.environ.get("IREE_RUN_MODULE",str(Path.home()/"workspaces/cs521-scene-text/.venv/bin/iree-run-module")))
ICD=os.environ.get("CS521_SOFTWARE_VULKAN_ICD","/usr/share/vulkan/icd.d/lvp_icd.json")
ENV={**os.environ,"VK_DRIVER_FILES":ICD}
sha=lambda b:hashlib.sha256(b).hexdigest()

def metrics(actual,reference):
    assert actual.shape==reference.shape
    return {"finite":bool(np.isfinite(actual).all()),"max_absolute_error":float(np.max(np.abs(actual-reference))),
            "outside_atol_rtol":int(np.count_nonzero(~np.isclose(actual,reference,atol=1e-4,rtol=1e-4))),
            "mask_pixels_changed_at_0_3":int(np.count_nonzero((actual>.3)!=(reference>.3)))}

def main():
    control=KIT/"pixel-baselines/stock-im2col.vmfb"
    candidate=HERE/"stage4-tiles.vmfb"
    fixture=KIT/"input.f32"
    reference_path=KIT/"reference.f32"
    reference=np.fromfile(reference_path,dtype=np.float32).reshape(1,192,320)
    device=subprocess.check_output([BIN,"--dump_devices=vulkan"],env=ENV,text=True)
    device_line=next(line.strip("# -") for line in device.splitlines() if "llvmpipe" in line)
    checks=[]
    with tempfile.TemporaryDirectory() as tmp:
        for repetition in range(2):
            pair={}
            for tag,module in (("stock",control),("candidate",candidate)):
                path=Path(tmp)/f"{tag}-{repetition}.npy"
                subprocess.run([BIN,"--device=vulkan",f"--module={module}","--function=dbnet",
                                f"--input=1x3x192x320xf32=@{fixture}",f"--output=@{path}"],env=ENV,check=True)
                pair[tag]=np.load(path,allow_pickle=False)
                assert pair[tag].shape==(1,192,320) and pair[tag].dtype==np.float32
            equal=pair["stock"].tobytes()==pair["candidate"].tobytes()
            checks.append({"bitwise_equal":equal,"stock_bytes_sha256":sha(pair["stock"].tobytes()),
                           "candidate_bytes_sha256":sha(pair["candidate"].tobytes()),"elements_compared":reference.size,
                           "stock_vs_reference":metrics(pair["stock"],reference),
                           "candidate_vs_reference":metrics(pair["candidate"],reference)})
    record={"scope":"One fixed DBNet fixture on host CPU software Vulkan, two executions in fresh processes per artifact.",
            "device":device_line,"icd":ICD,"runtime_sha256":sha(BIN.read_bytes()),"input_sha256":sha(fixture.read_bytes()),
            "reference_sha256":sha(reference_path.read_bytes()),"stock_module_sha256":sha(control.read_bytes()),
            "candidate_module_sha256":sha(candidate.read_bytes()),"atol":1e-4,"rtol":1e-4,"threshold":0.3,"runs":checks}
    (HERE/"host-quality.json").write_text(json.dumps(record,indent=2)+"\n")
    assert all(row["bitwise_equal"] and row["candidate_vs_reference"]["outside_atol_rtol"]==0 and row["candidate_vs_reference"]["mask_pixels_changed_at_0_3"]==0 and row["candidate_vs_reference"]["finite"] for row in checks)
    print(device_line, checks[0],flush=True)
if __name__=="__main__":
    main()
