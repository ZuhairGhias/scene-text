"""Check the parallel FP32 reduction on the frozen input and twenty archived ICDAR inputs (WSL)."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np


THRESHOLD = np.float32(0.30)
SHAPE = (192, 320)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def select(kit, archive):
    bank = json.loads((archive / "prepared.json").read_text())
    rows = {row["id"]: row for row in bank["entries"]}
    if len(rows) != 500:
        raise ValueError("This selection expects the frozen 500-image ICDAR bank")
    scores = {}
    for name, row in rows.items():
        ref = archive / (name + ".npy")
        if sha(ref) != row["reference_sha256"]:
            raise ValueError(f"Reference checksum differs for {name}")
        prob = np.load(ref, allow_pickle=False).reshape(SHAPE)
        scores[name] = float(np.min(np.abs(prob - THRESHOLD)))
    edge = sorted(scores, key=lambda name:(scores[name], name))[:10]
    spaced = [f"img_{n}" for n in range(1, 501, 55)]
    names = list(dict.fromkeys(edge + spaced))
    cases = [("frozen", kit/"input.f32", kit/"reference.f32")]
    for name in names:
        inp = archive / (name + ".f32")
        if sha(inp) != rows[name]["input_sha256"]:
            raise ValueError("Input checksum differs for "+name)
        cases.append((name, inp, archive/(name+".npy")))
    selection = {"archived_images_ranked":len(rows), "first_10_by_min_distance_to_threshold":edge,
                 "evenly_spaced_ids":spaced, "reference_min_distance_by_selected_id":{n:scores[n] for n in names}}
    return cases, selection


def diff(a, b):
    error = np.abs(a - b)
    return {"max_abs":float(error.max()),
            "outside_tolerance":int(np.count_nonzero(error > 1e-4 + 1e-4*np.abs(b))),
            "mask_flips":int(np.count_nonzero((a > THRESHOLD) != (b > THRESHOLD))),
            "unequal_values":int(np.count_nonzero(a != b))}


def main(kit, archive, report_file):
    next_dir = kit / "pixel-next"
    control = next_dir/"legal320/stock.vmfb"
    test = next_dir/"reduction/head.vmfb"
    build = json.loads((next_dir/"reduction/manifest.json").read_text())
    if sha(control) != build["control_sha256"] or sha(test) != build["candidate_sha256"]:
        raise ValueError("The model hashes differ from the registered build")
    cases, selection = select(kit, archive)
    env = {**os.environ, "LP_NUM_THREADS":"4",
           "VK_ICD_FILENAMES":"/usr/share/vulkan/icd.d/lvp_icd.json",
           "VK_DRIVER_FILES":"/usr/share/vulkan/icd.d/lvp_icd.json"}
    runner = Path.home()/"workspaces/cs521-scene-text/.venv/bin/iree-run-module"
    if "llvmpipe" not in subprocess.check_output([runner,"--dump_devices=vulkan"],env=env,text=True).lower():
        raise ValueError("Expected the Mesa software Vulkan implementation")
    report = {"scope":"Host numerical check, Mesa software Vulkan", "control_sha256":sha(control),
              "candidate_sha256":sha(test), "selection":selection, "threshold":float(0.30), "cases":{}}
    with tempfile.TemporaryDirectory(prefix="cs521-dot-") as tmp:
        def inspect_model(model, inp, role):
            dest = Path(tmp)/(role+".f32")
            subprocess.run([runner, "--device=vulkan", "--module="+str(model), "--function=dbnet",
                            "--input=1x3x192x320xf32=@"+str(inp),"--output=@"+str(dest)],
                           env=env, check=True, capture_output=True, timeout=180)
            values = np.fromfile(dest, dtype="<f4").reshape(SHAPE)
            if not np.isfinite(values).all() or values.min()<0 or values.max()>1:
                raise ValueError("Invalid detector probabilities")
            return values
        with ThreadPoolExecutor(max_workers=2) as pool:
            for name, inp, ref in cases:
                ctrl_future = pool.submit(inspect_model,control,inp,"control")
                candidate = inspect_model(test,inp,"candidate")
                baseline = ctrl_future.result()
                independent = (np.load(ref,allow_pickle=False) if ref.suffix==".npy"
                               else np.fromfile(ref,dtype="<f4")).reshape(SHAPE)
                report["cases"][name] = {"candidate_vs_control":diff(candidate,baseline),
                                         "control_vs_reference":diff(baseline,independent),
                                         "candidate_vs_reference":diff(candidate,independent)}
    report["case_count"] = len(cases)
    report["probabilities_compared"] = len(cases)*SHAPE[0]*SHAPE[1]
    report["comparisons"]={}
    for pair in ("candidate_vs_control","control_vs_reference","candidate_vs_reference"):
        metrics=[entry[pair] for entry in report["cases"].values()]
        report["comparisons"][pair]={"max_abs":max(item["max_abs"] for item in metrics),
                                      **{key:sum(item[key] for item in metrics)
                                         for key in ("outside_tolerance","mask_flips","unequal_values")}}
    report_file.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print(json.dumps({k:report[k] for k in ("case_count","probabilities_compared","comparisons")}))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("kit",type=Path)
    p.add_argument("archive",type=Path)
    p.add_argument("report",type=Path)
    args=p.parse_args()
    main(args.kit,args.archive,args.report)

