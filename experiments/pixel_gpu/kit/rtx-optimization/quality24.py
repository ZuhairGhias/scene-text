"""Cross-check RTX Vulkan DBNet variants against the frozen stock CPU detector on ICDAR 2015.

Use the existing CS 521 WSL Python environment. Run with --prepare before GPU timing.
Then pass --modules followed by one or more Windows-mounted .vmfb paths.
"""
import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import iree.runtime as rt
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
CS = Path.home() / "workspaces/cs521-scene-text"
CPU = CS.parent / "cs521-dbnet-cpu-traces"
VALIDATION = CS / "results/icdar2015_validation"
CACHE = Path("/mnt/c/Users/zuhai/AppData/Local/Temp/cs521-dbnet-icdar24-v1")
MANIFEST = VALIDATION / "dataset_manifest.json"
sys.path[:0] = [str(CPU / "experiments/cpu_dispatch"), str(VALIDATION / "scripts_used")]
from dbnet import extract_boxes, prepare_image
from detector_evaluation import compare_boxes, evaluate_predictions, parse_gt
from quality import differences, digest, probability

RUNNER = HERE.parent / "rtx-vulkan/iree-run-module.exe"
CPU_MODEL = CPU / "results/cpu_dispatch/stock.vmfb"


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def win(path):
    return subprocess.check_output(["wslpath", "-w", str(path.resolve())], text=True).strip()


def prepare():
    CACHE.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(MANIFEST.read_text())
    rows = [manifest[i] for i in np.linspace(0, len(manifest)-1, 24, dtype=int)]
    rt.flags.parse_flags("--task_topology_group_count=2")
    config = rt.Config("local-task")
    stock = rt.load_vm_module(rt.VmModule.mmap(config.vm_instance, str(CPU_MODEL)), config)
    data = CS / "data/icdar2015"
    entries = []
    for row in rows:
        image_id = row["id"]
        jpg = data / "images" / f"{image_id}.jpg"
        gt = data / "annotations" / f"gt_{image_id}.txt"
        if digest(jpg) != row["image_sha256"] or digest(gt) != row["annotation_sha256"]:
            raise ValueError(f"Dataset hash mismatch for {image_id}")
        image = cv2.imread(str(jpg), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
        ml, ms = (320, 192) if image.shape[1] >= image.shape[0] else (192, 320)
        tensor, meta = prepare_image(image, max_long=ml, max_short=ms)
        padded = np.zeros((1, 3, 192, 320), np.float32)
        h, w = tensor.shape[2:]
        padded[:, :, :h, :w] = tensor.numpy()
        saved_input, saved_ref = CACHE / (image_id+".f32"), CACHE / (image_id+".npy")
        padded.tofile(saved_input)
        reference = probability(stock, padded)
        np.save(saved_ref, reference)
        vh, vw = meta["resized_hw"]
        boxes, _ = extract_boxes(reference[:vh, :vw], meta)
        entries.append(dict(row, meta=meta, cpu_boxes=boxes, gt=parse_gt(gt.read_text(encoding="utf-8-sig")),
                            input_sha256=digest(saved_input), reference_sha256=digest(saved_ref)))
    write_json(CACHE / "prepared.json", dict(manifest_sha256=digest(MANIFEST), cpu_sha256=digest(CPU_MODEL), entries=entries))
    print(f"Prepared {len(rows)} stock CPU outputs ({sum(len(e['cpu_boxes']) for e in entries)} boxes).", flush=True)


def evaluate(modules, out):
    prepared = json.loads((CACHE / "prepared.json").read_text())
    if prepared["manifest_sha256"] != digest(MANIFEST) or prepared["cpu_sha256"] != digest(CPU_MODEL):
        raise ValueError("Run --prepare again after the dataset or CPU model changes.")
    entries = prepared["entries"]
    records = [{"id": r["id"], "gt": r["gt"]} for r in entries]
    cpu = {r["id"]: r["cpu_boxes"] for r in entries}
    base_scores = evaluate_predictions(records, cpu, score_threshold=0.50)["fixed"]
    with tempfile.TemporaryDirectory(dir=CACHE) as temp:
        out_tensor = Path(temp) / "output.npy"
        out_win = win(out_tensor)
        cache_win = win(CACHE)
        device_dump = subprocess.check_output([RUNNER, "--dump_devices=vulkan"], text=True, stderr=subprocess.STDOUT)
        if "NVIDIA GeForce RTX 2080 SUPER" not in device_dump:
            raise RuntimeError("Could not find RTX 2080 SUPER")
        gpu_block = next(block for block in device_dump.split("# --device=") if "\nname: NVIDIA GeForce RTX 2080 SUPER\n" in block)
        gpu_uri = gpu_block.splitlines()[0].strip()
        report = dict(device="NVIDIA GeForce RTX 2080 SUPER", vulkan_uri=gpu_uri, cpu_stock_sha256=prepared["cpu_sha256"],
                      manifest_sha256=prepared["manifest_sha256"], image_selection="24 equally spaced entries in frozen 500-image manifest",
                      pixel_mask_threshold=0.30, box_score_threshold=0.50, atol=1e-4, rtol=1e-4,
                      image_count=len(entries), pixel_count=192*320*len(entries), cpu_box_count=sum(map(len,cpu.values())),
                      stock_fixed_scores=base_scores, variants={})
        for module in modules:
            print("Checking", module, flush=True)
            per_image, predicted = {}, {}
            cmd = [RUNNER, "--device="+gpu_uri, "--module="+win(module), "--function=dbnet"]
            for r in entries:
                image_id = r["id"]
                inp = CACHE / (image_id+".f32")
                ref = CACHE / (image_id+".npy")
                if digest(inp) != r["input_sha256"] or digest(ref) != r["reference_sha256"]:
                    raise ValueError(f"Cache changed: {image_id}")
                subprocess.run(cmd + ["--input=1x3x192x320xf32=@"+cache_win+"/"+inp.name,"--output=@"+out_win],
                               check=True,stdout=subprocess.DEVNULL)
                a = np.load(out_tensor)
                if a.shape != (1,192,320) or a.dtype != np.float32 or not np.isfinite(a).all():
                    raise ValueError("Invalid output for "+image_id)
                vh,vw = r["meta"]["resized_hw"]
                boxes,_ = extract_boxes(a[0,:vh,:vw], r["meta"])
                predicted[image_id] = boxes
                per_image[image_id] = dict(differences(a[0],np.load(ref)),box_match=compare_boxes(cpu[image_id],boxes))
            scores = evaluate_predictions(records,predicted,score_threshold=0.50)["fixed"]
            checks = list(per_image.values())
            ious = [c["box_match"]["minimum_iou"] for c in checks if c["box_match"]["minimum_iou"] is not None]
            summary = dict(max_abs=max(c["max_abs"] for c in checks), mask_flips=sum(c["mask_flips"] for c in checks),
                           outside_tolerance=sum(c["outside_tolerance"] for c in checks),
                           images_with_box_mismatch=sum(c["box_match"]["status"]!="PASS" for c in checks),
                           minimum_matched_iou=min(ious,default=None), fixed_scores=scores)
            report["variants"][module.stem] = dict(module=str(module.resolve()),sha256=digest(module),summary=summary,images=per_image)
            write_json(out,report)
            print(json.dumps({module.stem:summary}),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    args_group=p.add_mutually_exclusive_group(required=True)
    args_group.add_argument("--prepare",action="store_true")
    args_group.add_argument("--modules",type=Path,nargs="+")
    p.add_argument("--output",type=Path,default=HERE/"quality24.json")
    args=p.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    if args.prepare:
        prepare()
    else:
        evaluate(args.modules,args.output)

