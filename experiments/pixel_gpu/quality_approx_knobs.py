"""Score exact GPU model binaries on the frozen 500 images. The VM wrapper amortizes file loading."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

VARIANTS = ("control", "neck", "head", "both", "both-half")
GROUP = 10


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def assemble(compiler, out):
    # Each call receives one image. No batching or changes to the DBNet executable.
    typ = "!vm.ref<!hal.buffer_view>"
    args = ", ".join(f"%x{i}: {typ}" for i in range(GROUP))
    types = ", ".join([typ] * GROUP)
    outputs = ", ".join(f"%y{i}" for i in range(GROUP))
    calls = [f"    %y{i} = vm.call @module.dbnet(%x{i}) : ({typ}) -> {typ}" for i in range(GROUP)]
    lines = ["module {", "vm.module @quality {", f"  vm.import private @module.dbnet(%x: {typ}) -> {typ}",
             "  vm.export @score_group", f"  vm.func @score_group({args}) -> ({types}) {{", *calls,
             f"    vm.return {outputs} : {types}", "  }", "}", "}"]
    path = out / "quality-group.mlir"
    path.write_text("\n".join(lines))
    subprocess.run([compiler, path, "--compile-from=vm", "-o", out/"quality-group.vmfb"], check=True)


def capture(args):
    models, cache = args.out, args.cache
    entries = json.loads((cache/"prepared.json").read_text())["entries"]
    if len(entries) != 500 or len({r["id"] for r in entries}) != 500:
        raise ValueError("Expected all 500 distinct frozen images.")
    for row in entries:
        if sha(cache/(row["id"]+".f32")) != row["input_sha256"]:
            raise ValueError("Input checksum mismatch: "+row["id"])
    for variant in args.variants:
        model = models / (variant+".vmfb")
        if sha(model) != json.loads((models/(variant+"-build.json")).read_text())["module_sha256"]:
            raise ValueError("Model checksum mismatch")
        dest = models/"quality"/variant
        dest.mkdir(parents=True, exist_ok=True)
        if any(dest.iterdir()):
            raise FileExistsError(f"Output directory already contains data: {dest}")
        for start in range(0, len(entries), GROUP):
            chunk = entries[start:start+GROUP]
            filenames = [dest/(r["id"]+".f32") for r in chunk]
            flags = ["--input=1x3x192x320xf32=@"+str(cache/(r["id"]+".f32")) for r in chunk]
            outputs = ["--output=@"+str(path) for path in filenames]
            subprocess.run([args.runner, "--device="+args.device, "--module="+str(model),
                            "--module="+str(models/"quality-group.vmfb"), "--function=score_group", *flags, *outputs],
                           check=True, stdout=subprocess.DEVNULL)
            if start == 0:
                # Verify two different output slots independently against the ordinary entry point.
                for i in (0, GROUP-1):
                    direct = dest/(chunk[i]["id"]+".standalone")
                    subprocess.run([args.runner, "--device="+args.device, "--module="+str(model),
                                    "--function=dbnet", flags[i], "--output=@"+str(direct)], check=True,
                                   stdout=subprocess.DEVNULL)
                    if sha(direct) != sha(filenames[i]):
                        raise ValueError("Group output differs from single invocation")
            if any(f.stat().st_size != 192*320*4 for f in filenames):
                raise ValueError("Unexpected probability map size")
            if (start+GROUP) % 100 == 0:
                print(variant, start+GROUP, flush=True)
        (dest/"capture.json").write_text(json.dumps({"device": args.device, "runner_sha256": sha(args.runner),
            "model_sha256": sha(model), "images": len(entries), "wrapper_sha256": sha(models/"quality-group.vmfb"),
            "manifest_sha256": sha(cache/"prepared.json")}, indent=2))


def score(args):
    sys.path.insert(0, str(args.evaluator))
    if (args.evaluator / "postprocess.py").exists():
        from postprocess import extract_boxes
    else:
        from dbnet import extract_boxes  # Original frozen evaluator layout
    from detector_evaluation import evaluate_predictions
    import cv2
    cv2.setNumThreads(1)
    frozen = json.loads((args.cache/"prepared.json").read_text())
    if sha(args.manifest) != frozen["manifest_sha256"]:
        raise ValueError("Incorrect labeled dataset manifest")
    entries = frozen["entries"]
    manifest = json.loads(args.manifest.read_text())
    if len(entries) != 500 or [(r["id"],r["annotation_sha256"]) for r in entries] != [(r["id"],r["annotation_sha256"]) for r in manifest]:
        raise ValueError("Invalid image IDs or annotations")
    records = [{"id":r["id"], "gt":r["gt"]} for r in entries]
    variants = {}
    control_dir = args.out/"quality"/"control"
    for variant in args.variants:
        dest = args.out/"quality"/variant
        receipt = json.loads((dest/"capture.json").read_text())
        if receipt["model_sha256"] != sha(args.out/(variant+".vmfb")) or receipt["manifest_sha256"] != sha(args.cache/"prepared.json"):
            raise ValueError("Capture provenance mismatch")
        predictions, changes = {}, {}
        for r in entries:
            image = r["id"]
            actual = np.fromfile(dest/(image+".f32"), "<f4").reshape(192,320)
            ref = np.fromfile(control_dir/(image+".f32"), "<f4").reshape(192,320)
            if not np.isfinite(actual).all() or actual.min()<0 or actual.max()>1:
                raise ValueError(f"Invalid probability map: {variant} {image}")
            h,w = r["meta"]["resized_hw"]
            predictions[image] = extract_boxes(actual[:h,:w], r["meta"])[0]
            changes[image] = int(np.count_nonzero((actual>.30)!=(ref>.30)))
        fixed = evaluate_predictions(records, predictions, score_threshold=.50)["fixed"]
        (dest/"predictions.json").write_text(json.dumps(predictions))
        variants[variant] = {"scores":fixed, "polygons":sum(map(len,predictions.values())),
                             "mask_flips":sum(changes.values()), "images_with_mask_flips":sum(v>0 for v in changes.values())}
    result = {"images":500, "pixels_per_variant":500*192*320, "manifest_sha256":frozen["manifest_sha256"],
              "mask_threshold":.30, "score_threshold":.50, "variants":variants}
    (args.out/"quality"/"results.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    for name, options in (("assemble", ["compiler","out"]), ("capture", ["runner","cache","out"]), ("score", ["evaluator","manifest","cache","out"])):
        action = actions.add_parser(name)
        for key in options:
            action.add_argument("--"+key, type=Path, required=True)
        if name != "assemble":
            action.add_argument("--variants", nargs="+", choices=VARIANTS, default=VARIANTS)
        if name=="capture":
            action.add_argument("--device", required=True)
    args = parser.parse_args()
    if args.action=="assemble":
        assemble(args.compiler, args.out)
    elif args.action=="capture":
        capture(args)
    else:
        score(args)
