"""Compile one Pixel experiment target with the CS 521 pinned compiler in WSL."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
KIT = HERE.parent
MODELS = KIT / "rtx-optimization"
ROOT = Path.home() / "workspaces/cs521-dbnet-cpu-traces"
COMPILER = ROOT.parent / "cs521-scene-text/.venv/bin/iree-compile"
SOFTWARE = KIT / "software-vulkan/mesa-sg8"
BEST = "s2-neck-s3-stage4-phase"

def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("width", type=int, choices=(8, 32, 128))
    parser.add_argument("models", nargs="+", choices=("stock","stage4-phase",BEST))
    args = parser.parse_args()
    profile = json.loads((SOFTWARE / "verification.json").read_text())
    opt = json.loads((MODELS / "s2-build.json").read_text())
    version = subprocess.check_output([COMPILER, "--version"], text=True).strip()
    assert version == opt["compiler"]
    flag = (SOFTWARE / "iree-target-sg8.txt").read_text().strip().replace("subgroup_size_choices = [8]", f"subgroup_size_choices = [{args.width}]")
    folder = HERE / f"sg{args.width}"
    folder.mkdir(exist_ok=True)
    (folder / "compiler-flag.txt").write_text(flag + "\n")
    for name in args.models:
        target = folder / (name + ".vmfb")
        with tempfile.TemporaryDirectory(prefix="cs521-pixel-width-") as temp:
            if name == BEST:
                src_before = Path(opt["input_source"])
                helper = ROOT / "experiments/cpu_dispatch/conv_gemm.py"
                assert sha(src_before) == opt["source_sha256"] and sha(helper) == opt["helper_sha256"]
                sys.dont_write_bytecode = True
                sys.path.insert(0,str(helper.parent))
                from conv_gemm import Region, rewrite
                sites = tuple(tuple(s) for s in opt["sites"])
                source = Path(temp) / (BEST + ".mlir")
                source.write_text(rewrite(src_before.read_text(), Region(128,128,24,40,sites)))
                expected = opt["transformed_sha256"]
            else:
                meta = profile["variants"][name]
                source = Path(meta["source_path"])
                expected = meta["source_sha256"]
            assert sha(source) == expected
            rec = folder / (name + ".json")
            if rec.exists() and target.exists():
                saved = json.loads(rec.read_text())
                if saved["source_sha256"] == expected and saved["flags"] == [flag] and sha(target) == saved["module_sha256"]:
                    print("Ready", target, flush=True)
                    continue
                raise ValueError(f"Existing artifact disagrees with recipe: {target}")
            compiled = folder / (name + ".partial")
            subprocess.run([COMPILER, source, flag, "-o", compiled],check=True)
            info = dict(model=name, compiler=version, flags=[flag], source_sha256=expected,
                        module_sha256=sha(compiled), reproduction=f"python3 build.py {args.width} {name}")
            compiled.replace(target)
            rec.write_text(json.dumps(info,indent=2)+"\n")
            print("Ready",target,info["module_sha256"],flush=True)

if __name__ == "__main__":
    main()

