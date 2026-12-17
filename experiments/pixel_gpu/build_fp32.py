"""Build matched Pixel Vulkan modules from the frozen FP32 DBNet export."""
import argparse
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from legalize_grid import remap, validate_module
from phase_conv import rewrite


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="FP32 StableHLO export with entry point dbnet")
    parser.add_argument("out", type=Path)
    parser.add_argument("--compiler", default="iree-compile")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory() as work:
        work = Path(work)
        direct = work / "direct.mlir"
        rewrite(args.source, direct)
        for name, source in [("baseline", args.source), ("direct", direct)]:
            targets = work / "targets.mlir"
            subprocess.run([args.compiler, source, "--iree-hal-target-backends=vulkan-spirv",
                            "--iree-global-opt-use-im2col-for-convs", "--compile-to=executable-targets",
                            "-o", targets], check=True)
            bounded, _ = remap(targets.read_text())
            targets.write_text(bounded)
            model = args.out / (name + ".vmfb")
            subprocess.run([args.compiler, targets, "--compile-from=executable-targets",
                            "--iree-hal-target-backends=vulkan-spirv", "-o", model],
                           check=True)
            launches = validate_module(args.compiler, model)
            print(f"{model}: {len(launches)} verified Vulkan launches")


if __name__ == "__main__":
    main()
