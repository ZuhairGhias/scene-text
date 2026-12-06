"""Build matched generic ARM64 bundles using the official 0.3.0 APK packager."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from android_pack import FLAGS, INPUT_SHA256, REFERENCE_SHA256, digest, verify_bundle, verify_module
from build import RECIPES, SOURCE_SHA


REVISION = "89ece87b89852100c0a4ac3d515e14842d090967"
PACKAGER_BLOB_SHA1 = "691ca61447c5523b80a169b250b3e1957ac9bae6"
VALIDATED = ("stock", "stage4", "phase", "stage4-phase")


def package(fixture, results, compiler, packager, variants):
    if REVISION not in subprocess.check_output([compiler, "--version"], text=True):
        raise ValueError("Select the IREE compiler pinned to the 0.3.0 APK")
    script = packager.read_bytes()
    git_blob = f"blob {len(script)}\0".encode() + script
    if hashlib.sha1(git_blob).hexdigest() != PACKAGER_BLOB_SHA1:
        raise ValueError("Select android_benchmark_apk/tools/package_model.py from commit 80ad5d4")
    original = fixture / "android-knob0.mlir"
    for path, expected in [(original, SOURCE_SHA), (fixture / "input.f32", INPUT_SHA256),
                           (fixture / "reference.f32", REFERENCE_SHA256)]:
        if digest(path) != expected:
            raise ValueError(f"Unexpected file checksum: {path}")
    destination = results / "android313"
    destination.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=destination) as temp:
        build = Path(temp)
        for variant in dict.fromkeys(variants):
            graph, extra_flags = RECIPES[variant]
            source = original if graph == "stock" else results / f"{graph}.mlir"
            flags = [*FLAGS, *extra_flags]
            binary = build / f"{variant}.vmfb"
            subprocess.run([compiler, source, *flags, "-o", binary], check=True)
            verify_module(binary)
            metadata = {
                "compiler_revision": REVISION, "flags": flags, "graph_rewrite": graph,
                "control_source_mlir_sha256": SOURCE_SHA, "source_mlir_sha256": digest(source),
                "fixture_input_sha256": INPUT_SHA256, "fixture_reference_sha256": REFERENCE_SHA256,
            }
            settings = build / f"{variant}.json"
            settings.write_text(json.dumps(metadata, indent=2) + "\n")
            archive = build / f"dbnet-{variant}-arm64-v8a.zip"
            subprocess.run([sys.executable, packager, binary, "--abi", "arm64-v8a",
                            "--name", f"DBNet FP32 {variant}", "--variant", f"{variant}-fp32",
                            "--fixture", "dbnet-small-v1", "--compilation-json", settings,
                            "--output", archive], check=True)
            manifest = verify_bundle(archive)
            if manifest["runtime_revision"] != REVISION or manifest["compilation_settings"] != metadata:
                raise ValueError(f"Revision or compilation settings mismatch: {archive}")
            archive.replace(destination / archive.name)
            print(f"{digest(destination / archive.name)}  {archive.name}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", required=True, type=Path)
    parser.add_argument("--results", required=True, type=Path)
    parser.add_argument("--compiler", required=True, type=Path)
    parser.add_argument("--packager", type=Path, help="Official v0.3.0 package_model.py")
    parser.add_argument("variants", nargs="+", choices=VALIDATED)
    args = parser.parse_args()
    packager = args.packager or args.results / "android313" / "package_model.py"
    package(args.fixture, args.results, args.compiler, packager, args.variants)
