"""Package DBNet FP32 compiler experiments for the course's Android benchmark APK."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
import zipfile

from build import RECIPES


REVISION = "e4a3b0405d7d23554da26403658d0e8c3c5ecf25"
STOCK_ARCHIVE = "dbnet-small-approxmlir-knob0-fp32-arm64-v8a.zip"
STOCK_ARCHIVE_SHA256 = "3c836b955eee022fba00768f7b821bbec0a9c87d80d27e32dc3b7cb3a9278c89"
SOURCE_SHA256 = "14b5aa24ab4d3a4bf5bfac9bc133ac3f549e8d6e80d5f43aa37a1beeb3050627"
INPUT_SHA256 = "4aa3aaac2ca701c0527c3fd629f15566dab856f86fcb71f9536007f01b1d5bb0"
REFERENCE_SHA256 = "05b2470ac735b676cd27cc7fcce46b6f6888070edf9b858d68e00fb979cce085"
SIGNATURE = b"sync func @dbnet(%input0: tensor<1x3x192x320xf32>) -> (%output0: tensor<1x192x320xf32>)"
FLAGS = (
    "--iree-hal-target-backends=llvm-cpu",
    "--iree-llvmcpu-target-cpu=generic",
    "--iree-llvmcpu-target-triple=aarch64-none-linux-android29",
)


def digest(path):
    with path.open("rb") as stream:
        h = sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def verify_module(model):
    with zipfile.ZipFile(model) as archive:
        if SIGNATURE not in archive.read("module.fb"):
            raise ValueError("Module has an incompatible DBNet tensor signature")
        libraries = [name for name in archive.namelist() if name.endswith(".so")]
        if not libraries:
            raise ValueError("VMFB contains no embedded ELF executable")
        for name in libraries:
            with archive.open(name) as library:
                header = library.read(20)
            # ELFCLASS64, little-endian, EM_AARCH64 (183).
            if header[:6] != b"\x7fELF\x02\x01" or header[18:20] != b"\xb7\x00":
                raise ValueError(f"Expected a 64-bit ARM ELF file: {name}")


def verify_bundle(path):
    with zipfile.ZipFile(path) as archive:
        if sorted(archive.namelist()) != ["manifest.json", "model.vmfb"]:
            raise ValueError(f"Invalid bundle members in {path}")
        manifest = json.loads(archive.read("manifest.json"))
        with archive.open("model.vmfb") as model:
            if sha256(model.read()).hexdigest() != manifest["model_sha256"]:
                raise ValueError(f"Model checksum mismatch in {path}")
    return manifest


def package(fixture, results, compiler, variants):
    version = subprocess.check_output([compiler, "--version"], text=True)
    if REVISION not in version:
        raise ValueError(f"The benchmark APK requires IREE revision {REVISION}")
    known_files = {
        "input.f32": INPUT_SHA256,
        "reference.f32": REFERENCE_SHA256,
        "android-knob0.mlir": SOURCE_SHA256,
        STOCK_ARCHIVE: STOCK_ARCHIVE_SHA256,
    }
    for name, expected in known_files.items():
        if digest(fixture / name) != expected:
            raise ValueError(f"Unexpected Pixel control or fixture: {name}")
    stock = fixture / STOCK_ARCHIVE
    manifest = verify_bundle(stock)
    if manifest["runtime_revision"] != REVISION or manifest["compilation_settings"]["flags"] != list(FLAGS):
        raise ValueError("Original Android package settings disagree with this target")
    destination = results / "android"
    destination.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=destination) as build_dir:
        build = Path(build_dir)
        for variant in dict.fromkeys(["stock", *variants]):
            graph, extra_flags = RECIPES[variant]
            output = destination / f"dbnet-{variant}-arm64-v8a.zip"
            candidate = build / output.name
            if variant == "stock":
                shutil.copyfile(stock, candidate)
            else:
                source = fixture / "android-knob0.mlir" if graph == "stock" else results / f"{graph}.mlir"
                model = build / f"{variant}.vmfb"
                flags = [*FLAGS, *extra_flags]
                subprocess.run([compiler, source, *flags, "-o", model], check=True)
                verify_module(model)
                settings = dict(manifest["compilation_settings"], source_mlir_sha256=digest(source),
                                control_source_mlir_sha256=SOURCE_SHA256, graph_rewrite=graph, flags=flags)
                descriptor = dict(manifest, name=f"DBNet FP32 {variant}", variant=f"{variant}-fp32",
                                  model_sha256=digest(model), compilation_settings=settings)
                with zipfile.ZipFile(candidate, "w", zipfile.ZIP_DEFLATED, compresslevel=3) as archive:
                    archive.writestr("manifest.json", json.dumps(descriptor, indent=2))
                    archive.write(model, "model.vmfb")
            verify_bundle(candidate)
            candidate.replace(output)
            print(f"{digest(output)}  {output}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", required=True, type=Path, help="Original CS 521 Pixel fixture cache")
    parser.add_argument("--results", required=True, type=Path, help="Directory containing variant.mlir files")
    parser.add_argument("--compiler", required=True, type=Path, help="IREE 3.11 iree-compile executable")
    parser.add_argument("variants", nargs="+", choices=list(RECIPES), help="Experiment names to package")
    args = parser.parse_args()
    package(args.fixture, args.results, args.compiler, args.variants)
