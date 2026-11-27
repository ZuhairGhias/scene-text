"""Run the stock FP32 DBNet CPU/Vulkan experiment on Android through ADB."""

import argparse
from contextlib import contextmanager
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
from tempfile import mkdtemp
from time import monotonic, sleep
from zipfile import BadZipFile, ZipFile


ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "artifacts" / "android-fp32"
TOOLS = ROOT / "artifacts" / "iree-android-vulkan" / "tools"
WEIGHTS = ROOT / "models" / "dbnet_resnet18_weights.npz"
FIXTURE = "android_benchmark_apk/assets/fixtures"
INPUT_SHAPE = (1, 3, 192, 320)
OUTPUT_SHAPE = (1, 192, 320)
TOLERANCE = 1e-4
DRIVERS = {"cpu": "local-task", "vulkan": "vulkan"}
TARGETS = {
    "cpu": [
        "--iree-hal-target-device=local",
        "--iree-hal-local-target-device-backends=llvm-cpu",
        "--iree-llvmcpu-target-cpu=generic",
        "--iree-llvmcpu-target-triple=aarch64-none-linux-android29",
    ],
    "vulkan": ["--iree-hal-target-device=vulkan"],
}


def run(*command, capture=False, check=True, **kwargs):
    return subprocess.run(command, check=check, text=True, capture_output=capture, **kwargs)


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def file_sha256(path):
    with path.open("rb") as data:
        return file_digest(data, "sha256").hexdigest()


def new_output(prefix):
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    folder = Path(mkdtemp(prefix=prefix + "-", dir=ARTIFACTS))
    print(f"Artifacts: {folder}", flush=True)
    return folder


def compiler(*args, capture=False):
    name = "iree-compile.exe" if os.name == "nt" else "iree-compile"
    return run(Path(sys.executable).with_name(name), *args, capture=capture)


def read_fixture(source_zip):
    import numpy as np

    with ZipFile(source_zip) as source:
        metadata = json.loads(source.read(f"{FIXTURE}/metadata.json"))
        if metadata.get("fixture_id") != "dbnet-small-v1":
            raise ValueError("Expected the dbnet-small-v1 Android fixture.")
        if tuple(metadata["input_shape"]) != INPUT_SHAPE or metadata["precision"] != "float32":
            raise ValueError("Unexpected fixture input shape or precision.")
        image = source.read(f"{FIXTURE}/input.f32")
        reference = source.read(f"{FIXTURE}/reference.f32")

    for name, data in (("input", image), ("reference", reference)):
        if sha256(data).hexdigest() != metadata[f"{name}_sha256"]:
            raise ValueError(f"Fixture {name} does not match its recorded checksum.")
    return (
        np.frombuffer(image, dtype="<f4").reshape(INPUT_SHAPE),
        np.frombuffer(reference, dtype="<f4").reshape(OUTPUT_SHAPE),
        metadata,
    )


def prepare(args):
    if not args.weights.is_file():
        raise ValueError("Weights are missing. Run the model setup commands in the runbook.")

    os.environ["JAX_PLATFORMS"] = "cpu"
    sys.path.insert(0, str(ROOT / "approxmlir"))
    import numpy as np
    from dbnet_jax import dbnet, load_weights
    from iree_utils import export_mlir

    image, reference, metadata = read_fixture(args.fixture_zip)
    weights = load_weights(args.weights)
    output = new_output("prepared")
    np.save(output / "input.npy", image)
    np.save(output / "reference.npy", reference)

    mlir = output / "dbnet.mlir"
    mlir.write_text(export_mlir(lambda x: dbnet(x, weights), image), encoding="utf-8")
    compile_flags = {backend: ["--iree-input-type=stablehlo", *flags]
                     for backend, flags in TARGETS.items()}
    for backend, flags in compile_flags.items():
        compiler(mlir, *flags, "-o", output / f"{backend}.vmfb")

    write_json(output / "manifest.json", {
        "compiler": compiler("--version", capture=True).stdout.strip(),
        "fixture": metadata,
        "weights_sha256": file_sha256(args.weights),
        "compile_flags": compile_flags,
        "sha256": {path.name: file_sha256(path)
                   for path in output.iterdir()},
    })
    print(f"Prepared both backends. Use --prepared {shlex.quote(str(output))}.")


class Android:
    def __init__(self, adb, tools):
        self.adb = adb
        self.tools = tools

    def shell(self, *args, cwd=None, **kwargs):
        command = shlex.join(args)
        if cwd:
            command = f"cd {shlex.quote(cwd)} && {command}"
        return run(self.adb, "shell", "-T", command, **kwargs)

    @contextmanager
    def stage(self, files, *tool_names):
        tools = [self.tools / name for name in tool_names]
        for path in [*files, *tools]:
            if not path.is_file():
                raise ValueError(f"Missing {path}. See docs/android-vulkan-fp32.md for setup.")
        remote = self.shell("mktemp", "-d", "/data/local/tmp/cs521-fp32.XXXXXXXX",
                            capture=True).stdout.strip()
        if not re.fullmatch(r"/data/local/tmp/cs521-fp32\.[a-zA-Z0-9]+", remote):
            raise ValueError(f"Unexpected Android working directory: {remote!r}")
        try:
            run(self.adb, "push", *files, *tools, f"{remote}/")
            self.shell("chmod", "755", *tool_names, cwd=remote)
            yield remote
        finally:
            self.shell("rm", "-rf", remote, check=False)

    def pull(self, remote, name, output):
        run(self.adb, "pull", f"{remote}/{name}", output / name)


def smoke(args):
    output = new_output("smoke")
    run(sys.executable, ROOT / "scripts" / "smoke_test.py")
    host_smoke = ROOT / "artifacts" / "smoke"
    module = output / "add_relu.vmfb"
    compiler(host_smoke / "add_relu.mlir", *TARGETS["vulkan"], "-o", module)
    device = Android(args.adb, args.tools_dir)
    with device.stage([module, host_smoke / "x.npy", host_smoke / "bias.npy"],
                      "iree-run-module") as remote:
        device.shell("./iree-run-module", "--list_devices=vulkan", cwd=remote)
        device.shell("./iree-run-module", "--device=vulkan", "--module=add_relu.vmfb",
                     "--function=setup_add_relu", "--input=@x.npy", "--input=@bias.npy",
                     "--expected_output=1x4xf32=0,1,0,8", cwd=remote)
    print("PASS: Android Vulkan addition/ReLU smoke test.")


def verify_prepared(folder, names):
    manifest_path = folder / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for name in names:
        if file_sha256(folder / name) != manifest["sha256"][name]:
            raise ValueError(f"{name} does not match its prepared checksum.")
    return manifest


def module_args(backend):
    return (f"--device={DRIVERS[backend]}", f"--module={backend}.vmfb",
            "--function=main", "--input=@input.npy")


def benchmark(args):
    import numpy as np

    prepared = args.prepared
    names = ["input.npy", "reference.npy", "cpu.vmfb", "vulkan.vmfb"]
    manifest = verify_prepared(prepared, names)
    reference = np.load(prepared / "reference.npy", allow_pickle=False)
    order = ("vulkan", "cpu") if args.gpu_first else ("cpu", "vulkan")
    device = Android(args.adb, args.tools_dir)
    output = new_output("benchmark")
    tools = ("iree-run-module", "iree-benchmark-module")
    files = [prepared / name for name in names if name != "reference.npy"]
    write_json(output / "manifest.json", {
        **manifest,
        "order": order,
        "repetitions": args.repetitions,
        "android": device.shell("getprop", "ro.build.fingerprint", capture=True).stdout.strip(),
        "tool_sha256": {name: file_sha256(device.tools / name)
                        for name in tools},
    })
    with device.stage(files, *tools) as remote:
        for backend in order:
            name = f"{backend}-output.npy"
            device.shell("./iree-run-module", *module_args(backend), f"--output=@{name}",
                         cwd=remote)
            device.pull(remote, name, output)
        for backend in order:
            actual = np.load(output / f"{backend}-output.npy", allow_pickle=False)
            np.testing.assert_allclose(actual, reference, rtol=TOLERANCE, atol=TOLERANCE,
                                       equal_nan=False, strict=True, err_msg=backend)
            print(f"{backend}: reference check passed", flush=True)
        for backend in order:
            result = device.shell(
                "./iree-benchmark-module", *module_args(backend),
                f"--benchmark_repetitions={args.repetitions}", "--benchmark_format=json",
                cwd=remote, capture=True, check=False,
            )
            (output / f"{backend}-timing.json").write_text(result.stdout, encoding="utf-8")
            (output / f"{backend}-benchmark.log").write_text(result.stderr, encoding="utf-8")
            result.check_returncode()
            rows = json.loads(result.stdout)["benchmarks"]
            if not rows or any(row.get("error_occurred") for row in rows):
                raise ValueError(f"No successful {backend} timing results. Check {output}.")
    print(f"Validated CPU and Vulkan. Timing JSON is in {output}.")


def trace_config(duration, service_state):
    gpu_sources = sorted(set(re.findall(
        r"^\s*(gpu\.renderstages(?:\.[\w.-]+)?)\s", service_state, flags=re.MULTILINE,
    )))
    config = f"""duration_ms: {duration * 1000}
buffers {{ size_kb: 32768 fill_policy: RING_BUFFER }}
data_sources {{ config {{
  name: "linux.ftrace"
  ftrace_config {{
    ftrace_events: "sched/sched_switch"
    ftrace_events: "sched/sched_waking"
    ftrace_events: "power/cpu_frequency"
    ftrace_events: "power/gpu_frequency"
  }}
}} }}
data_sources {{ config {{
  name: "linux.process_stats"
  process_stats_config {{ scan_all_processes_on_start: true }}
}} }}
"""
    for name in gpu_sources:
        config += f'data_sources {{ config {{ name: "{name}" }} }}\n'
    return config


def trace(args):
    backend = args.backend
    prepared = args.prepared
    names = ["input.npy", f"{backend}.vmfb"]
    manifest = verify_prepared(prepared, names)
    device = Android(args.adb, args.tools_dir)
    output = new_output(f"trace-{backend}")
    state = device.shell("perfetto", "--query", capture=True).stdout
    (output / "perfetto-sources.txt").write_text(state, encoding="utf-8")
    config = output / "perfetto.txtpb"
    config.write_text(trace_config(args.duration, state), encoding="utf-8")
    write_json(output / "manifest.json", {**manifest, "traced_backend": backend})
    with device.stage([config, *(prepared / name for name in names)],
                      "iree-run-module") as remote:
        trace_dir = "/data/misc/perfetto-traces"
        name = f"{Path(remote).name}.pftrace"
        trace_path = f"{trace_dir}/{name}"
        started = device.shell("perfetto", "--background-wait", "--txt",
                               "-c", f"{remote}/{config.name}", "-o", trace_path,
                               capture=True)
        pid = started.stdout.strip()
        if not pid.isascii() or not pid.isdecimal() or int(pid) <= 1:
            raise ValueError(f"Unexpected Perfetto PID: {pid!r}. Trace path: {trace_path}")
        started_at = monotonic()
        print(f"Recording {trace_path}", flush=True)
        inference = device.shell("./iree-run-module", *module_args(backend),
                                 "--output=@trace-output.npy", cwd=remote, check=False)
        if monotonic() - started_at >= args.duration:
            print("Trace window may have ended before inference finished. Try a longer capture.",
                  file=sys.stderr)
        deadline = started_at + args.duration + 10
        while device.shell("kill", "-0", pid, capture=True, check=False).returncode == 0:
            if monotonic() >= deadline:
                raise ValueError(f"Perfetto did not finish. Android trace path: {trace_path}")
            sleep(0.25)
        device.pull(trace_dir, name, output)
        if not (output / name).stat().st_size:
            raise ValueError(f"Perfetto wrote an empty trace: {output / name}")
        device.shell("rm", "-f", trace_path, check=False)
        print(f"Trace: {output / name}")
        inference.check_returncode()


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    prep = commands.add_parser("prepare", help="compile one FP32 graph for both targets")
    prep.add_argument("fixture_zip", type=Path)
    prep.add_argument("--weights", type=Path, default=WEIGHTS)
    prep.set_defaults(action=prepare)

    for action, help_text in (
        (smoke, "verify the Android Vulkan addition/ReLU result"),
        (benchmark, "check DBNet outputs and time both backends"),
        (trace, "capture one Android inference with Perfetto"),
    ):
        command = commands.add_parser(action.__name__, help=help_text)
        command.add_argument("--adb", default="adb", help="ADB executable on this host")
        command.add_argument("--tools-dir", type=Path, default=TOOLS,
                             help="directory with the Android IREE runner binaries")
        if action is not smoke:
            command.add_argument("--prepared", required=True, type=Path)
        if action is benchmark:
            command.add_argument("--repetitions", type=int, choices=range(1, 21),
                                 metavar="1-20", default=5)
            command.add_argument("--gpu-first", action="store_true")
        if action is trace:
            command.add_argument("--backend", required=True, choices=DRIVERS)
            command.add_argument("--duration", type=int, choices=range(5, 121),
                                 metavar="5-120", default=20, help="trace seconds")
        command.set_defaults(action=action)

    return parser.parse_args()


def main():
    args = parse_args()
    try:
        args.action(args)
    except subprocess.CalledProcessError as error:
        if error.stderr:
            print(error.stderr.strip(), file=sys.stderr)
        sys.exit(str(error))
    except (AssertionError, BadZipFile, OSError, ValueError, KeyError) as error:
        sys.exit(str(error))


if __name__ == "__main__":
    main()
