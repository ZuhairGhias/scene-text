"""Run the CS 521 DBNet fixture on one physical Pixel. Uses only Python and adb."""
import argparse
import atexit
import array
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
import statistics
import subprocess
import sys

HERE = Path(__file__).resolve().parent
SHAPE = "1x3x192x320xf32"
FIXTURE_HASHES = {
    "input.f32": "4aa3aaac2ca701c0527c3fd629f15566dab856f86fcb71f9536007f01b1d5bb0",
    "reference.f32": "05b2470ac735b676cd27cc7fcce46b6f6888070edf9b858d68e00fb979cce085",
}
MASK_THRESHOLD = array.array("f", [0.3])[0]
OPTIMIZED = "s2-neck-s3-stage4-phase"


def run(args, timeout=180):
    process = subprocess.run(args, capture_output=True, text=True, errors="replace", timeout=timeout)
    if process.returncode:
        raise RuntimeError(f"{' '.join(str(arg) for arg in args)}\n{process.stdout}\n{process.stderr}")
    return process.stdout


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def compare(output, reference):
    def floats(path):
        raw = path.read_bytes()
        if len(raw) != 192 * 320 * 4:
            raise ValueError(f"{path.name}: expected 61440 float32 values, got {len(raw)} bytes")
        result = array.array("f")
        result.frombytes(raw)
        if sys.byteorder != "little":
            result.byteswap()
        return result

    max_abs = 0.0
    nonfinite = violations = flips = 0
    for a, b in zip(floats(output), floats(reference)):
        if not (math.isfinite(a) and math.isfinite(b)):
            nonfinite += 1
            continue
        diff = abs(a - b)
        max_abs = max(max_abs, diff)
        violations += diff > 0.0001 + 0.0001 * abs(b)
        flips += (a > MASK_THRESHOLD) != (b > MASK_THRESHOLD)
    return {"max_abs_finite": max_abs, "nonfinite": nonfinite, "outside_tolerance": violations,
            "mask_pixels_changed": flips, "pass": nonfinite == violations == flips == 0}


def hardware_device(details):
    devices = []
    for block in re.split(r"(?m)^# --device=", details)[1:]:
        uri = block.splitlines()[0].strip()
        props = dict(re.findall(r"(?m)^([a-z_]+): ([^\r\n]+)", block))
        if props.get("type") in {"integrated-gpu", "discrete-gpu"}:
            if not re.fullmatch(r"vulkan://GPU-[0-9a-fA-F-]+", uri):
                raise ValueError(f"Unexpected physical Vulkan device URI: {uri}")
            devices.append({"uri": uri, **{k: props.get(k) for k in ("type", "name", "vendor_id", "device_id", "driver", "api")}})
    if len(devices) != 1:
        raise RuntimeError(f"Expected one physical GPU, found {len(devices)}. See vulkan-device.txt.")
    return devices[0]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--serial", help="ADB serial or paired Wi-Fi address, if more than one Pixel is present")
    p.add_argument("--optimized", action="store_true", help="compare stock, stage4-phase and the RTX-winning portable model")
    p.add_argument("--gpu-only", action="store_true", help="omit the two-worker CPU control")
    p.add_argument("--rounds", type=int, default=4, choices=range(1, 13), metavar="1..12")
    args = p.parse_args()
    gpu_variants = ["stock", "stage4-phase", OPTIMIZED] if args.optimized else ["stock", "stage4", "stage4-phase"]
    modules = {v: HERE / (v + ".vmfb") for v in gpu_variants}
    if args.optimized:
        modules[OPTIMIZED] = HERE / "rtx-optimization" / (OPTIMIZED + ".vmfb")
    if not args.gpu_only:
        modules["stock-cpu"] = HERE / "android-stock-cpu.vmfb"
    variants = list(modules)
    binaries = ["iree-run-module", "iree-benchmark-module"]
    # This Pixel exposes cached, noncoherent Vulkan memory. Use the verified
    # runner that flushes mapped uploads and invalidates mapped readbacks.
    runners = HERE / "pixel-targets" / "runtime-flush"
    runtime_build = json.loads((runners / "build.json").read_text(encoding="utf-8"))
    payload = [*(runners / b for b in binaries), *modules.values(), HERE / "input.f32"]
    hashes = {path.name: sha256(path) for path in [*payload, HERE / "reference.f32"]}
    if any(hashes[name] != runtime_build["binaries"][name] for name in binaries):
        raise ValueError("Runtime hash mismatch. Check pixel-targets/runtime-flush/build.json.")
    if any(hashes[name] != digest for name, digest in FIXTURE_HASHES.items()):
        raise ValueError("Fixture hash mismatch. Use the original DBNet input and reference.")
    listing = run(["adb", "devices", "-l"])
    serial = args.serial
    if not serial:
        pixels = [line.split()[0] for line in listing.splitlines() if "model:Pixel_10_Pro" in line.split()
                  and len(line.split()) > 1 and line.split()[1] == "device"]
        if len(pixels) != 1:
            raise RuntimeError(f"Connect and authorize one Pixel 10 Pro, or supply --serial.\n{listing}")
        serial = pixels[0]
    adb = ["adb", "-s", serial]

    def shell(*command):
        return run([*adb, "shell", *command])

    if shell("getprop", "ro.product.model").strip() != "Pixel 10 Pro":
        raise RuntimeError("Selected Android device did not identify as Pixel 10 Pro.")
    if shell("getprop", "ro.kernel.qemu").strip() == "1":
        raise RuntimeError("An emulator was selected. This measurement requires the physical Pixel.")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    out = HERE / "pixel-results" / stamp
    out.mkdir(parents=True)
    remote = "/data/local/tmp/cs521-dbnet-gpu-" + stamp
    shell("mkdir", remote)
    remote_files = [*(path.name for path in payload), *(v + ".f32" for v in variants),
                    *(f"round-{r+1}-{v}.json" for r in range(args.rounds) for v in variants)]

    def cleanup():
        try:
            run([*adb, "shell", "rm", "-f", *(remote + "/" + name for name in remote_files)], timeout=10)
            run([*adb, "shell", "rmdir", remote], timeout=10)
        except (RuntimeError, OSError, subprocess.TimeoutExpired):
            print(f"Device cleanup incomplete. Temporary files are under {remote}.", file=sys.stderr)

    atexit.register(cleanup)
    print(f"Results: {out}", flush=True)
    for path in payload:
        run([*adb, "push", str(path), remote + "/" + path.name])
    shell("chmod", "755", *(remote + "/" + name for name in binaries))
    drivers = shell(remote + "/iree-run-module", "--list_drivers")
    devices = shell(remote + "/iree-run-module", "--list_devices=vulkan")
    details = shell(remote + "/iree-run-module", "--dump_devices=vulkan")
    (out / "vulkan-device.txt").write_text(details, encoding="utf-8")
    gpu = hardware_device(details)
    print(f"Using {gpu['name']} ({gpu['driver']}, {gpu['uri']})", flush=True)
    if "vulkan://" not in devices:
        raise RuntimeError(f"No Vulkan device was enumerated.\n{drivers}\n{devices}")

    def thermal(name):
        try:
            message = shell("dumpsys", "thermalservice")
        except RuntimeError as exc:
            message = str(exc)
        (out / name).write_text(message, encoding="utf-8")

    metadata = {"variants": variants, "model": "Pixel 10 Pro", "build": shell("getprop", "ro.build.fingerprint").strip(),
                "abi": shell("getprop", "ro.product.cpu.abi").strip(), "runtime_revision": runtime_build["source_revision"],
                "runtime_patch": "pixel-targets/runtime-flush/changes.patch",
                "drivers": drivers, "vulkan_devices": devices, "selected_gpu": gpu, "sha256": hashes, "remote_dir": remote,
                "timing": "fresh process per model per round; 12 sequential single-invocation real-time samples; discard first 2",
                "quality": {}, "rounds_ms": []}
    save(out / "summary.json", metadata)
    thermal("thermal-before.txt")

    def flags(variant):
        device = "local-task" if variant == "stock-cpu" else gpu["uri"]
        flags = ["--device=" + device, "--module=" + remote + "/" + modules[variant].name,
                 "--function=dbnet", "--input=" + SHAPE + "=@" + remote + "/input.f32"]
        if variant == "stock-cpu":
            flags += ["--task_topology_group_count=2"]
        return flags

    for variant in variants:
        file = variant + ".f32"
        try:
            shell(remote + "/iree-run-module", *flags(variant), "--output=@" + remote + "/" + file)
            run([*adb, "pull", remote + "/" + file, str(out / file)])
            quality = compare(out / file, HERE / "reference.f32")
        except (RuntimeError, ValueError) as exc:
            quality = {"pass": False, "error": str(exc)}
        metadata["quality"][variant] = quality
        print(f"{variant} fixture: {quality}", flush=True)
        save(out / "summary.json", metadata)
    eligible = [v for v in variants if metadata["quality"][v]["pass"]]
    if "stock" not in eligible:
        raise RuntimeError("GPU stock failed the frozen fixture. See summary.json; comparisons stopped.")
    # Four-model Williams design balances position and immediate-predecessor effects.
    sequence = [0, 1, 3, 2] if len(eligible) == 4 else list(range(len(eligible)))
    for index in range(args.rounds):
        order = [eligible[(n + index) % len(eligible)] for n in sequence]
        row = {}
        metadata["rounds_ms"].append(row)
        for variant in order:
            stem = f"round-{index+1}-{variant}"
            path = remote + "/" + stem + ".json"
            shell(remote + "/iree-benchmark-module", *flags(variant), "--batch_size=1", "--batch_concurrency=1",
                  "--benchmark_min_time=1x", "--benchmark_repetitions=12",
                  "--benchmark_out_format=json", "--benchmark_out=" + path)
            local = out / (stem + ".json")
            run([*adb, "pull", path, str(local)])
            records = json.loads(local.read_text(encoding="utf-8"))["benchmarks"]
            factors = {"ns": 1e-6, "us": 1e-3, "ms": 1.0, "s": 1000.0}
            samples = [r["real_time"] * factors[r["time_unit"]] for r in records if r.get("run_type") == "iteration"]
            if len(samples) != 12 or any(not math.isfinite(t) or t <= 0 for t in samples):
                raise RuntimeError(f"Expected twelve valid real-time samples in {local}")
            row[variant] = samples
            print(f"Round {index+1} {variant}: {statistics.median(samples[2:]):.2f} ms", flush=True)
            save(out / "summary.json", metadata)
    thermal("thermal-after.txt")
    metadata["median_of_round_medians_ms"] = {
        v: statistics.median(statistics.median(row[v][2:]) for row in metadata["rounds_ms"]) for v in eligible}
    save(out / "summary.json", metadata)
    print(json.dumps(metadata["median_of_round_medians_ms"], indent=2))
    print("Reports:", out)
    if len(eligible) != len(variants):
        raise SystemExit("Some candidates failed correctness and were excluded from timing. See summary.json.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError, ValueError, subprocess.TimeoutExpired) as exc:
        raise SystemExit(str(exc))

