"""Build the same arm64 paired timing runner for the larger, fixed output buffer."""
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

out = Path(__file__).resolve().parent
kit = out.parent
tools = kit / "pixel-fp16/tools"
body = (tools / "paired-verified-body.inc").read_text()
build = (tools / "build_paired_verified.py").read_text()
old_size = "#define PAIR_NBYTES (192u*320u*4u)"
assert body.count(old_size) == 1
with tempfile.TemporaryDirectory(prefix="cs521-large-paired-") as tmp:
    tmp = Path(tmp)
    (tmp / "paired-verified-body.inc").write_text(body.replace(old_size, "#define PAIR_NBYTES (384u*640u*4u)"))
    for old, new in [
        ("here.parent/'quality/flush-libs'", repr((kit / "pixel-fp16/quality/flush-libs").as_posix())),
        ("here.parents[1]/'pixel-targets/runtime-flush/build.json'", repr((kit / "pixel-targets/runtime-flush/build.json").as_posix())),
    ]:
        assert build.count(old) == 1
        build = build.replace(old, "Path(" + new + ")")
    script = tmp / "build_paired_verified.py"
    script.write_text(build)
    subprocess.run([sys.executable, script], check=True)
    target = out / "paired-large"
    shutil.copyfile(tmp / "paired-runner-verified", target)
    receipt = json.loads((tmp / "paired-runner-verified.json").read_text())
    receipt["output_shape"] = [1, 384, 640]
    receipt["original_body_sha256"] = hashlib.sha256((tools / "paired-verified-body.inc").read_bytes()).hexdigest()
    receipt["adjustment"] = "Only the expected output byte count changes in the native runner."
    (out / "paired-large.json").write_text(json.dumps(receipt, indent=2)+"\n")
