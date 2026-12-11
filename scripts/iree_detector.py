"""Stock IREE CPU execution for the labeled validation runner (no research pass)."""
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
from time import perf_counter

import numpy as np
import onnx
import torch

from reference_assets import sha256


class IreeDetector:
    def __init__(self, model, output, threads, flags=(), timeout=300):
        self.model, self.output = model, Path(output)
        self.threads, self.flags, self.timeout = threads, list(flags), timeout
        self.output.mkdir(parents=True, exist_ok=True)
        self.tools = Path(sys.executable).parent
        self.modules, self.commands = {}, []

    def run(self, command, log):
        command = [str(part) for part in command]
        record = {"command": command, "log": str(log)}
        self.commands.append(record)
        start = perf_counter()
        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                   text=True, start_new_session=True)
        try:
            try:
                stdout, stderr = process.communicate(timeout=self.timeout)
            except subprocess.TimeoutExpired as error:
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    stdout, stderr = process.communicate(timeout=5)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    stdout, stderr = process.communicate()
                log.write_text(stdout + stderr + "\nTIMEOUT\n")
                record["timed_out"] = True
                raise RuntimeError("IREE subprocess timed out; no valid result.") from error
            log.write_text(stdout + stderr)
            record["returncode"] = process.returncode
            if process.returncode:
                raise RuntimeError(f"IREE tool failed ({process.returncode}); see {log}.")
        finally:
            record["elapsed_seconds"] = perf_counter() - start
            (self.output / "commands.json").write_text(json.dumps(self.commands, indent=2) + "\n")

    def get_module(self, tensor):
        shape = tuple(tensor.shape)
        if shape not in self.modules:
            folder = self.output / ("shape_" + "x".join(map(str, shape)))
            folder.mkdir()
            exported, imported, compiled = (folder / name for name in
                                            ("dbnet.onnx", "dbnet.mlir", "dbnet_cpu.vmfb"))
            with torch.inference_mode():
                torch.onnx.export(self.model, tensor, str(exported), input_names=["image"],
                                  output_names=["probability"], opset_version=17,
                                  dynamo=False, do_constant_folding=True)
            graph = onnx.load(exported)
            graph.graph.name = "dbnet"
            onnx.checker.check_model(graph)
            onnx.save(graph, exported)
            self.run([self.tools / "iree-import-onnx", exported, "-o", imported],
                     folder / "import.log")
            self.run([self.tools / "iree-compile", imported,
                      "--iree-hal-target-backends=llvm-cpu", "--iree-llvmcpu-target-cpu=host",
                      "--iree-opt-level=O3", *self.flags,
                      f"--iree-hal-dump-executable-sources-to={folder / 'sources'}",
                      "-o", compiled], folder / "compile.log")
            self.modules[shape] = {"folder": folder, "module": compiled,
                                   "module_sha256": sha256(compiled)}
        return self.modules[shape]

    def runtime_args(self, module):
        return [f"--module={module}", "--device=local-task",
                f"--task_topology_group_count={self.threads}"]

    def predict(self, tensor, image_id):
        module = self.get_module(tensor)
        folder = module["folder"]
        # Scratch files are generated outputs and never used after a failed subprocess.
        input_path = folder / "input.npy"
        probability_path = folder / "probability.npy"
        np.save(input_path, tensor.numpy())
        self.run([self.tools / "iree-run-module", *self.runtime_args(module["module"]),
                  "--function=dbnet", f"--input=@{input_path}", f"--output=@{probability_path}"],
                 folder / (image_id + ".run.log"))
        probability = np.load(probability_path, allow_pickle=False)
        if probability.shape != (1, *tensor.shape[-2:]) or probability.dtype != np.float32:
            raise ValueError("IREE float32 input/output ABI or shape changed.")
        return probability[0]

    def benchmark(self, tensor):
        module = self.get_module(tensor)
        folder = module["folder"]
        input_path, result_path = folder / "benchmark_input.npy", folder / "benchmark.json"
        np.save(input_path, tensor.numpy())
        self.run([self.tools / "iree-benchmark-module", *self.runtime_args(module["module"]),
                  "--function=dbnet", f"--input=@{input_path}", "--batch_size=1",
                  "--benchmark_min_warmup_time=1", "--benchmark_min_time=1x",
                  "--benchmark_repetitions=3", "--benchmark_format=json",
                  f"--benchmark_out={result_path}"], folder / "benchmark.log")
        raw = json.loads(result_path.read_text())
        scales = {"ns": 1e-6, "us": 1e-3, "ms": 1, "s": 1000}
        median = next(row for row in raw["benchmarks"] if row.get("aggregate_name") == "median")
        return {"median_ms": median["real_time"] * scales[median["time_unit"]],
                "input_shape": list(tensor.shape), "workers": self.threads,
                "scope": "Warm VM invocation including output allocation; excludes compilation, file IO, image preparation and postprocessing.",
                "raw_benchmark": str(result_path)}
