"""Setup-only ONNX -> IREE CPU check; not a detector or performance benchmark."""

from importlib.metadata import version
from pathlib import Path
import subprocess
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper


def main():
    artifacts = Path(__file__).resolve().parents[1] / "artifacts" / "smoke"
    artifacts.mkdir(parents=True, exist_ok=True)
    model_path = artifacts / "add_relu.onnx"
    mlir_path = artifacts / "add_relu.mlir"
    module_path = artifacts / "add_relu_cpu.vmfb"
    tools = Path(sys.executable).parent

    graph = helper.make_graph(
        [helper.make_node("Add", ["x", "bias"], ["sum"]),
         helper.make_node("Relu", ["sum"], ["y"])],
        "setup_add_relu",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4]),
         helper.make_tensor_value_info("bias", TensorProto.FLOAT, [1, 4])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])],
    )
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=9
    )
    onnx.checker.check_model(model)
    onnx.save(model, model_path)

    subprocess.run(
        [str(tools / "iree-import-onnx"), str(model_path), "-o", str(mlir_path)],
        check=True,
    )
    subprocess.run(
        [str(tools / "iree-compile"), str(mlir_path),
         "--iree-hal-target-backends=llvm-cpu",
         "--iree-llvmcpu-target-cpu=host", "-o", str(module_path)],
        check=True,
    )

    x = np.array([[-3, -1, 2, 4]], dtype=np.float32)
    bias = np.array([[1, 2, -3, 4]], dtype=np.float32)
    expected = np.maximum(x + bias, np.float32(0))
    np.save(artifacts / "x.npy", x)
    np.save(artifacts / "bias.npy", bias)
    subprocess.run(
        [str(tools / "iree-run-module"), f"--module={module_path}",
         "--device=local-task", "--function=setup_add_relu",
         f"--input=@{artifacts / 'x.npy'}",
         f"--input=@{artifacts / 'bias.npy'}",
         f"--output=@{artifacts / 'actual.npy'}"],
        check=True,
    )
    actual = np.load(artifacts / "actual.npy", allow_pickle=False)
    np.testing.assert_array_equal(actual, expected, strict=True)
    print(f"IREE compiler/runtime: {version('iree-base-compiler')} / "
          f"{version('iree-base-runtime')}")
    print(f"PASS: ONNX -> MLIR -> IREE CPU produced {actual.tolist()}")
    print("This verifies setup only, not detector accuracy or mobile performance.")


if __name__ == "__main__":
    main()
