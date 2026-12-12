"""Keep static Vulkan launches within the Pixel limits without changing shader indexing."""
import argparse
import json
from pathlib import Path
import re
import subprocess

LIMIT = 65535
BLOCK = re.compile(r"(?=^  hal\.executable (?:private |public )?@)", re.M)


def factor_grid(count):
    """Split X exactly, since rounding up would introduce extra workgroups."""
    for y in range((count + LIMIT - 1) // LIMIT, LIMIT + 1):
        if count % y == 0:
            return count // y, y
    raise ValueError(f"Cannot factor {count} workgroups into a legal 2D launch")


def flatten_ids(shader, width):
    """Replace reads of WorkgroupId with (x + y * width, 0, 0)."""
    builtins = set(re.findall(r'built_in\("([^"]+)"\)', shader.split("    }\n  }\n", 1)[0]))
    if builtins - {"WorkgroupId", "LocalInvocationId", "LocalInvocationIndex", "WorkgroupSize"}:
        raise ValueError(f"Check indexing before remapping these builtins: {builtins}")

    refs = re.findall(r"^\s*(%\w+) = spirv\.mlir\.addressof @__builtin__WorkgroupId__ :", shader, re.M)
    count = 0

    def replace_load(match):
        nonlocal count
        indent, result, load = match.groups()
        prefix = f"%cs521_grid_{count}_"
        count += 1
        lines = [
            f"{prefix}raw = {load}",
            f"{prefix}x = spirv.CompositeExtract {prefix}raw[0 : i32] : vector<3xi32>",
            f"{prefix}y = spirv.CompositeExtract {prefix}raw[1 : i32] : vector<3xi32>",
            f"{prefix}stride = spirv.Constant {width} : i32",
            f"{prefix}zero = spirv.Constant 0 : i32",
            f"{prefix}row = spirv.IMul {prefix}y, {prefix}stride : i32",
            f"{prefix}logical = spirv.IAdd {prefix}x, {prefix}row : i32",
            f"{result} = spirv.CompositeConstruct {prefix}logical, {prefix}zero, {prefix}zero : (i32, i32, i32) -> vector<3xi32>",
        ]
        return "\n".join(indent + line for line in lines)

    if not refs:
        raise ValueError("Missing WorkgroupId reference")
    for ref in sorted(set(refs)):
        pattern = rf'^([ ]*)(%\w+) = (spirv\.Load "Input" {re.escape(ref)} : vector<3xi32>)$'
        shader, reads = re.subn(pattern, replace_load, shader, flags=re.M)
        if not reads:
            raise ValueError(f"Could not rewrite WorkgroupId read for {ref}")
    return shader, count


def remap(text):
    parts = BLOCK.split(text)
    edits = []
    for index, shader in enumerate(parts[1:], 1):
        header = shader.split("      builtin.module ", 1)[0]
        returns = re.findall(r"^        hal\.return (%\w+), (%\w+), (%\w+) : index, index, index$", header, re.M)
        if not returns:
            continue
        (args,) = returns
        constants = dict(re.findall(r"^        (%\w+) = arith.constant (\d+) : index$", header, re.M))
        if not all(arg in constants for arg in args):
            continue  # The linked module check covers dynamic counts.
        grid = [int(constants[arg]) for arg in args]
        if max(grid) <= LIMIT:
            continue
        if grid[1:] != [1, 1]:
            raise ValueError(f"Only linear dispatches can be split: {grid}")

        x, y = factor_grid(grid[0])
        symbol = re.search(r"hal\.executable\.export public @(\w+)", header)[1]
        old = "        hal.return " + ", ".join(args) + " : index, index, index"
        new = (
            f"        %cs521_x = arith.constant {x} : index\n"
            f"        %cs521_y = arith.constant {y} : index\n"
            f"        hal.return %cs521_x, %cs521_y, {args[2]} : index, index, index"
        )
        parts[index], reads = flatten_ids(shader.replace(old, new, 1), x)
        edits.append(dict(export=symbol, original=grid, physical=[x, y, 1], workgroup_reads=reads))
    return "".join(parts), edits


def validate_module(compiler, model):
    """Read actual dispatch dimensions and buffer lengths from the linked VM."""
    dump = Path(compiler).with_name("iree-dump-module")
    assembly = subprocess.check_output([dump, "--output=disassembly", model], text=True)
    constants = {}
    launches = []
    for line in assembly.splitlines():
        if line.startswith("vm.func "):
            constants.clear()
        assignment = re.match(r"\s*(%i\d+)(?::\d+)? = (.*)", line)
        if assignment:
            register, rhs = assignment.groups()
            constants.pop(register, None)  # VM registers are reused.
            value = re.match(r"vm.const.i(?:32|64)(?:\.zero| (-?\d+))", rhs)
            if value:
                constants[register] = int(value[1] or 0)
        if not line.strip().startswith("vm.call.variadic @hal.command_buffer.dispatch segments"):
            continue

        segments, operands = line.split("segments[", 1)[1].split("](", 1)
        args = [arg.strip() for arg in operands.strip().rstrip(")").split(",")]
        grid = [constants[arg] for arg in args[3:6]]
        # Bindings follow the push constants. Each five-operand binding ends in its byte length.
        pushes, bindings = map(int, segments.split(",")[-2:])
        buffers = args[7 + pushes:]
        if len(buffers) != bindings * 5:
            raise ValueError("Unexpected IREE dispatch binding layout")
        sizes = [constants[arg] for arg in buffers[4::5]]
        if min(grid) < 1 or max(grid) > LIMIT or max(sizes) > 128 * 1024**2:
            raise ValueError(f"Launch exceeds Pixel limits: grid {grid}, binding sizes {sizes}")
        launches.append({"grid": grid, "binding_sizes": sizes})
    if not launches:
        raise ValueError(f"No Vulkan launches found in {model}")
    return launches


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--receipt", type=Path)
    args = parser.parse_args()
    output, changes = remap(args.input.read_text())
    args.output.write_text(output)
    if args.receipt:
        args.receipt.write_text(json.dumps(changes, indent=2) + "\n")
    print(json.dumps(changes))
