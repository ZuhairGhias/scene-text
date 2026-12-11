"""Link the paired DBNet timer against the same corrected Android IREE build as run-module."""
import argparse
from pathlib import Path
import shlex
import subprocess
from tempfile import TemporaryDirectory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build", type=Path, help="Output of build_pixel_runner.sh")
    args = parser.parse_args()
    root = args.build.resolve()
    tools = root / "android/tools"
    subprocess.run(["cmake", "--build", root / "android", "--parallel", "4", "--target", "iree-run-module"], check=True)
    source = (root / "source/runtime/src/iree/tooling/run_module.c").read_text()
    start = source.index("static iree_status_t iree_tooling_run_function(")
    end = source.index("iree_status_t iree_tooling_run_module_from_flags(", start)
    source = source[:start] + Path(__file__).with_name("timer.inc").read_text() + "\n" + source[end:]
    start = source.index("  // Parse inputs, run the function, and process outputs.")
    end = source.index("  // Annotate errors", start)
    source = source[:start] + "  iree_status_t status = pair_run(instance, context, function, device, device_allocator, host_allocator);\n" + source[end:]
    recipe = tools / "CMakeFiles/iree-run-module.dir"
    link = shlex.split((recipe / "link.txt").read_text())
    flags = dict(line.split(" = ", 1) for line in (recipe / "flags.make").read_text().splitlines() if " = " in line)
    with TemporaryDirectory() as work:
        c, obj = Path(work) / "timer.c", Path(work) / "timer.o"
        c.write_text(source)
        compile_flags = [arg for key in ("C_DEFINES", "C_INCLUDES", "C_FLAGS") for arg in shlex.split(flags[key])]
        subprocess.run([Path(link[0]).with_name("clang"), *link[1:3], *compile_flags, "-c", c, "-o", obj],
                       cwd=tools, check=True)
        output = link.index("-o")
        link[output+1] = str(tools / "paired-dbnet")
        link.insert(output, str(obj))
        subprocess.run(link, cwd=tools, check=True)


if __name__ == "__main__":
    main()
