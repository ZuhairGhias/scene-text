"""Build the isolated Android quality runner using the existing CS521 toolchain."""
from pathlib import Path
import shlex
import json
import hashlib
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
TREE = Path.home() / "workspaces/cs521-dbnet-android-vulkan-tools"
SOURCE = TREE / "source/runtime/src/iree/tooling/run_module.c"
TOOLS = TREE / "android-build/tools"
META = TOOLS / "CMakeFiles/iree-run-module.dir"
START = "  // Parse inputs, run the function, and process outputs."
END = "  // Annotate errors with the function description."
LOOP = r"""
  // The caller starts from a fresh directory with sequential 0000.f32 inputs.
  iree_status_t status = iree_ok_status();
  for (int i = 0; i < FLAG_quality_count && iree_status_is_ok(status); ++i) {
    char input[32], output[32];
    snprintf(input, sizeof(input), "%04d.f32", i);
    snprintf(output, sizeof(output), "%04d.out", i);
    if (symlink(input, "current-input.f32") != 0) {
      status = iree_make_status(IREE_STATUS_INTERNAL, "creating input link at image %d: %s", i, strerror(errno));
      break;
    }
    status = iree_tooling_run_function(context, function, device, device_allocator,
                                       replay_recorder, host_allocator, out_exit_code);
    if (unlink("current-input.f32") != 0 && iree_status_is_ok(status))
      status = iree_make_status(IREE_STATUS_INTERNAL, "removing input link at image %d", i);
    if (iree_status_is_ok(status) && rename("current-output.f32", output) != 0)
      status = iree_make_status(IREE_STATUS_INTERNAL, "saving output at image %d", i);
    if (*out_exit_code != 0) break;
  }

"""
def build():
    text = SOURCE.read_text()
    assert text.count(START) == text.count(END) == 1
    start = text.index(START)
    text = text[:start] + LOOP + text[text.index(END, start):]
    key = 'IREE_FLAG(string, function, "",'
    text = text.replace(key, '#include <errno.h>\n#include <unistd.h>\nIREE_FLAG(int32_t, quality_count, 1, "Number of sequential input files");\n' + key)
    link = shlex.split((META / 'link.txt').read_text().strip())
    assert '-o' in link and link[1].startswith('--target=') and link[2].startswith('--sysroot=')
    flags = {}
    for line in (META / 'flags.make').read_text().splitlines():
        if ' = ' in line:
            k,v = line.split(' = ',1)
            flags[k] = shlex.split(v)
    with tempfile.TemporaryDirectory(prefix='cs521-quality-') as tmp:
        tmp = Path(tmp)
        c = tmp / 'quality_run_module.c'
        c.write_text(text)
        obj = tmp / 'quality_run_module.o'
        cc = str(Path(link[0]).with_name('clang'))
        subprocess.run([cc, *link[1:3], *flags['C_DEFINES'], *flags['C_INCLUDES'], *flags['C_FLAGS'], '-c', str(c), '-o',str(obj)],check=True)
        before = link.index('-o')
        link.insert(before,str(obj))
        link[link.index('-o')+1] = str(tmp/'quality-runner')
        meta = json.loads((HERE.parents[1]/'pixel-targets/runtime-flush/build.json').read_text())
        names = {'hal/buffer_view_util.c':'libiree_hal_hal.a','tooling/function_io.c':'libiree_tooling_function_io.a'}
        for rel, name in names.items():
            binding = HERE/'flush-libs'/name
            assert hashlib.sha256(binding.read_bytes()).hexdigest()==meta['inputs'][rel]['patched_archive_sha256']
            match = [i for i, value in enumerate(link) if Path(value).name==name]
            assert match
            for i in match:
                assert hashlib.sha256((TOOLS/link[i]).read_bytes()).hexdigest()==meta['inputs'][rel]['original_archive_sha256']
                link[i] = str(binding)
        subprocess.run(link,cwd=TOOLS,check=True)
        subprocess.run(['cp',str(tmp/'quality-runner'),str(HERE/'quality-runner-flush')],check=True)
if __name__=='__main__': build()
