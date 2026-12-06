"""Relink isolated IREE Android CLI variants with pinned object files and an explicit Vulkan cache-coherence test patch."""
from pathlib import Path
import argparse,difflib,hashlib,json,shlex,shutil,subprocess,tempfile
P = Path.home()/'workspaces/cs521-dbnet-android-vulkan-tools'
B = P/'android-build'
SRC = P/'source/runtime/src/iree'
ANDROID = P/'ndk/toolchains/llvm/prebuilt/linux-x86_64/bin'
DEST = Path(__file__).resolve().parent
p=argparse.ArgumentParser()
p.add_argument('kind',choices=['flush','uncached'])
kind=p.parse_args().kind
dest = DEST/('runtime-'+kind)
dest.mkdir(exist_ok=True)
src_files = {'hal/buffer_view_util.c':'libiree_hal_hal.a','tooling/function_io.c':'libiree_tooling_function_io.a'} if kind=='flush' else {'hal/drivers/vulkan/allocator.c':'libiree_hal_drivers_vulkan_vulkan.a'}
cmds=json.loads((B/'compile_commands.json').read_text())
diffs=[];record={'purpose':kind,'inputs':{},'binaries':{}}
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def run(a,cwd):
    r=subprocess.run(a,cwd=cwd,capture_output=True,text=True)
    if r.returncode: raise RuntimeError(str(a)[:600]+'\n'+r.stderr[:2500])
with tempfile.TemporaryDirectory(prefix='cs521-vulkan-cache-') as t:
    tmp=Path(t); libs={}
    for rel,archive in src_files.items():
        orig=SRC/rel; before=orig.read_text(); after=before
        if rel=='hal/buffer_view_util.c':
            old='    status = callback(&buffer_mapping, user_data);'
            new=old+'''
    if (iree_status_is_ok(status)) {
      status = iree_hal_buffer_mapping_flush_range(&buffer_mapping, 0, content_size);
    }'''
            assert before.count(old)==1
            after=before.replace(old,new)
        if rel=='tooling/function_io.c':
            old='  // Write to the file from the mapped memory.'
            new='''  if (iree_status_is_ok(status)) {
    status = iree_hal_buffer_mapping_invalidate_range(&mapping, 0, byte_length);
  }

'''+old
            assert before.count(old)==1
            after=before.replace(old,new)
        if rel=='hal/drivers/vulkan/allocator.c':
            # Keep cached allocations for requests which explicitly require them.
            for fn,score in [('memory_type_priority',5),('query_memory_heap_priority',40),('host_write_memory_priority',5)]:
                begin=after.index('static int32_t iree_hal_vulkan_allocator_'+fn+'('); end=after.index('\n}',begin)
                body=after[begin:end]
                old='if (iree_all_bits_set(memory_type, IREE_HAL_MEMORY_TYPE_HOST_CACHED)) {\n    priority += '+str(score)+';'
                assert body.count(old)==1
                amended=body.replace(old,'if (iree_all_bits_set(memory_type, IREE_HAL_MEMORY_TYPE_HOST_CACHED)) {\n    priority -= '+str(score)+';')
                after=after[:begin]+amended+after[end:]
        assert after!=before
        diffs.extend(difflib.unified_diff(before.splitlines(True),after.splitlines(True),'a/'+rel,'b/'+rel))
        patched=tmp/orig.name;patched.write_text(after)
        entry=next(j for j in cmds if j['file']==str(orig))
        command=shlex.split(entry['command'])
        out_i=command.index('-o')+1; obj=tmp/Path(command[out_i]).name
        command[out_i]=str(obj);command[command.index(str(orig))]=str(patched)
        command.extend(['-iquote',str(orig.parent)])
        run(command,entry['directory'])
        oldlib,=B.rglob(archive)
        lib=tmp/archive;shutil.copyfile(oldlib,lib)
        run([ANDROID/'llvm-ar','r',lib,obj],tmp)
        run([ANDROID/'llvm-ranlib',lib],tmp)
        libs[archive]=lib
        record['inputs'][rel]={'original_sha256':sha(orig),'patched_sha256':sha(patched),'original_archive_sha256':sha(oldlib),'patched_archive_sha256':sha(lib)}
    (dest/'changes.patch').write_text(''.join(diffs))
    for name in ['iree-run-module','iree-benchmark-module']:
        cmd=shlex.split((B/'tools/CMakeFiles'/f'{name}.dir/link.txt').read_text())
        assert set(libs)<=set(Path(w).name for w in cmd)
        out=tmp/name
        cmd[cmd.index('-o')+1]=str(out)
        cmd=[str(libs[Path(w).name]) if Path(w).name in libs else w for w in cmd]
        run(cmd,B/'tools')
        run([ANDROID/'llvm-strip','--strip-unneeded',out],tmp)
        shutil.copyfile(out,dest/name)
        record['binaries'][name]=sha(dest/name)
        print(name,record['binaries'][name],flush=True)
record['source_revision']='89ece87b89852100c0a4ac3d515e14842d090967'
(dest/'build.json').write_text(json.dumps(record,indent=2)+'\n')

