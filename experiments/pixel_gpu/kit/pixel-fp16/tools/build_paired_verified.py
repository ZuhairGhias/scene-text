from pathlib import Path
import tempfile, shlex, subprocess, shutil, hashlib, json
here=Path(__file__).resolve().parent
tree=Path.home()/'workspaces/cs521-dbnet-android-vulkan-tools'
tool=tree/'android-build/tools'
meta=tool/'CMakeFiles/iree-run-module.dir'
root=tree/'source/runtime/src/iree/tooling/run_module.c'
s=root.read_text(); start=s.index('static iree_status_t iree_tooling_run_function(');end=s.index('iree_status_t iree_tooling_run_module_from_flags(',start)
s=s[:start]+(here/'paired-verified-body.inc').read_text()+'\n'+s[end:]
start=s.index('  // Parse inputs, run the function, and process outputs.');end=s.index('  // Annotate errors',start)
s=s[:start]+'  iree_status_t status=pair_run(instance,context,function,device,device_allocator,host_allocator);\n'+s[end:]
link=shlex.split((meta/'link.txt').read_text().strip());assert link[1].startswith('--target=') and link[2].startswith('--sysroot=')
flags={}
for line in (meta/'flags.make').read_text().splitlines():
 if ' = ' in line:
    key,val=line.split(' = ',1);flags[key]=shlex.split(val)
with tempfile.TemporaryDirectory(prefix='cs521-paired-') as tmp:
 td=Path(tmp);c=td/'paired.c'; obj=td/'paired.o';c.write_text(s)
 cc=str(Path(link[0]).with_name('clang'))
 subprocess.run([cc,*link[1:3], *flags['C_DEFINES'], *flags['C_INCLUDES'],*flags['C_FLAGS'],'-c',str(c),'-o',str(obj)],check=True)
 verified_dir=here.parent/'quality/flush-libs'
 spec=json.loads((here.parents[1]/'pixel-targets/runtime-flush/build.json').read_text())
 archive_paths={'libiree_hal_hal.a': 'hal/buffer_view_util.c','libiree_tooling_function_io.a':'tooling/function_io.c'}
 substitutions={}
 for name,source in archive_paths.items():
    expected=spec['inputs'][source];originals=[s for s in link if Path(s).name==name]
    assert originals and all(hashlib.sha256((tool/s).read_bytes()).hexdigest()==expected['original_archive_sha256'] for s in originals)
    archive=verified_dir/name
    assert hashlib.sha256(archive.read_bytes()).hexdigest()==expected['patched_archive_sha256']
    link=[str(archive) if s in originals else s for s in link]
    substitutions[name]={'archive_sha256':expected['patched_archive_sha256'],'occurrences':len(originals)}
 link.insert(link.index('-o'),str(obj)); link[link.index('-o')+1]=str(td/'paired-runner-verified')
 subprocess.run(link,cwd=tool,check=True)
 shutil.copyfile(td/'paired-runner-verified',here/'paired-runner-verified')
 for p in [here/'paired-runner-verified',here/'paired-verified-body.inc',here/'build_paired_verified.py']:
    print(p.name,hashlib.sha256(p.read_bytes()).hexdigest())

receipt={'sha256':hashlib.sha256((here/'paired-runner-verified').read_bytes()).hexdigest(),'patched_link_inputs':substitutions,'standalone_expected_control':'A and B output memcmp against required expected raw output before timing; post-timing outputs must exactly match.','download_capture':'HOST_LOCAL|DEVICE_VISIBLE staging then explicit mapped invalidate before memcpy.','original_runner_unsafe_sha256':'cf5cee839550a99bd107f1793c345982ef953b98b6501d69c087962bc6f339a7'}
(here/'paired-runner-verified.json').write_text(json.dumps(receipt,indent=2)+'\n')
