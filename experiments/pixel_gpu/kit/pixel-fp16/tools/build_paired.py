from pathlib import Path
import tempfile, shlex, subprocess, shutil, hashlib, json
here=Path(__file__).resolve().parent
tree=Path.home()/'workspaces/cs521-dbnet-android-vulkan-tools'
tool=tree/'android-build/tools'
meta=tool/'CMakeFiles/iree-run-module.dir'
root=tree/'source/runtime/src/iree/tooling/run_module.c'
s=root.read_text(); start=s.index('static iree_status_t iree_tooling_run_function(');end=s.index('iree_status_t iree_tooling_run_module_from_flags(',start)
s=s[:start]+(here/'paired-body.inc').read_text()+'\n'+s[end:]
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
 link.insert(link.index('-o'),str(obj)); link[link.index('-o')+1]=str(td/'paired-runner')
 subprocess.run(link,cwd=tool,check=True)
 shutil.copyfile(td/'paired-runner',here/'paired-runner')
 for p in [here/'paired-runner',here/'paired-body.inc',here/'build_paired.py']:
    print(p.name,hashlib.sha256(p.read_bytes()).hexdigest())
