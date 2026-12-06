"""Build one workgroup per 64 x 16 KHR output tile for the two packed layers."""
import argparse
import hashlib
import json
import re
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
import build
import build_packed

def one_tile(shader):
    shader=shader.replace('shared float product[64*64];','shared float product[64*16];')
    shader=shader.replace('uint groups=gl_NumWorkGroups.x*gl_NumWorkGroups.y*gl_NumWorkGroups.z;','')
    loop='for (uint firstRow=group*64u;firstRow<M;firstRow+=groups*64u) {'
    assert loop in shader
    shader=shader.replace(loop,'{ uint firstRow=(group/4u)*64u, firstCol=(group%4u)*16u;')
    shader=shader.replace('const uint tileCount=(64u/TM)*4u;','const uint tileCount=1u;')
    shader=shader.replace('uint m=(tile/4u)*TM, n=(tile%4u)*16u;','uint m=0u, n=firstCol;')
    shader=shader.replace('uint m=(tile/4u)*TM,n=(tile%4u)*16u;','uint m=0u,n=0u;')
    shader=shader.replace('product,m*64u+n,64u,false','product,0u,16u,false')
    shader=shader.replace('i<4096u','i<1024u')
    shader=shader.replace('row=firstRow+i/64u, col=i%64u','row=firstRow+i/16u, col=firstCol+i%16u')
    assert 'firstCol+i%16u' in shader and 'tileCount=1u;' in shader
    assert 'tile/4u' not in shader and 'firstRow+=' not in shader
    return shader

PATCH_IR=r"""
import sys,re,json
from pathlib import Path
src,dst=sys.argv[1:]
text=Path(src).read_text()
for site in (68,86):
    name=f'dbnet_dispatch_{site}_matmul_3840x64x2304_f16xf16xf32'
    pattern=(r'(hal\.executable\.export public @'+name+r' ordinal\(0\)[^\n]+\n)'
             r'        %c60 = arith\.constant 60 : index\n'
             r'        %c1 = arith\.constant 1 : index\n'
             r'        hal.return %c60, %c1, %c1 : index, index, index\n'
             r'      \} <workgroup_size = \[8 : index, 8 : index, 1 : index\]>')
    sub=(r'\1'+'        %c240 = arith.constant 240 : index\n'
                '        %c1 = arith.constant 1 : index\n'
                '        hal.return %c240, %c1, %c1 : index, index, index\n'
                '      } <workgroup_size = [128 : index, 1 : index, 1 : index]>')
    text,n=re.subn(pattern,sub,text)
    assert n==1, (name,n)
Path(dst).write_text(text)
"""

def main():
    pars=argparse.ArgumentParser()
    pars.add_argument('packed_prefix')
    pars.add_argument('scheduled_source')
    args=pars.parse_args()
    here=build.HERE
    baseline=here.parent/'storage/packed-both.vmfb'
    model=here/'packed-both-coop-m64-g240.vmfb'
    modified='/tmp/cs521-packed-both-coop-m64-g240.mlir'
    build.wsl('python3','-c',PATCH_IR,args.scheduled_source,modified)
    shaders={}
    with TemporaryDirectory(dir=here) as tmp:
        tmp=Path(tmp)
        for layer in (68,86):
            ir=build.wsl('cat',f'{args.packed_prefix}/packed-both-sources/module_dbnet_dispatch_{layer}.mlir',capture_output=True).stdout.decode()
            raw,entry=build_packed.direct_source(ir,layer,64)
            shader=one_tile(raw)
            src=tmp/'shader.comp'
            src.write_text(shader)
            legacy=tmp/'nv.spv'
            subprocess.run([build.TOOLS/'glslc.exe','--target-env=vulkan1.2','-O0',src,'-o',legacy],check=True)
            subprocess.run([build.TOOLS/'spirv-val.exe','--target-env','vulkan1.2',legacy],check=True)
            spv=here/f'packed-both-{layer}-m64-g240.spv'
            spv.write_bytes(build.convert_khr(legacy.read_bytes(),entry,64))
            shaders[layer]=spv
    flags=['--compile-from=executable-targets','--iree-hal-target-backends=vulkan-spirv','--iree-global-opt-use-im2col-for-convs']
    flags.extend(f'--iree-hal-substitute-executable-object=dbnet_dispatch_{layer}={build.linux_path(shader)}' for layer,shader in shaders.items())
    # Materialize the host dispatches first; read the same IR back for final packaging.
    hal='/tmp/cs521-packed-both-coop-m64-g240-hal.mlir'
    build.wsl(build.COMPILER,modified,*flags,'--compile-to=hal','-o',hal)
    build.wsl(build.COMPILER,hal,'--compile-from=hal','--iree-hal-target-backends=vulkan-spirv','-o',build.linux_path(model))
    build.verify(model,shaders,baseline)
    coords=[((group//4)*64,(group%4)*16) for group in range(240)]
    assert len(set(coords))==240 and len(coords)*64*16==3840*64
    evidence=dict(model=model.name,sha256=hashlib.sha256(model.read_bytes()).hexdigest(),ordinary_control=baseline.name,ordinary_sha256=hashlib.sha256(baseline.read_bytes()).hexdigest(),tile=[64,16,16],original_groups=[60,1,1],new_groups=[240,1,1],local_size=[128,1,1],output_tile='group/4 selects 64 consecutive rows, group%4 selects 16 consecutive columns',workgroup_memory_bytes=64*16*4,fp16_direct_load=True,fp32_accumulation=True,shader_sha256={i:hashlib.sha256(s.read_bytes()).hexdigest() for i,s in shaders.items()},parameter_and_all_other_shader_bytes_match_ordinary=True,scheduled_hal_input=modified,materialized_hal=hal)
    calls=build.wsl('grep','-h','hal.command_buffer.dispatch',hal,capture_output=True).stdout.decode().splitlines()
    evidence['linked_host_dispatches']={}
    for layer in (68,86):
        matches=[line.strip() for line in calls if f'_dbnet_dispatch_{layer} : !hal.executable)' in line]
        assert len(matches)==1 and 'workgroups([%c240, %c1, %c1])' in matches[0]
        evidence['linked_host_dispatches'][str(layer)]=matches[0]
    model.with_suffix('.json').write_text(json.dumps(evidence,indent=2)+'\n')
    print(model.name,'verified',flush=True)
if __name__=='__main__':
    main()
