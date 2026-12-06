"""Build matched real-KHR and ordinary packed-operand GPU modules at individual sites."""
from pathlib import Path
import argparse
import hashlib
import json
import re
import subprocess
from tempfile import TemporaryDirectory
import build

HERE=build.HERE
STORAGE=HERE.parent/'storage'
NAMES={68:'neck68',86:'head86',89:'head89'}

def direct_source(ir,layer,tile):
    entry,=re.findall(r'func.func @(\w+)\(',ir)
    m,k=map(int,re.search(r'matmul_(\d+)x64x(\d+)_f16xf16xf32',entry).groups())
    buffers=[int(x) for x in re.findall(r'binding\(\d\) alignment\(64\) offset\(%c(\d+)\)',ir)]
    assert len(buffers)==3 and all(b%s==0 for b,s in zip(buffers,[2,2,4]))
    vectors=re.findall(r'arith.constant dense<\[([^]]+)\]> : tensor<64xf32>',ir)
    assert len(vectors)=={68:0,86:2,89:3}[layer]
    constants='\n'.join(f'const float coeff{i}[64]=float[64]({s});' for i,s in enumerate(vectors))
    epilogue={68:'outValue[BASE_OUT+col*M+row]=value;',
              86:'outValue[BASE_OUT+row*64u+col]=max(value*coeff0[col]+coeff1[col],0.0);',
              89:'outValue[BASE_OUT+row*64u+col]=max((value+coeff0[col])*coeff1[col]+coeff2[col],0.0);'}[layer]
    shader=(HERE/'cooperative.comp.in').read_text()
    shader=shader.replace('#pragma use_vulkan_memory_model','#extension GL_EXT_shader_16bit_storage : require\n#pragma use_vulkan_memory_model')
    shader=shader.replace('float a[]','float16_t a[]').replace('float b[]','float16_t b[]')
    shader=shader.replace('shared float16_t panelA[64*16];','').replace('shared float16_t panelB[16*64];','')
    start=shader.index('        for (uint i=lane;i<1024u')
    end=shader.index('        for (uint tile=gl_SubgroupID',start)
    shader=shader[:start]+shader[end:]
    shader=shader.replace('coopMatLoadNV(lhs,panelA,m*16u,16u,false);','coopMatLoadNV(lhs,a,BASE_A+(firstRow+m)*K+k,K,false);')
    shader=shader.replace('coopMatLoadNV(rhs,panelB,n,64u,false);','coopMatLoadNV(rhs,b,BASE_B+k*64u+n,64u,false);')
    shader=shader.replace('        barrier();\n    }\n    for (uint tile','    }\n    for (uint tile')
    shader=shader.replace('uint lane=gl_LocalInvocationIndex, firstRow=gl_WorkGroupID.x*64u;', '''uint lane=gl_LocalInvocationIndex;
    uint groups=gl_NumWorkGroups.x*gl_NumWorkGroups.y*gl_NumWorkGroups.z;
    uint group=gl_WorkGroupID.x+gl_NumWorkGroups.x*(gl_WorkGroupID.y+gl_NumWorkGroups.y*gl_WorkGroupID.z);
    for (uint firstRow=group*64u;firstRow<M;firstRow+=groups*64u) {''')
    shader=shader.rstrip()[:-1]+'    barrier();\n    }\n}\n'
    assert 'panel' not in shader
    values=dict(M=m,K=k,TM=tile,BASE_A=buffers[0]//2,BASE_B=buffers[1]//2,BASE_OUT=buffers[2]//4,CONSTANTS=constants,EPILOGUE=epilogue)
    for key,value in values.items():
        shader=shader.replace('@'+key+'@',str(value))
    assert '@' not in shader
    return shader,entry

def compile_shader(temp,ir,layer,tile,name):
    shader,entry=direct_source(ir,layer,tile)
    src=temp/'shader.comp'
    src.write_text(shader)
    legacy=temp/'nv.spv'
    subprocess.run([build.TOOLS/'glslc.exe','--target-env=vulkan1.2','-O0',src,'-o',legacy],check=True)
    subprocess.run([build.TOOLS/'spirv-val.exe','--target-env','vulkan1.2',legacy],check=True)
    spv=HERE/name
    spv.write_bytes(build.convert_khr(legacy.read_bytes(),entry,tile))
    return spv,entry

def main():
    p=argparse.ArgumentParser()
    p.add_argument('prefix',help='WSL directory containing the verified packed control graphs and executable source dumps')
    p.add_argument('regions',nargs='*',choices=('68','86','89','both'),default=['68','86','89','both'])
    args=p.parse_args()
    for region in args.regions:
        layers=(68,86) if region=='both' else (int(region),)
        label='both' if region=='both' else NAMES[layers[0]]
        baseline=STORAGE/f'packed-{label}.vmfb'
        source=f'{args.prefix}/packed-{label}.mlir'
        manifest=json.loads(baseline.with_suffix('.json').read_text())
        assert manifest['module_sha256']==hashlib.sha256(baseline.read_bytes()).hexdigest()
        with TemporaryDirectory(dir=HERE) as temp:
            for tile in (16,64):
                shaders={}
                entries={}
                for layer in layers:
                    ir=build.wsl('cat',f'{args.prefix}/packed-{label}-sources/module_dbnet_dispatch_{layer}.mlir',capture_output=True).stdout.decode()
                    shader_name=f'packed-{label}-{layer}-m{tile}.spv' if len(layers)>1 else f'packed-{label}-m{tile}.spv'
                    shaders[layer],entries[layer]=compile_shader(Path(temp),ir,layer,tile,shader_name)
                model=HERE/f'packed-{label}-coop-m{tile}.vmfb'
                flags=['--compile-from=global-optimization','--iree-hal-target-backends=vulkan-spirv','--iree-global-opt-use-im2col-for-convs']
                flags.extend(f'--iree-hal-substitute-executable-object=dbnet_dispatch_{layer}={build.linux_path(shader)}' for layer,shader in shaders.items())
                build.wsl(build.COMPILER,source,*flags,'-o',build.linux_path(model))
                build.verify(model,shaders,baseline)
                evidence=dict(model=model.name,sha256=hashlib.sha256(model.read_bytes()).hexdigest(),ordinary_control=baseline.name,ordinary_sha256=manifest['module_sha256'],entry_points=entries,direct_fp16_operand_loads=True,fp32_accumulation=True,tile=[tile,16,16],local_size=[128,1,1],shader_sha256={layer:hashlib.sha256(s.read_bytes()).hexdigest() for layer,s in shaders.items()},unchanged_other_shader_and_parameter_bytes=True,iree_flags=flags)
                model.with_suffix('.json').write_text(json.dumps(evidence,indent=2)+'\n')
                print(model.name,'verified',flush=True)

if __name__=='__main__':
    main()