"""Build DBNet cooperative-matrix replacements with the installed Unity NDK and IREE."""
from pathlib import Path
from tempfile import TemporaryDirectory
from collections import Counter
import hashlib
import json
import re
import struct
import subprocess
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
KIT = HERE.parent.parent
TOOLS = Path(r'C:\Program Files\Unity\6000.5.4f1\Editor\Data\PlaybackEngines\AndroidPlayer\NDK\shader-tools\windows-x86_64')
COMPILER = '/home/zuhair/workspaces/cs521-scene-text/.venv/bin/iree-compile'
FIXTURE = '/home/zuhair/workspaces/cs521-dbnet-cpu-traces/artifacts/cpu_dispatch/fixture/android-knob0.mlir'
REVISION = '89ece87b89852100c0a4ac3d515e14842d090967'
STOCK = KIT/'pixel-baselines/stock-im2col.vmfb'

def wsl(*args, **kwargs):
    return subprocess.run(['wsl','-d','Ubuntu-24.04','--exec',*map(str,args)],check=True,**kwargs)

def linux_path(p):
    return '/mnt/'+p.drive[0].lower()+p.as_posix()[2:]

def word_string(s):
    raw=s.encode()+b'\0'
    raw+=b'\0'*(-len(raw)%4)
    return list(struct.unpack(f'<{len(raw)//4}I',raw))

def decode(data):
    words=struct.unpack(f'<{len(data)//4}I',data)
    assert words[0]==0x07230203
    operations=[]
    pos=5
    while pos<len(words):
        n,opcode=divmod(words[pos],65536)
        assert n>0 and pos+n<=len(words)
        operations.append((opcode,list(words[pos+1:pos+n])))
        pos+=n
    return list(words[:5]),operations

def convert_khr(data,entry,tile):
    # Khronos SPV_{NV,KHR}_cooperative_matrix normative opcode and operand tables.
    # This converter accepts only the three-type row-major pattern emitted by our shader.
    header,operations=decode(data)
    uint,= [a[0] for op,a in operations if op==21 and a[1:]==[32,0]]
    row_id,= [a[0] for op,a in operations if op==71 and a[1:]==[1,193]]
    fpbits={a[0]:a[1] for op,a in operations if op==22}
    bool_false={a[1] for op,a in operations if op==42}
    roles=[header[3]+n for n in range(3)]
    header[3]+=3
    out=header.copy()
    counts=Counter()
    def emit(op,args):
        out.append(((len(args)+1)<<16)|op)
        out.extend(args)
    for op,a in operations:
        if op==17 and a==[5357]:
            a=[6022]
        elif op==10 and a==word_string('SPV_NV_cooperative_matrix'):
            a=word_string('SPV_KHR_cooperative_matrix')
        elif op==4 and a==word_string('GL_NV_cooperative_matrix'):
            continue
        elif op==15:
            assert a[2:4]==word_string('main')
            a=a[:2]+word_string(entry)+a[4:]
        elif op==21 and a[0]==uint:
            emit(op,a)
            for value,id_ in enumerate(roles):
                emit(43,[uint,id_,value])
            continue
        elif op==71 and a==[row_id,1,193]:
            continue
        elif op==50 and a[1]==row_id:
            assert a[2]==tile
            op=43
        elif op==5358:
            result,element,scope,rows,cols=a
            use=2 if fpbits[element]==32 else 0 if rows==row_id else 1
            counts[f'role_{use}']+=1
            a.append(roles[use])
            op=4456
        elif op in (5359,5360):
            # NV [stride, bool columnMajor] -> KHR [layout enum, stride].
            start=3 if op==5359 else 2
            assert a[start+1] in bool_false
            a[start:start+2]=[roles[0],a[start]]
            op=4457 if op==5359 else 4458
        elif op==5361:
            assert len(a)==5
            op=4459
        counts[op]+=1
        emit(op,a)
    assert all(counts[f'role_{i}']==1 for i in range(3))
    assert [counts[n] for n in range(4456,4460)]==[3,2,1,1]
    result=struct.pack(f'<{len(out)}I',*out)
    _,checked=decode(result)
    assert b'SPV_KHR_cooperative_matrix\0' in result and b'SPV_NV_cooperative_matrix\0' not in result
    assert any(op==14 and args==[0,3] for op,args in checked) # Vulkan memory model
    return result

def generate(temp,layer,tile):
    ir=wsl('cat',f'/tmp/cs521-coop-sources/module_dbnet_dispatch_{layer}.mlir',capture_output=True).stdout.decode()
    entry,=re.findall(r'func.func @(\w+)\(',ir)
    sizes=re.search(r'matmul_(\d+)x64x(\d+)_f32',entry)
    m,k=map(int,sizes.groups())
    offsets=[int(x)//4 for x in re.findall(r'binding\(\d\) alignment\(64\) offset\(%c(\d+)\)',ir)]
    assert len(offsets)==3
    vectors=re.findall(r'arith.constant dense<\[([^]]+)\]> : tensor<64xf32>',ir)
    assert len(vectors)=={68:0,86:2,89:3}[layer]
    constants='\n'.join(f'const float coeff{i}[64]=float[64]({s});' for i,s in enumerate(vectors))
    epilogues={68:'outValue[BASE_OUT+col*M+row]=value;',
               86:'outValue[BASE_OUT+row*64u+col]=max(value*coeff0[col]+coeff1[col],0.0);',
               89:'outValue[BASE_OUT+row*64u+col]=max((value+coeff0[col])*coeff1[col]+coeff2[col],0.0);'}
    replacements=dict(M=m,K=k,TM=tile,BASE_A=offsets[0],BASE_B=offsets[1],BASE_OUT=offsets[2],CONSTANTS=constants,EPILOGUE=epilogues[layer])
    shader=(HERE/'cooperative.comp.in').read_text()
    for token,value in replacements.items():
        shader=shader.replace('@'+token+'@',str(value))
    assert '@' not in shader
    src=temp/'shader.comp'
    src.write_text(shader)
    legacy=temp/'nv.spv'
    subprocess.run([TOOLS/'glslc.exe','--target-env=vulkan1.2','-O0',src,'-o',legacy],check=True)
    subprocess.run([TOOLS/'spirv-val.exe','--target-env','vulkan1.2',legacy],check=True)
    spv=HERE/f'{layer}-m{tile}.spv'
    spv.write_bytes(convert_khr(legacy.read_bytes(),entry,tile))
    return spv

def shader_payload(fb):
    def read(fmt, pos):
        return struct.unpack_from(fmt,fb,pos)[0]
    def ref(pos):
        return pos+read('<I',pos)
    def field(table,i):
        vtable=table-read('<i',table)
        assert read('<H',vtable)>4+2*i
        offset=read('<H',vtable+4+2*i)
        assert offset
        return table+offset
    assert fb[:4]==fb[68:72]==b'VKE1'
    mods=ref(field(ref(64),3))
    assert read('<I',mods)==1
    v=ref(field(ref(mods+4),0))
    return fb[v+4:v+4+4*read('<I',v)]

def verify(model,expected,baseline=STOCK):
    # Compare raw embedded instructions, constant storage and all unaffected executables.
    with ZipFile(baseline) as z0, ZipFile(model) as z1:
        assert z0.namelist()==z1.namelist()
        changed=[]
        for name in z0.namelist():
            if name=='module.fb':
                continue # FlatBuffer archive external offsets depend on shader sizes.
            if z0.read(name)==z1.read(name):
                continue
            assert name.endswith('_vulkan_spirv_fb.fb'), name
            if shader_payload(z0.read(name))==shader_payload(z1.read(name)):
                continue  # Dump settings can change export debug references.
            layer=int(re.fullmatch(r'dbnet_dispatch_(\d+)_vulkan_spirv_fb\.fb',name).group(1))
            assert expected[layer].read_bytes() in z1.read(name)
            changed.append(layer)
        assert sorted(changed)==sorted(expected)

def main():
    manifest={'iree_revision':REVISION,'base_sha256':hashlib.sha256(STOCK.read_bytes()).hexdigest(),'models':{}}
    wsl(COMPILER,FIXTURE,'--iree-hal-target-backends=vulkan-spirv','--iree-global-opt-use-im2col-for-convs','--iree-hal-dump-executable-sources-to=/tmp/cs521-coop-sources','-o','/tmp/cs521-coop-stock-im2col.vmfb')
    with TemporaryDirectory(dir=HERE) as temp:
        for tile in (16,64):
            shaders={layer:generate(Path(temp),layer,tile) for layer in (68,86,89)}
            for region,layers in [('pair',(68,86)),('pair-up',(68,86,89))]:
                model=HERE/f'coop-m{tile}-{region}.vmfb'
                flags=[f'--iree-hal-substitute-executable-object=dbnet_dispatch_{i}={linux_path(shaders[i])}' for i in layers]
                wsl(COMPILER,FIXTURE,'--iree-hal-target-backends=vulkan-spirv','--iree-global-opt-use-im2col-for-convs',*flags,'-o',linux_path(model))
                verify(model,{i:shaders[i] for i in layers})
                manifest['models'][model.name]={'sha256':hashlib.sha256(model.read_bytes()).hexdigest(),'tile':[tile,16,16],'local_size':[128,1,1],'layers':list(layers),'shader_sha256':{i:hashlib.sha256(shaders[i].read_bytes()).hexdigest() for i in layers}}
                (HERE/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
                print(model.name,'verified',flush=True)

if __name__=='__main__':
    main()
