"""Factor oversized static X grids in IREE executable-targets IR without changing logical work or shader indexing."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re

LIMIT=65535
BLOCK=re.compile(r'(?=^  hal\.executable (?:private |public )?@)',re.M)
def remap(text):
    edits=[]
    parts=BLOCK.split(text)
    assert len(parts)>1
    for j,d in enumerate(parts[1:],1):
        header=d.split('      builtin.module ',1)[0]
        ret=re.findall(r'^        hal\.return (%\w+), (%\w+), (%\w+) : index, index, index$',header,re.M)
        if not ret:continue
        assert len(ret)==1
        const=dict(re.findall(r'^        (%\w+) = arith.constant (\d+) : index$',header,re.M))
        # Some variants compute a dynamic count. The final VM validation independently
        # verifies every invocation, including any missing from this static map.
        if not all(k in const for k in ret[0]):continue
        grid=[int(const[k]) for k in ret[0]]
        if max(grid)<=LIMIT:continue
        n,oy,oz=grid
        assert n>LIMIT and oy==oz==1,grid
        y=next(y for y in range((n+LIMIT-1)//LIMIT,LIMIT+1) if n%y==0)
        x=n//y
        assert x*y==n and 0<x<=LIMIT and 0<y<=LIMIT
        symbol=re.search(r'hal\.executable\.export public @(\w+)',header)[1]
        assert set(re.findall(r'built_in\("([^"]+)"\)',d.split('    }\n  }\n',1)[0]))<={'WorkgroupId','LocalInvocationId','LocalInvocationIndex','WorkgroupSize'}
        old='        hal.return '+', '.join(ret[0])+' : index, index, index'
        assert d.count(old)==1
        replacement=(f'        %cs521_x = arith.constant {x} : index\n'
                     f'        %cs521_y = arith.constant {y} : index\n'
                     f'        hal.return %cs521_x, %cs521_y, {ret[0][2]} : index, index, index')
        d=d.replace(old,replacement)
        refs=re.findall(r'^\s*(%\w+) = spirv\.mlir\.addressof @__builtin__WorkgroupId__ : !spirv\.ptr<vector<3xi32>, Input>$',d,re.M)
        assert refs,(symbol,'workgroup read missing')
        count=0
        for ref in set(refs):
            read=re.compile(r'^([ ]*)(%\w+) = spirv\.Load "Input" '+re.escape(ref)+r' : vector<3xi32>$',re.M)
            def fold(m):
                nonlocal count
                indent,res=m.groups();prefix=f'%cs521_grid_{count}_';count+=1
                lines=[f'{prefix}raw = spirv.Load "Input" {ref} : vector<3xi32>',
                       f'{prefix}x = spirv.CompositeExtract {prefix}raw[0 : i32] : vector<3xi32>',
                       f'{prefix}y = spirv.CompositeExtract {prefix}raw[1 : i32] : vector<3xi32>',
                       f'{prefix}stride = spirv.Constant {x} : i32',
                       f'{prefix}zero = spirv.Constant 0 : i32',
                       f'{prefix}row = spirv.IMul {prefix}y, {prefix}stride : i32',
                       f'{prefix}logical = spirv.IAdd {prefix}x, {prefix}row : i32',
                       f'{res} = spirv.CompositeConstruct {prefix}logical, {prefix}zero, {prefix}zero : (i32, i32, i32) -> vector<3xi32>']
                return '\n'.join(indent+l for l in lines)
            d,k=read.subn(fold,d)
            assert k>=1,(symbol,ref)
        assert count>0
        parts[j]=d
        edits.append(dict(export=symbol,original=grid,physical=[x,y,1],workgroup_reads=count))
    assert edits
    return ''.join(parts),edits
def grids_in_vm(path):
    const={};out=[]
    with path.open() as f:
        for line in f:
            if line.startswith('vm.func '):const.clear()
            m=re.match(r'\s*(%i\d+)(?::\d+)? = (.*)',line)
            if m:
                key,rhs=m.groups();const.pop(key,None)
                c=re.match(r'vm.const.i(?:32|64)(?:\.zero|( (-?\d+)))',rhs)
                if c:const[key]=int(c[2] or 0)
            if line.strip().startswith('vm.call.variadic @hal.command_buffer.dispatch segments'):
                argv=[s.strip() for s in line[line.index('](')+2:].strip().strip(')').split(',')]
                seg=[int(s) for s in line.split('segments[',1)[1].split(']',1)[0].split(',')]
                sizes=argv[7+seg[-2]:];assert len(sizes)==seg[-1]*5
                grid=[const[k] for k in argv[3:6]]
                out.append({'grid':grid,'binding_sizes':[const[s] for s in sizes[4::5]]})
    assert out
    return out
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('input',type=Path);p.add_argument('output',type=Path);p.add_argument('--receipt',type=Path)
    a=p.parse_args();out,changes=remap(a.input.read_text());a.output.write_text(out)
    if a.receipt:a.receipt.write_text(json.dumps(changes,indent=2)+'\n')
    print(json.dumps(changes),flush=True)
