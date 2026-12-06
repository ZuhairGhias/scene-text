"""Package one staged-operand KHR dispatch without changing other model shaders."""
import hashlib
import json
import build

def main():
    for layer in (68,86):
        for tile in (16,64):
            shader=build.HERE/f'{layer}-m{tile}.spv'
            model=build.HERE/f'coop-m{tile}-only{layer}.vmfb'
            flag=f'--iree-hal-substitute-executable-object=dbnet_dispatch_{layer}={build.linux_path(shader)}'
            build.wsl(build.COMPILER,build.FIXTURE,'--iree-hal-target-backends=vulkan-spirv','--iree-global-opt-use-im2col-for-convs',flag,'-o',build.linux_path(model))
            build.verify(model,{layer:shader})
            evidence=dict(module=model.name,sha256=hashlib.sha256(model.read_bytes()).hexdigest(),site=layer,tile=[tile,16,16],shader_sha256=hashlib.sha256(shader.read_bytes()).hexdigest(),base_sha256=hashlib.sha256(build.STOCK.read_bytes()).hexdigest())
            model.with_suffix('.json').write_text(json.dumps(evidence,indent=2)+'\n')
            print(model.name,'verified',flush=True)

if __name__=='__main__':
    main()
