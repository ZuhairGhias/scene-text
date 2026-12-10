from pathlib import Path as _ExperimentPath
if _ExperimentPath(__file__).resolve().parent.parent.name != "results":
    raise SystemExit("Copy this snapshot into a fresh results/<run> directory before executing it.")
import subprocess,pathlib,json,time,datetime
R=pathlib.Path(__file__).resolve().parents[2]; O=pathlib.Path(__file__).resolve().parent
ADB='/Users/reg223/Library/Android/sdk/platform-tools/adb'; D='/data/local/tmp/dbnet-diagnostics-20261209'; OLD='/data/local/tmp/dbnet-fullsize-20261209'
def call(args,**kw):return subprocess.run(args,check=True,**kw)
def shell(s,**kw):return call([ADB,'shell',s],**kw)
def pull(name):call([ADB,'pull',D+'/'+name,str(O/name)],stdout=subprocess.DEVNULL)
shell('mkdir -p '+D)
for size in ['small','full']:
 shell('mkdir -p '+D+'/'+size)
 for p in (O/size).glob('*'):
  if p.suffix in ['.npy','.vmfb']:call([ADB,'push',str(p),D+'/'+size+'/'],stdout=subprocess.DEVNULL)
for k in [0,1]:
 for mode,suffix in [('generic',''),('native','_fullfp16')]:shell(f'cp {OLD}/knob{k}{suffix}.vmfb {D}/full/whole-k{k}-{mode}.vmfb')
# Per-dispatch profiling is a separate pass, never mixed into comparison samples.
for size in ['small','full']:
 for mode in ['generic','native']:
  for k in [0,1]:
   label=f'profile-{size}-k{k}-{mode}';print('START',label,datetime.datetime.now().isoformat(),flush=True)
   command=f'{OLD}/iree-benchmark-module --module={D}/{size}/stage-k{k}-{mode}.vmfb --device=local-task --task_topology_group_count=2 --function=dbnet --input=@{D}/{size}/stage-input.npy --batch_size=1 --benchmark_min_warmup_time=0.1 --benchmark_min_time=1x --benchmark_repetitions=1 --dispatch_statistics --benchmark_out_format=json --benchmark_out={D}/{label}.json'
   (O/f'{label}.command.txt').write_text(command)
   with (O/f'{label}.log').open('w') as log:shell(command,stdout=log,stderr=subprocess.STDOUT)
   pull(label+'.json');print('DONE',label,flush=True)
# Whole-model size comparison; ABBA order for each target-feature setting.
for size in ['small','full']:
 for mode in ['generic','native']:
  for pair in ['0-a','1-a','1-b','0-b']:
   k=pair[0];label=f'compare-{size}-{mode}-{pair}';start=time.time();print('START',label,datetime.datetime.now().isoformat(),flush=True)
   command=f'{OLD}/iree-benchmark-module --module={D}/{size}/whole-k{k}-{mode}.vmfb --device=local-task --task_topology_group_count=2 --function=dbnet --input=@{D}/{size}/input.npy --batch_size=1 --benchmark_min_warmup_time=1 --benchmark_min_time=1x --benchmark_repetitions=3 --benchmark_out_format=json --benchmark_out={D}/{label}.json'
   with (O/f'{label}.log').open('w') as log:shell(command,stdout=log,stderr=subprocess.STDOUT)
   pull(label+'.json');(O/f'{label}.metadata.json').write_text(json.dumps({'command':command,'start_unix':start,'end_unix':time.time()},indent=2));print('DONE',label,flush=True)
