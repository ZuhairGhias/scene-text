from pathlib import Path as _ExperimentPath
if _ExperimentPath(__file__).resolve().parent.parent.name != "results":
    raise SystemExit("Copy this snapshot into a fresh results/<run> directory before executing it.")
import subprocess,time,json,datetime,pathlib
r=pathlib.Path(__file__).resolve().parent
adb='/Users/reg223/Library/Android/sdk/platform-tools/adb'
dev='/data/local/tmp/dbnet-fullsize-20261209'
pid=subprocess.check_output(['pgrep','-f','qemu-system-aarch64'],text=True).splitlines()[0]
(r/'host-context.txt').write_text(subprocess.check_output(['pmset','-g','batt'],text=True)+subprocess.check_output(['pmset','-g','custom'],text=True))
for session in range(1,5):
 label=f'control-{session}'
 command=[adb,'shell',f'cd {dev} && ./iree-benchmark-module --module=knob0.vmfb --device=local-task --task_topology_group_count=2 --function=dbnet --input=@input.npy --batch_size=1 --benchmark_min_warmup_time=1 --benchmark_min_time=1x --benchmark_repetitions=3 --benchmark_out_format=json --benchmark_out={label}.json']
 start=time.time();print('START',label,datetime.datetime.now().isoformat(),flush=True)
 with (r/f'{label}.log').open('w') as log,(r/f'{label}-host.jsonl').open('w') as monitor:
  p=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT)
  while p.poll() is None:
   record={'utc_unix':time.time(),'emulator_pid':pid}
   for name,cmd in [('ps',['ps','-p',pid,'-o','pid=,%cpu=,rss=,time=,state=']),('vm_stat',['vm_stat'])]:
    q=subprocess.run(cmd,capture_output=True,text=True);record[name]=q.stdout;record[name+'_returncode']=q.returncode
   monitor.write(json.dumps(record)+'\n');monitor.flush();time.sleep(2)
  assert p.returncode==0,(label,p.returncode)
 subprocess.run([adb,'pull',f'{dev}/{label}.json',str(r/f'{label}.json')],check=True,stdout=subprocess.DEVNULL)
 (r/f'{label}-metadata.json').write_text(json.dumps({'start_unix':start,'end_unix':time.time(),'command':command},indent=2))
 d=json.loads((r/f'{label}.json').read_text());print('DONE',label,[(x.get('real_time'),x.get('time_unit')) for x in d['benchmarks'] if x.get('run_type')=='iteration'],flush=True)
