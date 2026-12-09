#!/system/bin/sh
set -eu
cd /data/local/tmp/dbnet-fullsize-20261209
for pair in 0-a 1-a 1-b 0-b; do
  knob=${pair%-*}
  echo "START $pair $(date -u)" | tee -a native-progress.log
  ./iree-benchmark-module --module=knob${knob}_fullfp16.vmfb --device=local-task --task_topology_group_count=2 --function=dbnet --input=@input.npy --batch_size=1 --benchmark_min_warmup_time=1 --benchmark_min_time=1x --benchmark_repetitions=5 --benchmark_out_format=json --benchmark_out=native-${pair}.json > native-${pair}.log 2>&1
  echo "DONE $pair $(date -u)" | tee -a native-progress.log
 done
