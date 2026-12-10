#!/system/bin/sh
set -eu
cd /data/local/tmp/dbnet-fullsize-20261209
module=$1
label=$2
./iree-benchmark-module --module="$module" --device=local-task --task_topology_group_count=2 --function=dbnet --input=@input.npy --batch_size=1 --benchmark_min_warmup_time=1 --benchmark_min_time=1x --benchmark_repetitions=2 > "${label}-memory-run.log" 2>&1 &
child=$!
echo "$child" > "${label}-pid.txt"
while kill -0 "$child" 2>/dev/null; do
  echo "SAMPLE $(date +%s.%N)"
  cat /proc/$child/status 2>/dev/null || true
  cat /proc/$child/smaps_rollup 2>/dev/null || true
  head -5 /proc/meminfo
  for thread in /proc/$child/task/*/stat; do cat "$thread" 2>/dev/null || true; done
  sleep 0.2
done > "${label}-memory.txt"
wait "$child"
