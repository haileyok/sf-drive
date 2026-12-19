#!/bin/bash
# The only way to start something that uses the GPU here: one job at a time, with a time limit.
#   tools/gpu.sh node tools/shot.mjs ...      tools/gpu.sh blender -b ...
# On 2026-12-19 several browsers and Blenders at once deadlocked the NVIDIA driver and cost a reboot.
LOCK="$HOME/scratch-ref/sf-drive/work/gpu.lock"
if [ -z "$GPU_JOB" ]; then
  exec env GPU_JOB=1 flock -w "${GPU_WAIT:-3600}" "$LOCK" "$0" "$@"
fi
free=$(timeout 10 nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits) || { echo "gpu.sh: nvidia-smi doesn't answer, not starting" >&2; exit 75; }
[ "$free" -gt 6000 ] || { echo "gpu.sh: only $free MiB of GPU memory free, not starting" >&2; exit 75; }
timeout --kill-after=20 "${GPU_TIMEOUT:-900}" "$@"
code=$?
# a timeout can leave a browser behind; it belongs to this job, so it goes with it
pkill -KILL -s $$ -f "ms-playwright.*--type=gpu-process" 2>/dev/null
sleep 1
exit $code
