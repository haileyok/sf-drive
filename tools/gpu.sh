#!/bin/bash
# The only way to start something that uses the GPU here: one job at a time, with a time limit.
#   tools/gpu.sh node tools/shot.mjs ...      tools/gpu.sh blender -b ...
# On 2026-12-19 several browsers and Blenders at once deadlocked the NVIDIA driver and cost a reboot. Later that day the driver's lock was
# held for three minutes: a process with `nice 19` on busy cores can hold it and hardly ever run. So GPU jobs run at normal priority.
# Every job is written to $LOG with its times; kernel messages of the driver during a job are printed.
W="$HOME/scratch-ref/sf-drive/work"
LOCK="$W/gpu.lock"
LOG="$W/gpu.log"
if [ -z "$GPU_JOB" ]; then
  # `taskset` and `nice` in front of the command are dropped, the cores are set here
  while :; do
    case "$1" in
      taskset) shift 3 ;;
      nice) shift; case "$1" in -n) shift 2 ;; -*) shift ;; esac ;;
      *) break ;;
    esac
  done
  [ "$(nice)" -le 5 ] || echo "gpu.sh: started with nice $(nice); start it without, or it can hold up the driver for everybody" >&2
  exec env GPU_JOB=1 flock -o -w "${GPU_WAIT:-3600}" "$LOCK" "$0" "$@"        # -o: only flock itself holds the lock, not what outlives the job
fi
# the driver has to answer quickly before anything new is started
for try in 1 2 3 4 5 6; do
  free=$(timeout 10 nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits) && break
  free=""; sleep 20
done
[ -n "$free" ] || { echo "gpu.sh: nvidia-smi doesn't answer, not starting" >&2; exit 75; }
[ "$free" -gt 6000 ] || { echo "gpu.sh: only $free MiB of GPU memory free, not starting" >&2; exit 75; }
t0=$(date +%s)
echo "$(date '+%F %T') start $$ $(echo "$*" | cut -c1-160)" >>"$LOG"
use=$(mktemp)
nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 500 >"$use" 2>/dev/null &
watch=$!
trap 'kill $watch 2>/dev/null' EXIT
trap 'exit 143' TERM INT HUP
timeout --kill-after=20 "${GPU_TIMEOUT:-900}" taskset -c 0-11,24-35 "$@"
code=$?
kill $watch 2>/dev/null
peak=$(sort -n "$use" | tail -1); [ -z "$GPU_TRACE" ] || cp "$use" "$GPU_TRACE"; rm -f "$use"
# a timeout can leave a browser behind; it belongs to this job, so it goes with it
pkill -KILL -s $$ -f "ms-playwright.*--type=gpu-process" 2>/dev/null
sleep 1
bad=$(journalctl -k --since "@$t0" 2>/dev/null | grep -c "NVRM\|Xid\|blocked for more than")
echo "$(date '+%F %T') end   $$ exit $code after $(($(date +%s) - t0)) s, driver messages $bad, peak $peak MiB" >>"$LOG"
[ "$bad" = 0 ] || echo "gpu.sh: $bad driver messages in the kernel log during this job, see $LOG" >&2
exit $code
