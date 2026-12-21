#!/bin/bash
# The only way to start something that uses the GPU here: one job at a time, with a time limit.
#   tools/gpu.sh node tools/shot.mjs ...      tools/gpu.sh blender -b ...
# On 2026-12-19 several browsers and Blenders at once deadlocked the NVIDIA driver and cost a reboot. Later that day the driver's lock was
# held for three minutes: a process with `nice 19` on busy cores can hold it and hardly ever run. So GPU jobs run at normal priority.
# Every job is written to $LOG with its times; kernel messages of the driver during a job are printed.
W="$HOME/scratch-ref/sf-drive/work"
LOCK="$W/gpu.lock"
LOG="$W/gpu.log"
# started as `flock … gpu.lock tools/gpu.sh …`: the lock is ours already, and asking for it again would wait for ourselves (2026-12-20: an hour's queue behind it)
case "$(tr '\0' ' ' </proc/$PPID/cmdline 2>/dev/null)" in flock*"$LOCK"*) export GPU_JOB=1 ;; esac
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
  # GPU_FIRST=1 (for the lead): goes before all that wait. Whoever gets the lock next lends it, and waits until this one is through; still one at a time.
  if [ -n "$GPU_FIRST" ]; then
    T="$W/gpu.first.$$"
    echo wait >"$T"
    trap 'rm -f "$T"' EXIT
    trap 'exit 143' TERM INT HUP
    while :; do
      if [ "$(cat "$T")" = go ]; then env GPU_JOB=1 "$0" "$@"; exit $?; fi
      if ! grep -lsx go "$W"/gpu.first.* >/dev/null; then
        env GPU_JOB=1 flock -n -E 99 -o "$LOCK" "$0" "$@"; code=$?
        [ $code = 99 ] || exit $code
      fi
      sleep 0.5
    done
  fi
  exec env GPU_JOB=1 flock -o -w "${GPU_WAIT:-3600}" "$LOCK" "$0" "$@"        # -o: only flock itself holds the lock, not what outlives the job
fi
if [ -z "$GPU_FIRST" ]; then
  trap '' TERM INT HUP
  for t in "$W"/gpu.first.*; do
    p=${t##*.}
    [ -e "$t" ] || continue
    kill -0 "$p" 2>/dev/null || { rm -f "$t"; continue; }
    echo go >"$t"
    while [ -e "$t" ] && kill -0 "$p" 2>/dev/null; do sleep 0.5; done
  done
  trap - TERM INT HUP
fi
# the driver has to answer quickly before anything new is started
for try in 1 2 3 4 5 6; do
  free=$(timeout 10 nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits) && break
  free=""; sleep 20
done
[ -n "$free" ] || { echo "gpu.sh: nvidia-smi doesn't answer, not starting" >&2; exit 75; }
for try in $(seq 1 30); do
  [ "$(awk '/DMA32/{s=0;for(i=5;i<=NF;i++)s+=$i*2^(i-5)*4/1024; printf "%d", s}' /proc/buddyinfo)" -gt 700 ] && break; sleep 2     # what the last job took comes back slowly
done
[ "$free" -gt 6000 ] || { echo "gpu.sh: only $free MiB of GPU memory free, not starting" >&2; exit 75; }
t0=$(date +%s)
echo "$(date '+%F %T') start $$ $(echo "$*" | cut -c1-160)" >>"$LOG"
use=$(mktemp)
nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 500 >"$use" 2>/dev/null &
watch=$!
# The driver takes all its RAM from the lowest zone here (1.2 GB; its own HMM region makes it think the rest is out of reach). When that is
# used up it hangs in the kernel for minutes and nothing else gets an answer, so a job is ended just before. Seen 2026-12-20.
low() { awk '/DMA32/{s=0;for(i=5;i<=NF;i++)s+=$i*2^(i-5)*4/1024; printf "%d", s}' /proc/buddyinfo; }
tree() { local c; for c in $(pgrep -P "$1"); do tree "$c"; echo "$c"; done; }
(
  n=0
  while sleep 0.25; do
    if [ "$(low)" -lt "${GPU_LOW:-110}" ]; then n=$((n + 1)); else n=0; fi
    if [ $n -ge 2 ]; then
      echo "$(date '+%F %T') low   $$ the driver's RAM is nearly used up ($(low) MiB left), job ended" >>"$LOG"
      echo "gpu.sh: ended, the driver's RAM is nearly used up. Load less at once (one place per job), or run it again." >&2
      for c in $(tree $$); do case "$(tr '\0' ' ' </proc/$c/cmdline 2>/dev/null)" in *type=gpu-process*|*blender*|node*|*/node*) kill -KILL "$c" 2>/dev/null ;; esac; done
      break
    fi
  done
) &
guard=$!
trap 'kill $watch $guard 2>/dev/null' EXIT
trap 'exit 143' TERM INT HUP
timeout --kill-after=20 "${GPU_TIMEOUT:-900}" taskset -c 0-11,24-35 "$@"
code=$?
kill $watch $guard 2>/dev/null
peak=$(sort -n "$use" | tail -1); [ -z "$GPU_TRACE" ] || cp "$use" "$GPU_TRACE"; rm -f "$use"
# a timeout can leave a browser behind; it belongs to this job, so it goes with it
pkill -KILL -s $$ -f "ms-playwright.*--type=gpu-process" 2>/dev/null
sleep 1
bad=$(journalctl -k --since "@$t0" 2>/dev/null | grep -c "NVRM\|Xid\|blocked for more than")
echo "$(date '+%F %T') end   $$ exit $code after $(($(date +%s) - t0)) s, driver messages $bad, peak $peak MiB" >>"$LOG"
[ "$bad" = 0 ] || echo "gpu.sh: $bad driver messages in the kernel log during this job, see $LOG" >&2
exit $code
