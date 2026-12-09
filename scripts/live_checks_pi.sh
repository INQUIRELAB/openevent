#!/bin/bash
# Live checks on the GenX320 (owns the camera while it runs). Optionally stops a local viewer on :8080 by PID, runs
# checks pinned to CPU 2, then (EXIT trap) restores the original test_pattern and restarts VIEWER_START if set.
# Does not switch drivers or touch kernel modules. usage: live_checks_pi.sh <log-dir> [full|repeat]
#   full: every check below; repeat: 5 x 10 s real-scene bench and 3 x 10 s test-pattern bench only;
#   gapcheck: 10 x 10 s real-scene bench, then one stall and one injected drop (sensor-time witness of lost frames)
#   final: 5 real-scene benches, scene stall and drop, 3 test-pattern benches, test-pattern drop (the final binary)
set -u
L=$1; MODE=${2:-full}; mkdir -p "$L"
REPO=$(cd "$(dirname "$0")/.." && pwd)
UE=${UE:-$REPO/target/release/event-vision-sdk}
# optional: GENX_DRIVER (driver control script), VIEWER_START (restarts a local viewer on a port),
# OPENEB_SUMS (OpenEB summary script for a .raw file)
S=/dev/v4l-subdev2
orig=$(v4l2-ctl -d $S -C test_pattern | awk '{print $2}')
echo "start $(date -u +%FT%TZ) original test_pattern=$orig event-vision-sdk=$(sha256sum $UE | cut -c1-16)" | tee "$L/live.log"
[ -n "${GENX_DRIVER:-}" ] && "$GENX_DRIVER" status >> "$L/live.log" 2>&1
restore() {
  v4l2-ctl -d $S -c test_pattern="$orig"
  echo "restored: $(v4l2-ctl -d $S -C test_pattern)" | tee -a "$L/live.log"
  [ -n "${VIEWER_START:-}" ] && "$VIEWER_START" 8080 >> "$L/live.log" 2>&1
  sleep 3
  echo "health $(curl -s localhost:8080/health)" | tee -a "$L/live.log"
  echo "end $(date -u +%FT%TZ)" | tee -a "$L/live.log"
}
trap restore EXIT
pid=$(ss -ltnpH "sport = :8080" | sed -n 's/.*pid=\([0-9]*\).*/\1/p' | head -1)
echo "stopping viewer on :8080 pid=$pid" | tee -a "$L/live.log"
[ -n "$pid" ] && kill -TERM "$pid" && while kill -0 "$pid" 2>/dev/null; do sleep 0.2; done
run() {
  tag=$1; shift
  echo "=== $tag: $*" | tee -a "$L/live.log"
  env PSEE_VAR_V4L2_BSIZE=1 V4L2_HEAP=vidbuf_cached taskset -c 2 "$@" > "$L/$tag.txt" 2>&1
  echo "rc=$?" >> "$L/$tag.txt"
  tee -a "$L/live.log" < "$L/$tag.txt"
}
if [ "$MODE" = final ]; then
  for r in 1 2 3 4 5; do run scene_bench_f$r $UE bench --secs 10; done
  run scene_stall_f $UE bench --secs 5 --inject-stall-at 100 --inject-stall-ms 400
  run scene_inject_drop_f $UE bench --secs 5 --inject-drop 100
  v4l2-ctl -d $S -c test_pattern=2
  echo "set: $(v4l2-ctl -d $S -C test_pattern)" | tee -a "$L/live.log"
  for r in 1 2 3; do run tp2_bench_f$r $UE bench --secs 10; done
  run tp2_inject_drop_f $UE bench --secs 5 --inject-drop 300
  exit 0
fi
if [ "$MODE" = gapcheck ]; then
  for r in 1 2 3 4 5 6 7 8 9 10; do run scene_bench_g$r $UE bench --secs 10; done
  run scene_stall_g $UE bench --secs 5 --inject-stall-at 100 --inject-stall-ms 400
  run scene_inject_drop_g $UE bench --secs 5 --inject-drop 100
  exit 0
fi
if [ "$MODE" = repeat ]; then
  for r in 1 2 3 4 5; do run scene_bench_r$r $UE bench --secs 10; done
  v4l2-ctl -d $S -c test_pattern=2
  echo "set: $(v4l2-ctl -d $S -C test_pattern)" | tee -a "$L/live.log"
  for r in 1 2 3; do run tp2_bench_r$r $UE bench --secs 10; done
  exit 0
fi
# 1. real scene (test pattern off)
run scene_bench $UE bench --secs 10
run scene_capture $UE capture --secs 5 --out "$L/scene_capture.raw"
$UE info "$L/scene_capture.raw" > "$L/scene_capture.info.txt" 2>&1
[ -n "${OPENEB_SUMS:-}" ] && python3 "$OPENEB_SUMS" "$L/scene_capture.raw" > "$L/scene_capture.openeb.txt" 2>&1
$UE hash "$L/scene_capture.raw" --seeds 2 > "$L/scene_capture.hash.txt" 2>&1
cat "$L/scene_capture.info.txt" "$L/scene_capture.openeb.txt" "$L/scene_capture.hash.txt" | tee -a "$L/live.log"
run scene_inject_drop $UE bench --secs 5 --inject-drop 100
run scene_stall $UE bench --secs 5 --inject-stall-at 100 --inject-stall-ms 400
# 2. sensor test pattern 2 (Readout Pattern, ~190 M ev/s)
v4l2-ctl -d $S -c test_pattern=2
echo "set: $(v4l2-ctl -d $S -C test_pattern)" | tee -a "$L/live.log"
for r in 1 2 3; do run tp2_bench_$r $UE bench --secs 10; done
run tp2_inject_drop $UE bench --secs 5 --inject-drop 300
run tp2_stall $UE bench --secs 5 --inject-stall-at 300 --inject-stall-ms 400
