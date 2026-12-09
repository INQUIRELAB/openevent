#!/bin/bash
# Runs changing_scene.sh against the stubs with a sensor whose bias limit holds the rate below the high target, and
# checks that the script refuses the run before restarting Studio. TOOLS picks the script under test.
H=$(cygpath -u "$TEMP" 2>/dev/null || echo "${TMPDIR:-/tmp}")/changing_scene_calibration; T=${TOOLS:-$(cd "$(dirname "$0")" && pwd)}
S=$(cd "$(dirname "$0")" && pwd)
rm -rf "$H"; mkdir -p "$H/data" "$H/case"; cp -r "$S/fixtures/changing_scene_stubs" "$H/bin"; F="$H/case"
echo '{"sensor":{"wanted":{"bias_diff_on":10,"bias_diff_off":10},"controls":[{"name":"bias_diff_on","min":0,"max":20},{"name":"bias_diff_off","min":0,"max":20}]}}' > "$F/state.json"
echo "/dev/mmcblk0 50M" > "$F/io"
( export FAKE="$F" PATH="$H/bin:$PATH" REFUSE="$F/REFUSE" DIRTY="$F/DIRTY" DATA="$H/data" OWNER_LOCK="$F/owner.lock" WARM_S=2 BASELINE_S=2 LOW_S=1 HIGH_S=3 \
    STALL_AT_S=1 STALL_S=1 TAIL_S=1 STALL_MAX_BYTES=8388608 STALL_FLOOR_BYTES=0 TARGETS="600000:5 1600000:5" READY_S=5
  bash "$T/changing_scene.sh" "$F/out" dd > "$F/run.log" 2>&1; echo $? > "$F/exit" )
fails=()
[ "$(cat "$F/exit")" = 4 ] || fails+=("CALIBRATION_BELOW_TARGET_REFUSED: exit $(cat "$F/exit")")
grep -q "below the target 1600000" "$F/run.log" || fails+=("CALIBRATION_BELOW_TARGET_NAMED")
! grep -q " restart$" "$F/out/phases.log" 2>/dev/null || fails+=("NO_RESTART_AFTER_A_FAILED_CALIBRATION")
[ ! -e "$F/restarted" ] || fails+=("STUDIO_NOT_RESTARTED")
grep -q '"bias_diff_on":10,"bias_diff_off":10\|"bias_diff_on": 10, "bias_diff_off": 10' "$F/state.json" || fails+=("BIASES_RESTORED")
[ ${#fails[@]} -eq 0 ] && echo "CALIBRATION OK" || { printf '%s\n' "${fails[@]}"; exit 1; }
