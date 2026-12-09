#!/bin/bash
# Usage on the Pi, after the soak has ended: bash changing_scene.sh <empty-output-dir> [dd|cgroup]
# Order: calibrate one bias pair per target, restore the biases, restart Studio, start the sampler, warm up, measure a
# quiet baseline long enough for the A/A band, then the high phases, every target repeated at least MIN_REPEATS times.
set -euo pipefail
OUT=$(realpath -m "${1:?usage: changing_scene.sh <empty-output-dir> [dd|cgroup]}")
STALL=${2:-dd}
HERE=$(cd "$(dirname "$0")" && pwd)
BASE=http://127.0.0.1:8070
TARGETS=${TARGETS:-600000:5 1600000:5}
MIN_REPEATS=${MIN_REPEATS:-5}
WARM_S=${WARM_S:-600}
BASELINE_S=${BASELINE_S:-660}
READY_S=${READY_S:-180}
LOW_S=${LOW_S:-180}
HIGH_S=${HIGH_S:-120}
STALL_AT_S=${STALL_AT_S:-30}
STALL_S=${STALL_S:-30}
STALL_MAX_BYTES=${STALL_MAX_BYTES:-2147483648}
STALL_FLOOR_BYTES=${STALL_FLOOR_BYTES:-21474836480}
TAIL_S=${TAIL_S:-600}
KEEP_CLIP=${KEEP_CLIP:-0}
OWNER_LOCK=${OWNER_LOCK:-/tmp/pi_soak_owner.lock}
STATE_DIR=${STATE_DIR:-/var/lib/openevent-studio}
REFUSE=${REFUSE:-$STATE_DIR/changing_scene.REFUSE}
DIRTY=${DIRTY:-$STATE_DIR/changing_scene.DIRTY}
DATA=${DATA:-${STUDIO_DIR:-$HOME/.local/share/openevent-studio}/data}
STALLFILE=$DATA/changing_scene_stall.bin

[ "$STALL" = dd ] || [ "$STALL" = cgroup ] || { echo "stall method must be dd or cgroup"; exit 3; }
CYCLE_TARGETS=()
for spec in $TARGETS; do
  t=${spec%%:*}; n=${spec#*:}
  [[ "$t" =~ ^[0-9]+$ && "$n" =~ ^[0-9]+$ && "$spec" == *:* ]] || { echo "TARGETS entries are <events/s>:<repeats>, got '$spec'"; exit 3; }
  [ "$n" -ge "$MIN_REPEATS" ] || { echo "target $t has $n repeats; the check needs at least $MIN_REPEATS"; exit 3; }
  for _ in $(seq 1 "$n"); do CYCLE_TARGETS+=("$t"); done
done
CYCLES=${#CYCLE_TARGETS[@]}
[ "$STALL_S" -le "$HIGH_S" ] && [ $((STALL_AT_S + STALL_S)) -le "$HIGH_S" ] || { echo "the stall must fit inside the high phase"; exit 3; }
[ ! -e "$REFUSE" ] || { echo "REFUSE marker $REFUSE exists: an earlier run did not restore the Pi"; cat "$REFUSE"; exit 3; }
[ ! -e "$DIRTY" ] || { echo "DIRTY marker $DIRTY exists: an earlier run changed the Pi and never confirmed its restore"; cat "$DIRTY"; exit 3; }
mkdir -p "$OUT"
[ -z "$(ls -A "$OUT")" ] || { echo "$OUT is not empty"; exit 3; }
for f in changing_scene.py analyze_soak.py sample_soak.py; do [ -f "$HERE/$f" ] || { echo "missing $HERE/$f"; exit 3; }; done

exec 8>>"$OWNER_LOCK"
flock -n 8 || { echo "$OWNER_LOCK is held: a soak or another reservation owns the Pi"; exit 3; }

cmd() { curl -sf -m 30 -X POST -H 'Content-Type: application/json' -d "$1" "$BASE/api/v1/cmd"; }
state() { curl -sf -m 10 "$BASE/api/v1/state"; }
rate() { state | python3 -c 'import json,sys; print(int(json.load(sys.stdin)["meters"]["stats"]["ev_s"]))'; }
phase() { echo "$1" > "$OUT/phase"; echo "$(date -u +%s.%N) $1" >> "$OUT/phases.log"; }
biases() { cmd "{\"op\":\"sensor.set\",\"args\":{\"controls\":{\"bias_diff_on\":$1,\"bias_diff_off\":$2}}}" > /dev/null; }
wanted() { state | python3 -c 'import json,sys; w=json.load(sys.stdin)["sensor"]["wanted"]; print(w["bias_diff_on"], w["bias_diff_off"])'; }
io_limit() { systemctl show -p IOWriteBandwidthMax --value studio.service; }
ready() { curl -sf -m 10 "$BASE/readyz" > "$1" && python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); sys.exit(0 if d.get("ready") and d.get("source_state") == "streaming" else 1)' "$1"; }

curl -sf -m 10 "$BASE/readyz" > "$OUT/readyz_before.json"
python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); sys.exit(0 if d.get("ready") and d.get("source_state") == "streaming" else 1)' "$OUT/readyz_before.json" \
  || { echo "Studio is not ready and streaming the live camera"; exit 3; }
STUDIO=$(python3 -c 'import json,sys; print(int(json.load(open(sys.argv[1]))["pid"]))' "$OUT/readyz_before.json")
WRAPPER=$(systemctl show -p MainPID --value studio.service)
python3 -B "$HERE/changing_scene.py" locks --pid "$STUDIO" --service-pid "$WRAPPER" > "$OUT/locks_before.json" \
  || { cat "$OUT/locks_before.json"; echo "the service wrapper $WRAPPER does not both parent Studio $STUDIO and alone hold the camera and timing locks"; exit 3; }
state > "$OUT/state_before.json"
read -r ON OFF ON_MIN OFF_MIN ON_MAX OFF_MAX < <(python3 - "$OUT/state_before.json" <<'EOF'
import json, sys
s = json.load(open(sys.argv[1]))["sensor"]
c = {x["name"]: x for x in s["controls"]}
w = s["wanted"]
print(w["bias_diff_on"], w["bias_diff_off"], c["bias_diff_on"]["min"], c["bias_diff_off"]["min"], c["bias_diff_on"]["max"], c["bias_diff_off"]["max"])
EOF
)
IO_SAVED=$(io_limit)
echo "{\"bias_diff_on\": $ON, \"bias_diff_off\": $OFF, \"IOWriteBandwidthMax\": \"$IO_SAVED\"}" > "$OUT/saved_settings.json"
DEV=$(lsblk -no PKNAME "$(findmnt -no SOURCE -T "$DATA")" 2>/dev/null | head -1)
CHILDREN=()
GROUPS_STARTED=()
CLIP=
CLEANED=

stop_group() {
  kill -TERM -- "-$1" 2>/dev/null || true
  for _ in $(seq 1 50); do kill -0 -- "-$1" 2>/dev/null || break; sleep 0.1; done
  kill -KILL -- "-$1" 2>/dev/null || true
  wait "$1" 2>/dev/null || true
}

stop_children() {
  for pid in "${CHILDREN[@]}"; do stop_group "$pid"; done
  CHILDREN=()
}

started() {
  CHILDREN+=("$1"); GROUPS_STARTED+=("$1")
}

cleanup() {
  local code=$? problems=()
  [ -n "$CLEANED" ] && return
  CLEANED=1
  set +e
  stop_children
  for _ in 1 2 3; do
    biases "$ON" "$OFF"
    [ "$(wanted)" = "$ON $OFF" ] && break
    sleep 2
  done
  [ "$(wanted)" = "$ON $OFF" ] || problems+=("biases not restored to bias_diff_on=$ON bias_diff_off=$OFF (now $(wanted))")
  if [ "$STALL" = cgroup ]; then
    sudo -n systemctl set-property --runtime studio.service "IOWriteBandwidthMax=$IO_SAVED"
    [ "$(io_limit)" = "$IO_SAVED" ] || problems+=("studio.service IOWriteBandwidthMax not restored to '$IO_SAVED' (now '$(io_limit)')")
  fi
  rm -f "$STALLFILE"
  [ ! -e "$STALLFILE" ] || problems+=("stall file $STALLFILE not removed")
  if [ -n "$CLIP" ]; then
    cmd '{"op":"record.stop"}' > /dev/null 2>&1
    if [ "$KEEP_CLIP" != 1 ]; then
      for _ in $(seq 1 30); do cmd "{\"op\":\"clip.delete\",\"args\":{\"id\":\"$CLIP\"}}" > /dev/null 2>&1 && { echo "clip $CLIP deleted"; break; }; sleep 2; done
    fi
  fi
  for pid in "${GROUPS_STARTED[@]}"; do
    if kill -0 -- "-$pid" 2>/dev/null; then problems+=("helper process group $pid still alive"); fi
  done
  if [ ${#problems[@]} -gt 0 ]; then
    printf '%s\n' "$(date -u +%FT%TZ) changing_scene.sh run $OUT exit $code" "${problems[@]}" > "$REFUSE"
    printf 'RESTORE FAILED (wrote %s; %s stays): %s\n' "$REFUSE" "$DIRTY" "${problems[*]}"
  else
    rm -f "$DIRTY"
    echo "restored: biases $ON/$OFF, IOWriteBandwidthMax '$IO_SAVED', no stall file, no helper left; cleared $DIRTY"
  fi
  echo "$(date -u +%s.%N) end exit=$code restored=$([ ${#problems[@]} -eq 0 ] && echo yes || echo no)" >> "$OUT/phases.log"
}
printf '%s\n' "$(date -u +%FT%TZ) changing_scene.sh pid $$ output $OUT is about to change the Pi" \
  "saved bias_diff_on=$ON bias_diff_off=$OFF IOWriteBandwidthMax='$IO_SAVED' stall file $STALLFILE" > "$DIRTY.tmp"
sync
mv "$DIRTY.tmp" "$DIRTY"
set -m
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
trap 'exit 129' HUP

writer_stall() {
  local cycle=$1
  sleep "$STALL_AT_S"
  echo "$(date -u +%s.%N) stall_start $STALL" >> "$OUT/phases.log"
  if [ "$STALL" = cgroup ]; then
    sudo -n systemctl set-property --runtime studio.service "IOWriteBandwidthMax=/dev/$DEV 64K"
    sleep "$STALL_S"
    sudo -n systemctl set-property --runtime studio.service "IOWriteBandwidthMax=$IO_SAVED"
  else
    local free
    free=$(df -B1 --output=avail "$DATA" | tail -1 | tr -d ' ')
    if [ "$free" -lt $((STALL_MAX_BYTES + STALL_FLOOR_BYTES)) ]; then
      echo "$(date -u +%s.%N) stall_skipped free=$free" >> "$OUT/phases.log"
      return 0
    fi
    timeout --foreground "$STALL_S" dd if=/dev/zero of="$STALLFILE" bs=4M count=$((STALL_MAX_BYTES / 4194304)) oflag=direct status=none || true
    echo "$(date -u +%s.%N) stall_bytes $(stat -c %s "$STALLFILE" 2>/dev/null || echo 0)" >> "$OUT/phases.log"
    rm -f "$STALLFILE"
  fi
  echo "$(date -u +%s.%N) stall_end" >> "$OUT/phases.log"
}

phase calibrate
BASE_RATE=$(rate)
STEP=-2
biases $((ON - 4 > ON_MIN ? ON - 4 : ON_MIN)) $((OFF - 4 > OFF_MIN ? OFF - 4 : OFF_MIN)); sleep 5; DOWN=$(rate)
biases $((ON + 4 < ON_MAX ? ON + 4 : ON_MAX)) $((OFF + 4 < OFF_MAX ? OFF + 4 : OFF_MAX)); sleep 5; UP=$(rate)
[ "$UP" -gt "$DOWN" ] && STEP=2
declare -A HI_ON_OF HI_OFF_OF RATE_OF
CAL=
for t in $(printf '%s\n' "${CYCLE_TARGETS[@]}" | sort -nu); do
  HI_ON=$ON; HI_OFF=$OFF; R=$BASE_RATE
  while [ "$R" -lt "$t" ]; do
    NEXT_ON=$((HI_ON + STEP)); NEXT_OFF=$((HI_OFF + STEP))
    if [ "$NEXT_ON" -lt "$ON_MIN" ] || [ "$NEXT_OFF" -lt "$OFF_MIN" ] || [ "$NEXT_ON" -gt "$ON_MAX" ] || [ "$NEXT_OFF" -gt "$OFF_MAX" ]; then break; fi
    HI_ON=$NEXT_ON; HI_OFF=$NEXT_OFF
    biases "$HI_ON" "$HI_OFF"; sleep 5; R=$(rate)
  done
  [ "$HI_ON" != "$ON" ] || { echo "calibration found no bias that raises the rate toward $t"; exit 4; }
  [ "$R" -ge "$t" ] || { echo "calibration stopped at $R ev/s (bias $HI_ON/$HI_OFF at its limit), below the target $t"; exit 4; }
  HI_ON_OF[$t]=$HI_ON; HI_OFF_OF[$t]=$HI_OFF; RATE_OF[$t]=$R
  CAL="$CAL{\"target\": $t, \"bias_diff_on\": $HI_ON, \"bias_diff_off\": $HI_OFF, \"rate\": $R},"
done
biases "$ON" "$OFF"
[ "$(wanted)" = "$ON $OFF" ] || { echo "biases not back at $ON/$OFF before the restart"; exit 4; }
echo "{\"base_rate\": $BASE_RATE, \"probe_down\": $DOWN, \"probe_up\": $UP, \"targets\": [${CAL%,}]}" > "$OUT/calibration.json"
cat "$OUT/calibration.json"
CAL_END=$(date -u +%s.%N)

phase restart
sudo -n systemctl restart studio.service
for _ in $(seq 1 "$READY_S"); do ready "$OUT/readyz_after_restart.json" 2>/dev/null && break; sleep 1; done
ready "$OUT/readyz_after_restart.json" || { echo "Studio did not come back ready and streaming within $READY_S s of its restart"; exit 4; }
STUDIO=$(python3 -c 'import json,sys; print(int(json.load(open(sys.argv[1]))["pid"]))' "$OUT/readyz_after_restart.json")
WRAPPER=$(systemctl show -p MainPID --value studio.service)
python3 -B "$HERE/changing_scene.py" locks --pid "$STUDIO" --service-pid "$WRAPPER" > "$OUT/locks_after_restart.json" \
  || { cat "$OUT/locks_after_restart.json"; echo "after the restart the service wrapper $WRAPPER does not parent Studio $STUDIO and alone hold both locks"; exit 3; }
[ "$(wanted)" = "$ON $OFF" ] || { echo "Studio came back with biases $(wanted), not $ON/$OFF"; exit 4; }

TOTAL=$((WARM_S + BASELINE_S + CYCLES * (LOW_S + HIGH_S) + TAIL_S + 60))
phase warmup
python3 -B "$HERE/changing_scene.py" sample --output "$OUT/samples.jsonl" --seconds "$TOTAL" --interval 10 --phase-file "$OUT/phase" --pid "$STUDIO" --service-pid "$WRAPPER" &
started $!
CLIP=$(cmd '{"op":"record.start"}' | python3 -c 'import json,sys; print(json.load(sys.stdin)["result"]["clip_id"])')
echo "recording clip $CLIP"
sleep "$WARM_S"
WARM_END=$(date -u +%s.%N)
phase baseline
CYCLE_JSON=
for c in $(seq 1 "$CYCLES"); do
  t=${CYCLE_TARGETS[$((c - 1))]}
  CYCLE_JSON="$CYCLE_JSON{\"cycle\": $c, \"target\": $t, \"bias_diff_on\": ${HI_ON_OF[$t]}, \"bias_diff_off\": ${HI_OFF_OF[$t]}, \"calibrated_rate\": ${RATE_OF[$t]}},"
done
echo "{\"calibration_end_epoch\": $CAL_END, \"studio_pid\": $STUDIO, \"warmup_end_epoch\": $WARM_END, \"baseline_s\": $BASELINE_S, \"min_repeats\": $MIN_REPEATS, \"cycles\": [${CYCLE_JSON%,}]}" > "$OUT/schedule.json"
sleep "$BASELINE_S"

for c in $(seq 1 "$CYCLES"); do
  phase "low_$c"; sleep "$LOW_S"
  t=${CYCLE_TARGETS[$((c - 1))]}
  phase "high_$c"; biases "${HI_ON_OF[$t]}" "${HI_OFF_OF[$t]}"
  python3 -B "$HERE/changing_scene.py" writer --output "$OUT/writer.jsonl" --seconds "$HIGH_S" --interval 1 --pid "$STUDIO" --phase "high_$c" &
  PROBE=$!; started "$PROBE"
  writer_stall "$c" &
  STALL_PID=$!; started "$STALL_PID"
  sleep "$HIGH_S"
  wait "$STALL_PID" || true
  wait "$PROBE" || true
  stop_group "$STALL_PID"; stop_group "$PROBE"
  CHILDREN=("${CHILDREN[0]}")
  biases "$ON" "$OFF"
done
phase tail
sleep "$TAIL_S"
cmd '{"op":"record.stop"}' > "$OUT/record_stop.json" || true
sleep 15
stop_children
state > "$OUT/state_after.json"
python3 -B "$HERE/changing_scene.py" locks --pid "$STUDIO" --service-pid "$WRAPPER" > "$OUT/locks_after.json" || true
python3 -B "$HERE/changing_scene.py" check --samples "$OUT/samples.jsonl" --writer "$OUT/writer.jsonl" \
  --schedule "$OUT/schedule.json" --phases "$OUT/phases.log" --min-repeats "$MIN_REPEATS" | tee "$OUT/verdict.txt"
