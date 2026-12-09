#!/bin/bash
set -u
[ $# -ge 6 ] || { echo "usage: pi_step.sh STATE_DIR TIMEOUT_S FLOOR_AVAIL_MB NEW_BINARY|- -- COMMAND..."; exit 2; }
STATE=$1 TIMEOUT_S=$2 FLOOR_MB=$3 NEW=$4
shift 4
[ "${1:-}" = "--" ] && shift
SYSTEMCTL=${SYSTEMCTL:-sudo -n systemctl}
SERVICE=${STUDIO_SERVICE:-studio.service}
READY_CMD=${STUDIO_READY_CMD:-curl -fsS --max-time 3 http://127.0.0.1:8070/readyz}
READY_S=${READY_S:-90}
MEMINFO=${MEMINFO:-/proc/meminfo}
mkdir -p "$STATE"

running_pid() { $READY_CMD 2>/dev/null | python3 -c 'import json,sys; print(int(json.load(sys.stdin)["pid"]))' 2>/dev/null; }
avail_mb() { awk '/^MemAvailable:/ {print int($2 / 1024); f=1} END {if (!f) exit 1}' "$MEMINFO"; }
wait_ready() {
  for _ in $(seq 1 "$READY_S"); do PID=$(running_pid) && [ -n "$PID" ] && return 0; sleep 1; done
  return 1
}

wait_ready || { echo "refused: Studio is not ready before the step, nothing changed"; exit 3; }
BIN=$(readlink -f "/proc/$PID/exe")
PRIOR_SHA=$(sha256sum "$BIN" | cut -d' ' -f1)
tr '\0' '\n' < "/proc/$PID/cmdline" > "$STATE/prior_cmdline"
$SYSTEMCTL show -p ExecStart --value "$SERVICE" > "$STATE/prior_execstart"
cp -p "$BIN" "$STATE/prior_binary"
[ "$(sha256sum "$STATE/prior_binary" | cut -d' ' -f1)" = "$PRIOR_SHA" ] || { echo "refused: the copy of $BIN does not match it"; exit 3; }
printf '{"binary":"%s","sha256":"%s","pid":%s}\n' "$BIN" "$PRIOR_SHA" "$PID" > "$STATE/prior.json"

restore() {
  code=$?
  trap - EXIT INT TERM HUP
  [ -n "${STEP:-}" ] && kill -KILL -- "-$STEP" 2>/dev/null
  [ -n "${DOG:-}" ] && kill "$DOG" 2>/dev/null
  if [ "$(sha256sum "$BIN" | cut -d' ' -f1)" != "$PRIOR_SHA" ]; then
    cp -p "$STATE/prior_binary" "$BIN.restore" && mv -f "$BIN.restore" "$BIN"
  fi
  $SYSTEMCTL restart "$SERVICE"
  ok=1
  wait_ready || ok=0
  if [ $ok = 1 ]; then
    [ "$(sha256sum "/proc/$PID/exe" | cut -d' ' -f1)" = "$PRIOR_SHA" ] || ok=0
    tr '\0' '\n' < "/proc/$PID/cmdline" | cmp -s - "$STATE/prior_cmdline" || ok=0
    $SYSTEMCTL show -p ExecStart --value "$SERVICE" | cmp -s - "$STATE/prior_execstart" || ok=0
  fi
  printf '{"step_exit":%s,"restored":%s}\n' "$code" "$([ $ok = 1 ] && echo true || echo false)" > "$STATE/restore.json"
  if [ $ok != 1 ]; then echo "RESTORE FAILED: Studio does not run $BIN $PRIOR_SHA with its prior command line"; exit 9; fi
  exit "$code"
}
trap restore EXIT
trap 'exit 130' INT TERM HUP

A=$(avail_mb) || { echo "MemAvailable reading missing from $MEMINFO"; exit 4; }
[ "$A" -ge "$FLOOR_MB" ] || { echo "MemAvailable $A MB is below the $FLOOR_MB MB floor before the step"; exit 4; }
if [ "$NEW" != "-" ]; then
  cp -p "$NEW" "$BIN.new" && mv -f "$BIN.new" "$BIN" || exit 4
  $SYSTEMCTL restart "$SERVICE"
  wait_ready || { echo "Studio did not come back ready with $NEW"; exit 4; }
fi
setsid -w timeout -k 30 "$TIMEOUT_S" "$@" &
STEP=$!
( while kill -0 "$STEP" 2>/dev/null; do
    A=$(avail_mb) || { echo "MemAvailable reading missing; stopping the step"; kill -TERM -- "-$STEP"; exit; }
    [ "$A" -ge "$FLOOR_MB" ] || { echo "MemAvailable $A MB fell below $FLOOR_MB MB; stopping the step"; kill -TERM -- "-$STEP"; exit; }
    sleep 1
  done ) &
DOG=$!
wait "$STEP"
rc=$?
STEP=
exit "$rc"
