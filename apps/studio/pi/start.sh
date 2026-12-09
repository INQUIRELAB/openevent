#!/bin/bash
# Start the canonical supervisor. studio.wrapper.pid is its pid; studio.pid is its current child.
set -eu
D=${STUDIO_DIR:-$HOME/.local/share/openevent-studio}
export STUDIO_DIR="$D"
mkdir -p "$D"
# A live pid is not enough: after a reboot another process can hold the old pid. Match boot id and start time as stop.sh does.
if python3 - "$D/studio.wrapper.identity.json" <<'PY'
import json, pathlib, sys
try:
    identity = json.loads(pathlib.Path(sys.argv[1]).read_text())
    fields = pathlib.Path('/proc/%d/stat' % int(identity['pid'])).read_text().rsplit(') ', 1)[1].split()
    boot = pathlib.Path('/proc/sys/kernel/random/boot_id').read_text().strip()
    same = fields[0] != 'Z' and int(fields[19]) == identity['start_ticks'] and boot == identity['boot_id']
except (OSError, ValueError, KeyError, IndexError):
    same = False
raise SystemExit(0 if same else 1)
PY
then
  echo "Studio supervisor already runs, pid $(cat "$D/studio.wrapper.pid")"
  exit 0
fi
rm -f "$D/studio.wrapper.pid" "$D/studio.wrapper.identity.json"
setsid bash "$D/studio_yield.sh" --port 8070 --bind 0.0.0.0 --data "$D/data" "$@" >> "$D/studio_yield.log" 2>&1 < /dev/null &
for (( i=0; i<50; i++ )); do
  [ -s "$D/studio.wrapper.pid" ] && break
  sleep .1
done
if [ -s "$D/studio.wrapper.pid" ]; then
  echo "Studio supervisor pid $(cat "$D/studio.wrapper.pid"); camera readiness: http://localhost:8070/readyz"
else
  echo "Studio supervisor did not start; see $D/studio_yield.log"
  exit 1
fi
