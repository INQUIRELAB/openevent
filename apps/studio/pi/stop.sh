#!/bin/bash
# Signal only the exact supervisor incarnation that start.sh recorded. It records intent, reaps its child,
# and releases timing then camera ownership. Killing studio.pid would cause an unexpected-child restart.
set -eu
exec python3 - "${STUDIO_DIR:-$HOME/.local/share/openevent-studio}" "${STOP_WAIT_S:-25}" <<'PY'
import json, os, pathlib, signal, sys, time
directory = pathlib.Path(sys.argv[1])
receipt = directory / 'studio.wrapper.identity.json'
if not receipt.exists():
    print('no managed Studio supervisor identity')
    raise SystemExit(0)
identity = json.loads(receipt.read_text())
pid = int(identity['pid'])
def same_process():
    try:
        fields = pathlib.Path('/proc/%d/stat' % pid).read_text().rsplit(') ', 1)[1].split()
        boot = pathlib.Path('/proc/sys/kernel/random/boot_id').read_text().strip()
        return fields[0] != 'Z' and int(fields[19]) == identity['start_ticks'] and boot == identity['boot_id']
    except FileNotFoundError:
        return False
if not same_process():
    print('recorded Studio supervisor is no longer running')
    raise SystemExit(0)
os.kill(pid, signal.SIGTERM)
deadline = time.monotonic() + float(sys.argv[2])
while same_process() and time.monotonic() < deadline:
    time.sleep(.05)
if same_process():
    print('Studio supervisor is still ending recordings; identity files remain')
    raise SystemExit(1)
print('stopped Studio supervisor %d' % pid)
PY
