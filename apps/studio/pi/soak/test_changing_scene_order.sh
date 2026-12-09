#!/bin/bash
# Runs changing_scene.sh against the stubs and checks the diagnostic order: probes, restart, sampler, warm-up, quiet
# baseline, then the high phases, each target at least MIN_REPEATS times. TOOLS picks the script under test.
H=$(cygpath -u "$TEMP" 2>/dev/null || echo "${TMPDIR:-/tmp}")/changing_scene_order; T=${TOOLS:-$(cd "$(dirname "$0")" && pwd)}
S=$(cd "$(dirname "$0")" && pwd)
rm -rf "$H"; mkdir -p "$H/data" "$H/case"; cp -r "$S/fixtures/changing_scene_stubs" "$H/bin"; F="$H/case"
echo '{"sensor":{"wanted":{"bias_diff_on":10,"bias_diff_off":10},"controls":[{"name":"bias_diff_on","min":0,"max":60},{"name":"bias_diff_off","min":0,"max":60}]}}' > "$F/state.json"
echo "/dev/mmcblk0 50M" > "$F/io"
( export FAKE="$F" PATH="$H/bin:$PATH" REFUSE="$F/REFUSE" DIRTY="$F/DIRTY" DATA="$H/data" OWNER_LOCK="$F/owner.lock" WARM_S=2 BASELINE_S=2 LOW_S=1 HIGH_S=3 \
    STALL_AT_S=1 STALL_S=1 TAIL_S=1 STALL_MAX_BYTES=8388608 STALL_FLOOR_BYTES=0 TARGETS="600000:5 1600000:5" CYCLES=10 TARGET=1600000 READY_S=5
  bash "$T/changing_scene.sh" "$F/out" dd > "$F/run.log" 2>&1 )
"${REAL_PY:-python}" - "$F" <<'PY'
import json, sys
from pathlib import Path
F = Path(sys.argv[1]); fails = []
marks = [(float(a), b) for a, b in (l.split()[:2] for l in (F / "out/phases.log").read_text().splitlines()) if not b.startswith(("stall", "end"))]
first = {}
for t, name in marks:
    first.setdefault(name, t)
order = ["calibrate", "restart", "warmup", "baseline", "high_1"]
if not all(n in first for n in order) or [first[n] for n in order] != sorted(first[n] for n in order):
    fails.append(f"ORDER calibrate < restart < warmup < baseline < high_1: {[(n, first.get(n)) for n in order]}")
rows = [json.loads(l) for l in (F / "out/samples.jsonl").read_text().splitlines() if l.strip()]
if not rows or "restart" not in first or rows[0]["epoch"] < first["restart"]:
    fails.append("SAMPLER_STARTS_AFTER_THE_RESTART")
highs = [n for _, n in marks if n.startswith("high_")]
if len(highs) < 10:
    fails.append(f"REPEATS_PER_TARGET: {len(highs)} high phases for two targets x 5")
sched = json.loads((F / "out/schedule.json").read_text())
targets = [c.get("target") for c in sched.get("cycles", [])]
if sorted(set(targets)) != [600000, 1600000] or min(targets.count(t) for t in set(targets)) < 5:
    fails.append(f"SCHEDULE_NAMES_EACH_CYCLE_TARGET {targets}")
if json.loads((F / "state.json").read_text())["sensor"]["wanted"] != {"bias_diff_on": 10, "bias_diff_off": 10}:
    fails.append("BIASES_RESTORED")
print("\n".join(fails) or "ORDER OK")
sys.exit(1 if fails else 0)
PY
