#!/usr/bin/env python3
import argparse
from datetime import datetime
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import sys
import time
import urllib.request

HERE = Path(__file__).resolve().parent
LOCKS = {"camera": "/tmp/genx_camera.lock", "timing": "/tmp/pi_timing.lock"}
WRAPPER_SCRIPT = "studio_yield.py"
WRITER_KEY = re.compile(r"queue|pending|backlog|lag|latency|unwritten|behind", re.I)
STALL_RATE_DROP = 0.5
TARGET_TOLERANCE = 0.15
REQUIRED = ["studio_memory", "studio_smaps", "acquisition", "memory_lock", "input_history", "host_pressure", "host_swap",
            "swap_traffic", "swap_owners"]


def module(name):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def get(url, timeout=5):
    with urllib.request.urlopen(url, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def fields(path):
    return dict(line.split(":", 1) for line in Path(path).read_text().splitlines() if ":" in line)


def lock_identity(path):
    stat = os.stat(path)
    return os.major(stat.st_dev), os.minor(stat.st_dev), stat.st_ino


def lock_holders(proc, studio_pid, service_pid, identity=lock_identity):
    parent = int(fields(proc / str(studio_pid) / "status")["PPid"].strip())
    cmdline = (proc / str(service_pid) / "cmdline").read_bytes().split(b"\0")
    script = any(Path(part.decode(errors="replace")).name == WRAPPER_SCRIPT for part in cmdline)
    result = {"ancestry": {"service_pid": service_pid, "studio_pid": studio_pid, "studio_parent": parent,
                           "wrapper_cmdline_ok": script, "ok": script and parent == service_pid}, "locks": {}}
    raw = (proc / "locks").read_text().splitlines()
    for name, path in LOCKS.items():
        device = identity(path)
        holders, waiters = [], []
        for line in raw:
            parts = line.split()
            waiting = len(parts) > 1 and parts[1] == "->"
            if waiting:
                parts.pop(1)
            if len(parts) < 8 or parts[1] != "FLOCK":
                continue
            major, minor, inode = parts[5].split(":")
            if (int(major, 16), int(minor, 16), int(inode)) == device:
                (waiters if waiting else holders).append(int(parts[4]))
        if holders or waiters:
            result["locks"][name] = {"path": path, "holders": holders, "waiters": waiters,
                                     "held_by_service_wrapper": holders == [service_pid] and not waiters}
    return result


def locks_ok(value):
    return (isinstance(value, dict) and dict(value.get("ancestry") or {}).get("ok") is True
            and isinstance(value.get("locks"), dict) and set(value["locks"]) == set(LOCKS)
            and all(x.get("held_by_service_wrapper") is True and not x.get("waiters") for x in value["locks"].values()))


def soak_sampler(proc, pid):
    S = module("sample_soak")
    sampler = S.Sampler.__new__(S.Sampler)
    sampler.proc, sampler.identity_cache = proc, {}
    sampler.boot_id = (proc / "sys/kernel/random/boot_id").read_text().strip()
    sampler.studio_pid = lambda errors: pid
    return sampler


def writer_fields(state):
    found = {}
    def walk(value, path):
        if isinstance(value, dict):
            for key, child in value.items():
                walk(child, path + [str(key)])
        elif isinstance(value, list):
            for n, child in enumerate(value):
                walk(child, path + [str(n)])
        elif isinstance(value, (int, float)) and not isinstance(value, bool) and path and WRITER_KEY.search(path[-1]):
            found[".".join(path)] = value
    meters = (state or {}).get("meters") or {}
    walk({"rec": meters.get("rec"), "storage": meters.get("storage")}, [])
    return found


def sample(args):
    proc, out = Path("/proc"), Path(args.output)
    sampler = soak_sampler(proc, args.pid)
    end = time.monotonic() + args.seconds
    with out.open("a", encoding="utf-8") as stream:
        while time.monotonic() < end:
            started, errors = time.monotonic(), []
            row = {"type": "sample", "epoch": time.time(), "phase": Path(args.phase_file).read_text().strip()
                   if Path(args.phase_file).exists() else None}
            for name, action in (("state", lambda: get(args.base_url + "/api/v1/state")),
                                 ("readyz", lambda: get(args.base_url + "/readyz")),
                                 ("locks", lambda: lock_holders(proc, args.pid, args.service_pid))):
                try:
                    row[name] = action()
                except Exception as exc:
                    errors.append({"field": name, "error": f"{type(exc).__name__}: {exc}"})
            row["studio"] = sampler.studio(errors)
            row["host_memory"] = sampler.host_memory(errors)
            row["errors"] = errors
            stream.write(json.dumps(row) + "\n")
            stream.flush()
            time.sleep(max(0.0, args.interval - (time.monotonic() - started)))


def writer(args):
    proc, out = Path("/proc"), Path(args.output)
    end = time.monotonic() + args.seconds
    with out.open("a", encoding="utf-8") as stream:
        while time.monotonic() < end:
            started, row = time.monotonic(), {"epoch": time.time(), "phase": args.phase, "errors": []}
            try:
                row["write_bytes"] = int(fields(proc / str(args.pid) / "io")["write_bytes"])
            except Exception as exc:
                row["errors"].append(f"io: {type(exc).__name__}: {exc}")
            try:
                row["writer"] = writer_fields(get(args.base_url + "/api/v1/state", timeout=2))
            except Exception as exc:
                row["errors"].append(f"state: {type(exc).__name__}: {exc}")
            stream.write(json.dumps(row) + "\n")
            stream.flush()
            time.sleep(max(0.0, args.interval - (time.monotonic() - started)))


def locks(args):
    result = lock_holders(Path("/proc"), args.pid, args.service_pid)
    print(json.dumps(result))
    return 0 if locks_ok(result) else 1


def nested(row, *keys):
    for key in keys:
        row = row.get(key) if isinstance(row, dict) else None
    return row


def stall_windows(phases_path):
    windows, start, written = [], None, None
    for line in Path(phases_path).read_text().splitlines():
        parts = line.split()
        if len(parts) < 2:
            continue
        if parts[1] == "stall_start":
            start, written = float(parts[0]), None
        elif parts[1] == "stall_bytes":
            written = int(parts[2])
        elif parts[1] == "stall_end" and start is not None:
            windows.append({"start": start, "end": float(parts[0]), "bytes": written})
            start = None
    return windows


def writer_effect(rows, windows):
    effects = []
    for w in windows:
        inside = [r for r in rows if w["start"] <= r["epoch"] <= w["end"] and "write_bytes" in r]
        before = [r for r in rows if w["start"] - 25 <= r["epoch"] < w["start"] and "write_bytes" in r]
        def rate(points):
            return (points[-1]["write_bytes"] - points[0]["write_bytes"]) / (points[-1]["epoch"] - points[0]["epoch"]) \
                if len(points) > 1 and points[-1]["epoch"] > points[0]["epoch"] else None
        queue = {}
        for key in {k for r in inside + before for k in r.get("writer", {})}:
            values = [r["writer"][key] for r in inside if key in r.get("writer", {})]
            base = [r["writer"][key] for r in before if key in r.get("writer", {})]
            if values and base:
                queue[key] = {"before_max": max(base), "during_max": max(values)}
        r0, r1 = rate(before), rate(inside)
        dropped = r0 is not None and r1 is not None and r0 > 0 and r1 < STALL_RATE_DROP * r0
        rose = any(v["during_max"] > v["before_max"] for v in queue.values())
        effects.append({"start": w["start"], "seconds": w["end"] - w["start"], "bytes": w["bytes"],
                        "studio_write_bps_before": r0, "studio_write_bps_during": r1,
                        "writer_fields": queue, "studio_writer_stalled": dropped or rose})
    return effects


def loss_findings(A, samples):
    failures, unknown, increments = [], [], {}
    ledgers = [nested(r, "state", "meters", "ledger") for r in samples]
    if not samples or any(not isinstance(x, dict) for x in ledgers):
        unknown.append(f"{sum(not isinstance(x, dict) for x in ledgers)} samples lack Studio's loss ledger state.meters.ledger")
        return failures, unknown, increments
    flags = [nested(x, "live_accounting", "clean_except_declared") for x in ledgers]
    if any(f is False for f in flags):
        failures.append("Studio ledger reported loss outside declared records")
    if any(not isinstance(f, bool) for f in flags):
        unknown.append(f"{sum(not isinstance(f, bool) for f in flags)} samples lack the ledger's clean_except_declared")
    counters = sorted(k for k in A.COUNTER_SCHEMA if A.counter_kind("meters.ledger." + k) == "data_loss")
    for key in counters:
        values = [A.number(x.get(key)) for x in ledgers]
        if any(v is None for v in values):
            unknown.append(f"{sum(v is None for v in values)} samples lack ledger counter {key}")
            continue
        increments[key] = values[-1] - values[0]
        if any(b < a for a, b in zip(values, values[1:])):
            unknown.append(f"ledger counter {key} went backwards")
        if increments[key] > 0:
            failures.append(f"ledger counter {key} rose by {increments[key]:g} during the diagnostic")
    return failures, unknown, increments


def high_windows(phases_path):
    marks = []
    for line in Path(phases_path).read_text().splitlines():
        parts = line.split()
        if len(parts) == 2 and not parts[1].startswith("stall"):
            marks.append((float(parts[0]), parts[1]))
    return {int(name[5:]): (start, marks[n + 1][0] if n + 1 < len(marks) else math.inf)
            for n, (start, name) in enumerate(marks) if re.fullmatch(r"high_\d+", name)}


def order_findings(schedule, samples, retention, phases_path, interval, min_repeats):
    unknown = []
    calibrated = schedule.get("calibration_end_epoch")
    first = next((r for r in samples if r["studio"].get("proc_age_s") is not None), None)
    if calibrated is None or first is None or first["epoch"] - first["studio"]["proc_age_s"] <= calibrated:
        unknown.append("Studio was not restarted after the bias calibration, so the probes may have raised its high-water "
                       "before the quiet baseline")
    judged = [p for p in retention["peaks"] if p["kind"] == "judged"]
    band_end = retention.get("calibration_last_utc")
    early = [p for p in retention["peaks"] if p["kind"] != "judged" or band_end is None or p["start_utc"] <= band_end]
    if early:
        unknown.append(f"{len(early)} high-input phases came before the quiet baseline finished calibrating the A/A band")
    cycles = {c["cycle"]: c["target"] for c in schedule.get("cycles") or []}
    if not cycles:
        unknown.append("the schedule names no target per cycle")
        return unknown
    for c in schedule.get("cycles") or []:
        reached = c.get("calibrated_rate")
        if not isinstance(reached, (int, float)) or reached < c["target"]:
            unknown.append(f"cycle {c['cycle']}: calibration reached {reached} ev/s, below its target {c['target']} ev/s")
    windows = high_windows(phases_path)
    groups = {t: [] for t in cycles.values()}
    for p in judged:
        start = datetime.fromisoformat(p["start_utc"]).timestamp()
        cycle = next((c for c, (a, b) in windows.items() if a - interval <= start < b), None)
        if cycle not in cycles:
            unknown.append(f"peak at {p['start_utc']} lies outside every scheduled high phase")
            continue
        target = cycles[cycle]
        if not (1 - TARGET_TOLERANCE) * target <= p["magnitude_ev_s"] <= (1 + TARGET_TOLERANCE) * target:
            unknown.append(f"cycle {cycle}: peak {p['magnitude_ev_s']:.0f} ev/s is not within {TARGET_TOLERANCE:.0%} of its "
                           f"scheduled target {target} ev/s")
        groups[target].append(p["magnitude_ev_s"])
    for target, sizes in sorted(groups.items()):
        if len(sizes) < min_repeats:
            unknown.append(f"target {target} ev/s: {len(sizes)} peaks after the baseline; {min_repeats} needed")
        elif max(sizes) > 1.15 * statistics_median(sizes) or min(sizes) < 0.85 * statistics_median(sizes):
            unknown.append(f"target {target} ev/s: peaks differ by more than 15% from their median, so they are not identical")
    return unknown


def check(args):
    A = module("analyze_soak")
    rows = [json.loads(line) for line in Path(args.samples).read_text(encoding="utf-8").splitlines() if line.strip()]
    schedule = json.loads(Path(args.schedule).read_text(encoding="utf-8"))
    for n, row in enumerate(rows):
        row["_line"], row["_time"] = n + 1, row.get("epoch")
        row["workload_id"] = "changing_scene"
    samples = [r for r in rows if isinstance(r.get("studio"), dict) and r["studio"].get("pid") is not None]
    failures, unknown, notes = [], [], []
    if len(samples) < len(rows):
        unknown.append(f"{len(rows) - len(samples)} samples lack Studio process readings")
    pids = {r["studio"]["pid"] for r in samples}
    if len(pids) != 1:
        failures.append(f"Studio restarted during the run (pids {sorted(pids)})")
    if any(nested(r, "readyz", "source_state") != "streaming" for r in samples):
        unknown.append("Studio was not streaming the live camera in every sample")
    foreign = [r for r in rows if not locks_ok(r.get("locks"))]
    if foreign:
        unknown.append(f"{len(foreign)} samples lack proof that the attested service wrapper, Studio's parent, alone held "
                       f"both the camera and timing locks")
    warm_end = schedule["warmup_end_epoch"]
    age_at_warm_end = next((r["studio"]["proc_age_s"] - (r["epoch"] - warm_end) for r in samples
                            if r["epoch"] >= warm_end and r["studio"].get("proc_age_s") is not None), None)
    policy = dict(A.RETENTION_DEFAULTS, warmup_seconds=age_at_warm_end or math.inf, min_steady_seconds=1200,
                  calibration_seconds=600, interval_seconds=args.interval, rss_budget_bytes=args.budget_bytes,
                  predeclared=True, workloads=["changing_scene"], memory_locked=True, psi_full_max_fraction=0.001,
                  acceptance=args.acceptance, capacity_inventory=args.capacity_inventory or None, require=REQUIRED)
    memory = A.resource_analysis(samples, [], None, policy)
    memory["memory_policy"] = policy
    memory_failures, memory_unknown, pending = A.memory_findings(memory)
    failures += memory_failures
    unknown += memory_unknown + (["the leak test is pending"] if pending else [])
    label = A.acceptance_label(memory)
    inc = memory["incarnations"][0] if memory["incarnations"] else None
    retention = inc["retention"] if inc else {"peaks": [], "aa_differences_mb": [], "bases": [], "verdict": {}}
    verdict = retention.get("verdict") or {"status": "UNKNOWN", "growth_mb": None, "limit_mb": None}
    unknown += order_findings(schedule, samples, retention, args.phases, args.interval, args.min_repeats)
    if not any(nested(r, "state", "meters", "memory", "heap_live_bytes") is not None for r in samples):
        notes.append("live heap not reported by Studio (state.meters.memory.heap_live_bytes)")
    writes = [json.loads(line) for line in Path(args.writer).read_text(encoding="utf-8").splitlines() if line.strip()] \
        if args.writer and Path(args.writer).exists() else []
    effects = writer_effect(writes, stall_windows(args.phases))
    stalled = sum(e["studio_writer_stalled"] for e in effects)
    if stalled < args.min_repeats:
        unknown.append(f"Studio's own writer measurably stalled in {stalled} of {len(effects)} stall windows; "
                       f"{args.min_repeats} needed")
    loss_failures, loss_unknown, increments = loss_findings(A, samples)
    failures += loss_failures
    unknown += loss_unknown
    status = "FAIL" if failures else "INCOMPLETE" if unknown else "PASS"
    peak = max((r["studio"]["rss_bytes"] + (r["studio"].get("swap_bytes") or 0) for r in samples
                if r["studio"].get("rss_bytes") is not None), default=None)
    print(f"Changing-scene diagnostic: {status} (acceptance: {label})")
    print(f"Samples {len(samples)}; budget {args.budget_bytes / 1e6:.1f} MB; peak RSS + swap {peak / 1e6 if peak else float('nan'):.1f} MB")
    band = verdict.get("limit_mb")
    print(f"Retained-memory basis: {', '.join(retention['bases'])}; A/A band {band if band is None else round(band, 2)} MB "
          f"from {len(retention['aa_differences_mb'])} calibration pairs" +
          ("; no further growth detected above this threshold" if verdict.get("status") == "PASS" else ""))
    f = lambda v: "n/a" if v is None else f"{v:.1f}"
    print(f"{'peak start':26} {'max 30 s rate':>13} {'kind':7} {'retained':>9} {'in phase':>9} {'capacity':>9}")
    for p in retention["peaks"]:
        print(f"{p['start_utc'][:26]:26} {p['magnitude_ev_s'] / 1e3:10.0f} k  {p['kind']:7} {f(p['delta_mb']):>9} "
              f"{f(p['in_phase_growth_mb']):>9} {f(p['capacity_delta_mb']):>9}")
    print(f"Leak test: growth {f(verdict.get('growth_mb'))} MB against limit {f(verdict.get('limit_mb'))} MB -> {verdict.get('status')}")
    for e in effects:
        print(f"Stall {e['seconds']:.0f} s, {e['bytes']} bytes written by the stall: Studio writes {e['studio_write_bps_before']} -> "
              f"{e['studio_write_bps_during']} B/s, writer fields {e['writer_fields']}, stalled {e['studio_writer_stalled']}")
    print(f"Loss counter increments: {increments}")
    for line in failures:
        print(f"  FAIL: {line}")
    for line in unknown:
        print(f"  UNVERIFIED: {line}")
    for line in notes:
        print(f"  NOTE: {line}")
    return 1 if failures else 2 if unknown else 0


def statistics_median(values):
    ordered = sorted(values)
    middle = len(ordered) // 2
    return ordered[middle] if len(ordered) % 2 else (ordered[middle - 1] + ordered[middle]) / 2


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    s = sub.add_parser("sample")
    s.add_argument("--output", required=True)
    s.add_argument("--seconds", type=float, required=True)
    s.add_argument("--interval", type=float, default=10)
    s.add_argument("--phase-file", required=True)
    s.add_argument("--pid", type=int, required=True)
    s.add_argument("--service-pid", type=int, required=True)
    s.add_argument("--base-url", default="http://127.0.0.1:8070")
    w = sub.add_parser("writer")
    w.add_argument("--output", required=True)
    w.add_argument("--seconds", type=float, required=True)
    w.add_argument("--interval", type=float, default=1)
    w.add_argument("--pid", type=int, required=True)
    w.add_argument("--phase", required=True)
    w.add_argument("--base-url", default="http://127.0.0.1:8070")
    k = sub.add_parser("locks")
    k.add_argument("--pid", type=int, required=True)
    k.add_argument("--service-pid", type=int, required=True)
    c = sub.add_parser("check")
    c.add_argument("--samples", required=True)
    c.add_argument("--schedule", required=True)
    c.add_argument("--phases", required=True)
    c.add_argument("--writer")
    c.add_argument("--interval", type=float, default=10)
    c.add_argument("--budget-bytes", type=int, default=536_870_912)
    c.add_argument("--min-repeats", type=int, default=5)
    c.add_argument("--acceptance", choices=["observed_memory_stability", "bounded_allocation"], default="observed_memory_stability")
    c.add_argument("--capacity-inventory", nargs="*", default=["ring"])
    args = parser.parse_args()
    return {"sample": sample, "writer": writer, "locks": locks, "check": check}[args.command](args) or 0


if __name__ == "__main__":
    sys.exit(main())
