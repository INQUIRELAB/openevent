#!/usr/bin/env python3
"""Analyze Studio soak JSONL (or .jsonl.gz), using Python's standard library.

PASS requires a clean DONE marker, 24 hours, and the required measurements.
A smoke test can expose FAILs but cannot earn PASS. MB = 1,000,000 bytes.
"""

from __future__ import annotations

import argparse
import copy
from collections import Counter, defaultdict
from datetime import datetime, timezone
import gzip
import json
import math
from pathlib import Path
import re
import statistics
import sys
from typing import Any

DAY = 86400.0
MB = 1_000_000.0
LOSS_FIELDS = {
    "lost_frames", "source_lost", "starved", "oversize", "uncertain", "holes",
    "rec_unwritten", "events_lost", "events_lost_hi", "out_of_range", "reserved",
    "before_base", "time_breaks",
}
DISPLAY_FIELDS = {
    "view_thinned", "filtered_display", "filter_masked", "filter_unsupported",
    "replay_filtered", "event_notifications_dropped",
}
KERNEL_MATCH = re.compile(r"rp1|csi|genx|oom|error", re.I)
KERNEL_ERROR = re.compile(r"oom|out of memory|error|fail|panic|under.?voltage", re.I)


def number(value: Any) -> float | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        try:
            converted = float(value)
            return converted if math.isfinite(converted) else None
        except OverflowError:
            return None
    return None


def timestamp(value: Any) -> float | None:
    n = number(value)
    if n is not None:
        try:
            datetime.fromtimestamp(n, timezone.utc)
            return n
        except (ValueError, OverflowError, OSError):
            return None
    if isinstance(value, str):
        try:
            dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
            return dt.replace(tzinfo=timezone.utc).timestamp() if dt.tzinfo is None else dt.timestamp()
        except (ValueError, OverflowError):
            pass
    return None


def row_time(row: dict) -> float | None:
    value = timestamp(row.get("epoch"))
    return value if value is not None else timestamp(row.get("ts"))


def utc(value: float | None) -> str | None:
    return datetime.fromtimestamp(value, timezone.utc).isoformat() if value is not None else None


def dict_value(value: Any) -> dict:
    return value if isinstance(value, dict) else {}


def invalid_constant(value: str) -> None:
    raise ValueError("non-finite JSON number: " + value)


def finite_float(value: str) -> float:
    converted = float(value)
    if not math.isfinite(converted):
        raise ValueError("non-finite JSON number: " + value)
    return converted


def load_object(path: Path | None) -> tuple[dict | None, str | None]:
    if path is None:
        return None, "artifact unavailable"
    try:
        value = json.loads(path.read_text(encoding="utf-8-sig"), parse_constant=invalid_constant, parse_float=finite_float)
        if not isinstance(value, dict):
            return None, "expected a JSON object"
        return value, None
    except (OSError, ValueError) as exc:
        return None, str(exc)


def read_rows(path: Path) -> tuple[list[dict], list[dict]]:
    rows, errors = [], []
    opener = gzip.open if path.suffix.lower() == ".gz" else open
    try:
        with opener(path, "rt", encoding="utf-8-sig", errors="strict") as stream:
            for line_no, line in enumerate(stream, 1):
                if not line.strip():
                    errors.append({"line": line_no, "error": "blank JSONL record"})
                    continue
                try:
                    row = json.loads(line, parse_constant=invalid_constant, parse_float=finite_float)
                    if not isinstance(row, dict):
                        raise ValueError("expected a JSON object")
                    row["_line"] = line_no
                    row["_time"] = row_time(row)
                    rows.append(row)
                except (ValueError, TypeError) as exc:
                    errors.append({"line": line_no, "error": str(exc)})
    except (OSError, EOFError, UnicodeError) as exc:
        errors.append({"line": None, "error": str(exc)})
    return rows, errors


def discover(source: Path, override: str | None, filename: str) -> Path | None:
    if override:
        return Path(override).resolve()
    candidate = source.parent / filename
    return candidate if candidate.exists() else None


def first_numeric(obj: dict, *keys: str) -> float | None:
    for key in keys:
        value = number(obj.get(key))
        if value is not None:
            return value
    return None


def completeness(rows: list[dict], samples: list[dict], parse_errors: list[dict],
                 meta: dict | None, done: dict | None) -> dict:
    reasons = []
    times = [r["_time"] for r in rows if r.get("_time") is not None]
    sample_times = [r["_time"] for r in samples if r.get("_time") is not None]
    first, last = (min(times), max(times)) if times else (None, None)
    elapsed = [number(r.get("elapsed_s")) for r in rows]
    elapsed = [x for x in elapsed if x is not None]
    observed = max(elapsed) - min(elapsed) if elapsed else ((last - first) if times else 0)
    meta, done = meta or {}, done or {}
    interval = first_numeric(meta, "interval_seconds", "interval_s", "sample_interval_s") or 60.0
    expected = first_numeric(meta, "duration_seconds", "duration_s", "requested_duration_s", "target_duration_s")
    if expected is None:
        start, end = timestamp(meta.get("started_epoch")), timestamp(meta.get("deadline_epoch"))
        expected = end - start if start is not None and end is not None else None
    duration = first_numeric(done, "elapsed_s", "duration_s", "actual_duration_s")
    if duration is None:
        start = timestamp(done.get("started_epoch")) or timestamp(meta.get("started_epoch"))
        end = timestamp(done.get("ended_epoch")) or timestamp(done.get("finished_epoch"))
        duration = end - start if start is not None and end is not None else None
    status = str(done.get("status", "")).lower()
    explicit_clean = (done.get("complete") is True or done.get("completed") is True
                      or done.get("ok") is True or status in {"complete", "completed", "done", "success", "ok"})
    bad_done = (done.get("complete") is False or done.get("completed") is False
                or done.get("ok") is False or bool(done.get("error"))
                or bool(done.get("errors")) or bool(done.get("write_errors"))
                or done.get("sample_worker_stopped") is False
                or status in {"failed", "error", "interrupted", "aborted"})
    if not explicit_clean or bad_done:
        reasons.append("clean sampler DONE marker unavailable")
    if max(observed, duration or 0) < DAY:
        reasons.append("24-hour window incomplete")
    if expected is not None and expected < DAY:
        reasons.append("sampler metadata describes a short run")
    if parse_errors:
        reasons.append(f"{len(parse_errors)} malformed or unreadable JSONL records")
    missing_times = [r["_line"] for r in rows if r.get("type") in {"sample", "transition", "wrapper"} and r.get("_time") is None]
    if missing_times:
        reasons.append(f"{len(missing_times)} records have no UTC timestamp")
    # Two sampler threads stamp before their reads and emit afterwards. A slow
    # periodic read can legitimately be written behind a later transition.
    out_of_order = sum(b < a for a, b in zip(times, times[1:]))
    gaps = [{"start": utc(a), "end": utc(b), "duration_s": b - a}
            for a, b in zip(sample_times, sample_times[1:])
            if b - a > max(interval * 1.75, interval + 10)]
    if gaps:
        reasons.append(f"{len(gaps)} gaps in periodic sample coverage")
    if len(samples) < 2:
        reasons.append("fewer than two periodic samples")
    start = timestamp(meta.get("started_epoch"))
    if start is not None and first is not None and abs(first - start) > max(interval * 2, 120):
        reasons.append("metadata start does not match JSONL start")
    done_end = timestamp(done.get("ended_epoch")) or timestamp(done.get("finished_epoch"))
    if done_end is not None and last is not None and abs(done_end - last) > max(interval * 2, 120):
        reasons.append("DONE end does not match JSONL end")
    if meta.get("run_id") and done.get("run_id") and meta["run_id"] != done["run_id"]:
        reasons.append("metadata and DONE run IDs differ")
    if not meta.get("run_id") or any(r.get("run_id") != meta.get("run_id") for r in rows):
        reasons.append("JSONL run identity is missing or mismatched")
    if sample_times:
        coverage_start = start if start is not None else first
        coverage_end = done_end if done_end is not None else last
        tolerance = max(interval * 1.75, interval + 10)
        if coverage_start is not None and min(sample_times) - coverage_start > tolerance:
            reasons.append("periodic samples miss the start of the window")
        if coverage_end is not None and coverage_end - max(sample_times) > tolerance:
            reasons.append("periodic samples miss the end of the window")
    if isinstance(done.get("rows"), dict):
        counts = Counter(r.get("type") for r in rows)
        if any(number(count) != counts.get(kind, 0) for kind, count in done["rows"].items()):
            reasons.append("DONE record counts do not match JSONL")
    return {"complete": not reasons, "reasons": reasons, "first_utc": utc(first),
            "last_utc": utc(last), "observed_duration_s": observed,
            "done_duration_s": duration, "requested_duration_s": expected,
            "sample_interval_s": interval, "sample_coverage_gaps": gaps,
            "missing_timestamp_lines": missing_times, "out_of_order_records": out_of_order}


def pid_of(row: dict) -> int | None:
    value = row.get("studio_pid") if "studio_pid" in row else dict_value(row.get("studio")).get("pid")
    n = number(value)
    return int(n) if n is not None and n > 0 else None


def healthy(row: dict) -> bool | None:
    health = row.get("health")
    if isinstance(health, bool):
        return health
    health = dict_value(health)
    if isinstance(health.get("ok"), bool):
        return health["ok"]
    status = number(health.get("status"))
    if status is not None:
        return 200 <= status < 300
    return False if health.get("error") else None


def external_camera(row: dict) -> bool | None:
    if isinstance(row.get("camera_external_held"), bool):
        return row["camera_external_held"]
    camera = dict_value(dict_value(row.get("locks")).get("camera"))
    if camera.get("error") or "held" not in camera:
        return None
    if camera.get("held") is False:
        return False
    holders = camera.get("holders")
    if not isinstance(holders, list) or not holders:
        return None
    known = False
    for holder in holders:
        if not isinstance(holder, dict):
            continue
        if holder.get("ownership_resolved") is False:
            return None
        if holder.get("is_wrapper") is True or holder.get("is_studio") is True:
            known = True
            continue
        if holder.get("is_wrapper") is False and holder.get("is_studio") is False:
            return True
        command = " ".join(str(holder.get(k, "")) for k in ("command", "cmdline", "comm", "exe")).lower()
        if not command.strip():
            continue
        known = True
        if "studio_yield" not in command and "event-vision-sdk-studio" not in command:
            return True
    return False if known else None


def camera_ready(row: dict) -> bool | None:
    ready = dict_value(row.get("readiness"))
    if not ready:
        return None
    if ready.get("ready") is not True or ready.get("identity_attested") is not True:
        return False
    pid = pid_of(row)
    studio = dict_value(row.get("studio"))
    ticks = row.get("studio_start_ticks", studio.get("start_ticks"))
    boot = row.get("studio_boot_id", studio.get("boot_id"))
    now, packet = number(ready.get("mono_us")), number(ready.get("last_packet_mono_us"))
    freshness = number(ready.get("freshness_ms"))
    packets, generation = number(ready.get("camera_packets")), number(ready.get("camera_generation"))
    events, last_event = number(ready.get("camera_events")), number(ready.get("camera_last_event_mono_us"))
    return bool(pid is not None and ready.get("pid") == pid and ready.get("start_ticks") == ticks
                and boot and ready.get("boot_id") == boot and ready.get("launch_id")
                and packets is not None and packets > 0 and generation is not None and generation > 0
                and ready.get("source_state") == "streaming" and now is not None and packet is not None
                and freshness is not None and 0 <= now - packet <= freshness * 1000
                and events is not None and events > 0 and last_event is not None
                and 0 <= now - last_event <= freshness * 1000)


def yield_analysis(rows: list[dict]) -> tuple[dict, list[dict]]:
    # Receipts are attached by release identity, even after an earlier-stamped
    # full sample has observed HTTP availability. Every reacquisition is retained.
    rows = sorted(rows, key=lambda r: (number(r.get("elapsed_s")) if number(r.get("elapsed_s")) is not None else (r.get("_time") or 0), r.get("_line", 0)))
    episodes, active, pending = [], None, None
    previous_external, latest_pid, last_held, latest_generation = None, None, None, None
    wrapper_stops = wrapper_starts = unknown_lock = transitions = 0
    last_time = max((r["_time"] for r in rows if r.get("_time") is not None), default=0)
    for row in rows:
        now = row.get("_time")
        if now is None:
            continue
        kind = row.get("type")
        if kind == "wrapper":
            raw = str(row.get("raw", ""))
            wrapper_stops += int("stopping Studio" in raw)
            wrapper_starts += int("starting Studio" in raw)
        if kind not in {"sample", "transition"}:
            continue
        transitions += int(kind == "transition")
        external = external_camera(row)
        unknown_lock += int(external is None)
        if external is True and previous_external is not True:
            if pending is not None and pending.get("recovered_epoch") is None:
                pending.update(status="interrupted", interrupted_epoch=now)
            pending = None
            active = {"yield_epoch": now, "yield_utc": utc(now), "before_pid": latest_pid or pid_of(row),
                      "before_generation": latest_generation,
                      "external_holder_seen": True, "wrapper_stop": False,
                      "release_epoch": None, "release_last_held_epoch": None,
                      "recovered_epoch": None, "attempts": [], "wrapper_start_epochs": []}
            episodes.append(active)
        if external is True:
            last_held = now
        release = dict_value(row.get("external_release"))
        release_epoch = timestamp(release.get("epoch"))
        if external is False and previous_external is True and active is not None:
            release_epoch = release_epoch if release_epoch is not None else now
            active["release_epoch"] = release_epoch
            active["release_last_held_epoch"] = timestamp(release.get("last_held_epoch")) or last_held
            pending = {"release_epoch": release_epoch, "release_elapsed_s": number(release.get("elapsed_s")),
                       "release_last_held_epoch": active["release_last_held_epoch"],
                       "release_last_held_elapsed_s": number(release.get("last_held_elapsed_s")),
                       "status": "pending", "recovered_epoch": None, "last_not_ready_epoch": release_epoch,
                       "last_not_ready_elapsed_s": number(release.get("elapsed_s")), "receipts": []}
            active["attempts"].append(pending)
        # A transition can carry an earlier release and a richer recovery receipt.
        target = None
        if release_epoch is not None:
            target = next((attempt for e in episodes for attempt in e["attempts"]
                           if abs(attempt["release_epoch"] - release_epoch) < 0.01), None)
        if target is None:
            target = pending
        if target is not None:
            target["receipts"].append(row.get("_line")) if (release or row.get("camera_recovery") or row.get("healthy_recovery")) else None
            health_receipt = dict_value(row.get("healthy_recovery"))
            # HTTP failure is a necessary readiness failure, never a ready signal.
            last_false = timestamp(health_receipt.get("last_unhealthy_epoch"))
            if last_false is not None:
                target["last_not_ready_epoch"] = max(target["last_not_ready_epoch"], last_false)
                target["last_not_ready_elapsed_s"] = number(health_receipt.get("last_unhealthy_elapsed_s"))
            camera_receipt = dict_value(row.get("camera_recovery"))
            camera_false = timestamp(camera_receipt.get("last_not_ready_epoch"))
            if camera_false is not None:
                target["last_not_ready_epoch"] = camera_false
                target["last_not_ready_elapsed_s"] = number(camera_receipt.get("last_not_ready_elapsed_s"))
            if health_receipt:
                target["http_recovered_epoch"] = timestamp(health_receipt.get("epoch"))
            ready = camera_ready(row)
            if ready is True and active is not None and pid_of(row) == active.get("before_pid"):
                previous_generation = number(active.get("before_generation"))
                generation = number(dict_value(row.get("readiness")).get("camera_generation"))
                ready = previous_generation is not None and generation is not None and generation > previous_generation
            if target.get("status") == "pending" and external is False:
                if ((healthy(row) is False and target.get("http_recovered_epoch") is None) or ready is False):
                    target["last_not_ready_epoch"] = max(target["last_not_ready_epoch"], now)
                    target["last_not_ready_elapsed_s"] = number(row.get("elapsed_s"))
                if healthy(row) is True and target.get("http_recovered_epoch") is None:
                    target["http_recovered_epoch"] = now
                if ready is True:
                    receipt = dict_value(row.get("camera_recovery"))
                    ready_epoch = timestamp(receipt.get("epoch")) or timestamp(dict_value(row.get("readiness")).get("observed_epoch")) or now
                    target.update(status="recovered", recovered_epoch=ready_epoch, recovered_pid=pid_of(row),
                                  ready_elapsed_s=number(receipt.get("elapsed_s")) or number(row.get("elapsed_s")))
                    for e in episodes:
                        if target in e["attempts"]:
                            e["recovered_epoch"], e["recovered_pid"] = ready_epoch, pid_of(row)
                    if target is pending:
                        pending = None
        pid = pid_of(row)
        if pid is not None:
            latest_pid = pid
        if camera_ready(row) is True:
            latest_generation = dict_value(row.get("readiness")).get("camera_generation")
        # An unresolved holder is not an attested unlock.
        if external is not None:
            previous_external = external
    for episode in episodes:
        for attempt in episode["attempts"]:
            release = attempt["release_epoch"]
            end = attempt.get("recovered_epoch") or attempt.get("interrupted_epoch") or last_time
            low = max(0, attempt["last_not_ready_epoch"] - release)
            elapsed_release, elapsed_false = attempt.get("release_elapsed_s"), attempt.get("last_not_ready_elapsed_s")
            if elapsed_release is not None and elapsed_false is not None and elapsed_false >= elapsed_release:
                low = elapsed_false - elapsed_release
                attempt["bounds_clock"] = "sampler_monotonic"
            else:
                attempt["bounds_clock"] = "legacy_wall_unattested"
            if attempt["status"] == "pending":
                # Missing evidence is not evidence of a stall. An explicit false
                # after the deadline above is needed for a definite failure.
                attempt["pending_observation_span_s"] = max(0, end - release)
            held = attempt.get("release_last_held_epoch")
            high = end - held if attempt["status"] == "recovered" and held is not None else None
            if attempt["status"] == "recovered" and elapsed_release is not None and attempt.get("ready_elapsed_s") is not None:
                attempt["recovery_s"] = attempt["ready_elapsed_s"] - elapsed_release
                held_elapsed = attempt.get("release_last_held_elapsed_s")
                high = None
                if held_elapsed is not None:
                    high = attempt["ready_elapsed_s"] - held_elapsed
            else:
                attempt["recovery_s"] = end - release if attempt["status"] == "recovered" else None
            attempt["recovery_lower_bound_s"], attempt["recovery_upper_bound_s"] = low, high
            consistent = high is None or low <= high
            attempt["clock_consistent"] = consistent
            attempt["verdict"] = "FAIL" if low > 30 and consistent else "PASS" if high is not None and high <= 30 and consistent and attempt["bounds_clock"] == "sampler_monotonic" else "UNVERIFIED"
        attempts = episode["attempts"]
        last = attempts[-1] if attempts else {}
        episode.update({k: last.get(k) for k in ("recovery_s", "recovery_lower_bound_s", "recovery_upper_bound_s")})
        episode["release_utc"] = utc(episode.get("release_epoch"))
        episode["recovered_utc"] = utc(episode.get("recovered_epoch"))
        episode["verdict"] = ("FAIL" if any(a["verdict"] == "FAIL" for a in attempts)
                              else "PASS" if attempts and all(a["verdict"] == "PASS" for a in attempts) else "UNVERIFIED")
    resumed = sum(e.get("recovered_epoch") is not None for e in episodes)
    return {"expected_yields": len(episodes), "resumed_yields": resumed,
            "pending_yields": sum(not e["attempts"] or e["attempts"][-1]["status"] == "pending" for e in episodes),
            "unverified_camera_yields": len(episodes) - resumed, "wrapper_stop_lines": wrapper_stops,
            "wrapper_start_lines": wrapper_starts, "transition_records": transitions,
            "unknown_camera_lock_rows": unknown_lock, "episodes": episodes,
            "release_attempts": sum(len(e["attempts"]) for e in episodes),
            "interrupted_attempts": sum(a["status"] == "interrupted" for e in episodes for a in e["attempts"])}, episodes


def availability_phase(now: float | None, episodes: list[dict]) -> str:
    if now is None:
        return "unknown"
    for e in reversed(episodes):
        if now < e["yield_epoch"]:
            continue
        release = e.get("release_epoch")
        if release is None or now < release:
            return "external_ownership"
        for a in e.get("attempts", []):
            end = a.get("recovered_epoch") or a.get("interrupted_epoch") or math.inf
            if a["release_epoch"] <= now <= end:
                return "allowed_recovery" if now <= a["release_epoch"] + 30 else "overdue_recovery"
    return "normal"


def during_yield(now: float | None, episodes: list[dict]) -> bool:
    return availability_phase(now, episodes) == "external_ownership"


def ols_slope(points: list[tuple[float, float]]) -> float | None:
    if len(points) < 2:
        return None
    xs, ys = zip(*points)
    xm, ym = statistics.fmean(xs), statistics.fmean(ys)
    denominator = sum((x - xm) ** 2 for x in xs)
    return sum((x - xm) * (y - ym) for x, y in points) / denominator if denominator else None


def proc_age(row: dict) -> float | None:
    studio = dict_value(row.get("studio"))
    age = number(studio.get("proc_age_s"))
    uptime, hz = number(studio.get("proc_uptime_s")), number(studio.get("clock_ticks_per_s"))
    ticks = number(studio.get("start_ticks"))
    consistent = (uptime is not None and hz is not None and hz > 0 and ticks is not None
                  and age is not None and abs(age - (uptime - ticks / hz)) < 0.05)
    if (studio.get("proc_age_attested") is True
            and studio.get("age_source") == "proc_uptime_start_ticks"
            and number(studio.get("start_ticks")) is not None
            and studio.get("boot_id") and consistent and age is not None and age >= 0):
        return age
    return None


def ring_meter(row: dict) -> dict:
    return dict_value(dict_value(dict_value(row.get("state")).get("meters")).get("ring"))


RETENTION_DEFAULTS = {"warmup_seconds": 3600, "min_steady_seconds": 3600, "peak_factor": 1.4,
                      "settle_samples": 1, "block_samples": 10, "min_block_samples": 5, "min_aa_pairs": 5,
                      "band_floor_bytes": 2_000_000, "band_sigmas": 3.0, "interval_seconds": 60,
                      "demand_window_seconds": 30, "calibration_seconds": 3600, "freshness_slack_seconds": 5}
FULL_RULE_FIELDS = ("studio_memory", "studio_smaps", "acquisition", "memory_lock", "input_history", "host_pressure",
                    "host_swap", "swap_traffic", "swap_owners", "capacity_meters")
HOST_COUNTERS = ("psi_some_total_us", "psi_full_total_us", "pswpin", "pswpout")
SCAN_COUNTS = ("scanned", "vanished", "unreadable", "owners", "omitted_owners")
REGION_PREFIXES = ("[anon:", "/memfd:")


def retention_policy(policy: dict | None) -> dict:
    policy = dict_value(policy)
    return {k: number(policy.get(k)) if number(policy.get(k)) is not None else v
            for k, v in RETENTION_DEFAULTS.items()}


def memory_meter(row: dict) -> dict:
    return dict_value(dict_value(dict_value(row.get("state")).get("meters")).get("memory"))


def capacity_meters(row: dict) -> list | None:
    items = memory_meter(row).get("capacities")
    return items if isinstance(items, list) else None


def capped_bytes(cap: Any, allocated: Any) -> float | None:
    cap, allocated = number(cap), number(allocated)
    return allocated if cap is not None and cap > 0 and allocated is not None and 0 <= allocated <= cap else None


def input_demand(row: dict, window_s: float) -> float | None:
    history = dict_value(dict_value(row.get("state")).get("history"))
    step, values = number(history.get("step_ms")), history.get("ev_s")
    if not step or step <= 0 or not isinstance(values, list):
        return None
    values = [number(v) for v in values]
    width = max(1, round(window_s * 1000 / step))
    if len(values) < width or any(v is None for v in values):
        return None
    total = best = sum(values[:width])
    for i in range(width, len(values)):
        total += values[i] - values[i - width]
        best = max(best, total)
    return best / width


def smaps_record(row: dict) -> dict:
    return dict_value(dict_value(row.get("studio")).get("smaps"))


def duplicated(values: list) -> bool:
    return len(set(map(str, values))) != len(values)


def held_bytes(row: dict, ceilings: dict | None = None) -> tuple[float | None, float, str]:
    studio = dict_value(row.get("studio"))
    rss = number(studio.get("rss_bytes"))
    if rss is None:
        return None, 0.0, "missing"
    total = rss + (number(studio.get("swap_bytes")) or 0.0)
    caps = [dict_value(c) for c in capacity_meters(row) or []]
    if not caps:
        return total, 0.0, "rss_plus_swap_no_measured_capacity"
    if duplicated([c.get("name") for c in caps]) or duplicated([c.get("region") for c in caps]):
        return total, 0.0, "rss_plus_swap_duplicate_capacities_ignored"
    smaps = smaps_record(row)
    regions = dict_value(smaps.get("regions")) if smaps.get("complete") is True else {}
    held = 0.0
    for c in caps:
        cap, region = number(c.get("cap_bytes")), c.get("region")
        frozen = number(dict_value(ceilings).get(c.get("name")))
        cap = min(cap, frozen) if cap is not None and frozen is not None else cap
        resident = number(dict_value(regions.get(region)).get("rss_bytes")) \
            if isinstance(region, str) and region.startswith(REGION_PREFIXES) else None
        if cap is not None and cap > 0 and resident is not None and resident >= 0:
            held += min(cap, resident)
    return total, held, "rss_plus_swap_minus_measured_resident_capacity" if held else "rss_plus_swap_no_measured_capacity"


def retained_bytes(row: dict) -> tuple[float | None, str]:
    total, held, basis = held_bytes(row)
    return (None if total is None else total - held), basis


def quiet_blocks(indices: list[int], points: list[dict], size: int, least: int) -> list[dict]:
    chunks = [indices[i:i + size] for i in range(0, len(indices), size)]
    if len(chunks) > 1 and len(chunks[-1]) < least:
        chunks[-2].extend(chunks.pop())
    return [{"first_utc": points[c[0]]["utc"], "last_utc": points[c[-1]]["utc"], "samples": len(c),
             "first_age_s": points[c[0]]["age"],
             "retained_mb": statistics.median(points[i]["retained"] for i in c) / MB,
             "total_mb": statistics.median(points[i]["total"] for i in c) / MB,
             "capacity_mb": statistics.median(points[i]["held"] for i in c) / MB,
             "ring_mb": statistics.median(points[i]["ring"] for i in c) / MB
             if all(points[i]["ring"] is not None for i in c) else None} for c in chunks]


def retention_analysis(records: list[dict], policy: dict | None) -> dict:
    p = retention_policy(policy)
    window = next((number(ring_meter(r).get("max_s")) for r in records
                   if number(ring_meter(r).get("max_s"))), None) or p["demand_window_seconds"]
    points, ceilings = [], {}
    for r in records:
        for c in map(dict_value, capacity_meters(r) or []):
            if number(c.get("cap_bytes")) is not None:
                ceilings.setdefault(c.get("name"), number(c.get("cap_bytes")))
        total, held, basis = held_bytes(r, ceilings)
        points.append({"utc": utc(r.get("_time")), "age": proc_age(r), "demand": input_demand(r, window),
                       "total": total, "held": held, "retained": None if total is None else total - held,
                       "ring": number(ring_meter(r).get("bytes")), "basis": basis})
    result = {"policy": p, "demand_window_s": window, "peaks": [], "segments": [], "aa_differences_mb": [],
              "all_differences_mb": [], "unfinished_peak_utc": None,
              "bases": sorted({x["basis"] for x in points}), "unknown": []}
    missing = sum(x["demand"] is None for x in points)
    if not points or missing:
        result["unknown"].append(f"{missing} samples lack the input-rate history state.history.ev_s")
        return result
    base = statistics.median(x["demand"] for x in points)
    peak = [x["demand"] >= p["peak_factor"] * base for x in points]
    excluded = set()
    for i, flag in enumerate(peak):
        if flag:
            excluded.update(range(max(0, i - 1), min(len(points), i + int(p["settle_samples"]) + 1)))
    runs, current = [], []
    for i, x in enumerate(points):
        if i in excluded or x["retained"] is None:
            if current:
                runs.append(current)
            current = []
        else:
            current.append(i)
    if current:
        runs.append(current)
    runs = [r for r in runs if len(r) >= p["min_block_samples"]]
    warm, size, least = p["warmup_seconds"], int(p["block_samples"]), int(p["min_block_samples"])
    calibration_left = p["calibration_seconds"] / p["interval_seconds"]
    blocks, previous = [], None
    for n, run in enumerate(runs + [None]):
        lo, hi = (runs[n - 1][-1] if n else -1), (run[0] if run else len(points))
        inside = [i for i in range(lo + 1, hi) if peak[i]]
        following = quiet_blocks(run, points, size, least) if run else []
        if inside:
            age = points[inside[0]]["age"]
            judged = age is not None and age > warm
            after = following[0] if following else None
            step = {k: after[k] - previous[k] if previous and after and after[k] is not None and previous[k] is not None else None
                    for k in ("retained_mb", "total_mb", "capacity_mb", "ring_mb")}
            phase = [i for i in range(lo + 1, hi) if points[i]["retained"] is not None]
            reference = previous if previous and previous["first_age_s"] is not None and previous["first_age_s"] > warm else None
            in_phase = max((b["retained_mb"] - reference["retained_mb"] for b in quiet_blocks(phase, points, size, least)),
                           default=None) if judged and reference and len(phase) >= least else None
            result["peaks"].append({"start_utc": points[inside[0]]["utc"], "end_utc": points[inside[-1]]["utc"],
                                    "magnitude_ev_s": max(points[i]["demand"] for i in inside), "baseline_ev_s": base,
                                    "kind": "judged" if judged else "warmup",
                                    "retained_before_mb": previous["retained_mb"] if previous else None,
                                    "retained_after_mb": after["retained_mb"] if after else None,
                                    "delta_mb": step["retained_mb"], "total_delta_mb": step["total_mb"],
                                    "capacity_delta_mb": step["capacity_mb"], "ring_delta_mb": step["ring_mb"],
                                    "in_phase_growth_mb": in_phase})
            if judged and not following:
                result["unfinished_peak_utc"] = points[inside[0]]["utc"]
        post = [b for b in following if b["first_age_s"] is not None and b["first_age_s"] > warm]
        calibration = []
        for b in post:
            if calibration_left > 0 or len(result["aa_differences_mb"]) + max(0, len(calibration) - 1) < p["min_aa_pairs"]:
                calibration.append(b)
                calibration_left -= b["samples"]
        result["aa_differences_mb"] += [b["retained_mb"] - a["retained_mb"] for a, b in zip(calibration, calibration[1:])]
        if calibration:
            result["calibration_last_utc"] = calibration[-1]["last_utc"]
        result["all_differences_mb"] += [b["retained_mb"] - a["retained_mb"] for a, b in zip(post, post[1:])]
        blocks += post
        if following:
            previous = following[-1]
    if blocks:
        result["segments"].append({"blocks": blocks, "first_utc": blocks[0]["first_utc"],
                                   "last_utc": blocks[-1]["last_utc"],
                                   "growth_mb": blocks[-1]["retained_mb"] - blocks[0]["retained_mb"] if len(blocks) > 1 else None})
    result["post_warmup_quiet_s"] = sum(b["samples"] for b in blocks) * p["interval_seconds"]
    result["judged_peaks"] = sum(x["kind"] == "judged" for x in result["peaks"])
    return result


def retention_band(differences: list[float], policy: dict) -> float | None:
    p = retention_policy(policy)
    if len(differences) < p["min_aa_pairs"]:
        return None
    spread = statistics.median(abs(d) for d in differences) * 1.4826
    return max(p["band_floor_bytes"] / MB, p["band_sigmas"] * spread)


def retention_verdict(retention: dict, band: float | None) -> dict:
    measured = [s for s in retention["segments"] if s["growth_mb"] is not None]
    growth = measured[0]["growth_mb"] if measured else None
    in_phase = max((x["in_phase_growth_mb"] for x in retention["peaks"] if x.get("in_phase_growth_mb") is not None),
                   default=None)
    exposed = retention.get("post_warmup_quiet_s", 0) >= retention["policy"]["min_steady_seconds"]
    exceeded = band is not None and ((growth is not None and growth > band) or (in_phase is not None and in_phase > band))
    if retention["unknown"]:
        status = "UNKNOWN"
    elif exceeded:
        status = "FAIL"
    elif not exposed or not measured:
        status = "NOT_YET_EVALUABLE"
    elif band is None:
        status = "NO_BAND"
    else:
        status = "INCOMPLETE" if retention.get("unfinished_peak_utc") else "PASS"
    return {"status": status, "growth_mb": growth, "in_phase_growth_mb": in_phase, "limit_mb": band, "band_mb": band,
            "measured_segments": len(measured), "unfinished_peak_utc": retention.get("unfinished_peak_utc")}


def nested(row: Any, *keys: str) -> Any:
    for key in keys:
        row = row.get(key) if isinstance(row, dict) else None
    return row


def counts(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def studio_memory_complete(row: dict) -> bool:
    values = [number(nested(row, "studio", k)) for k in ("rss_bytes", "hwm_bytes", "swap_bytes", "locked_bytes")]
    return all(v is not None and v >= 0 for v in values) and values[1] >= values[0]


def smaps_complete(row: dict) -> bool:
    smaps = smaps_record(row)
    return (smaps.get("complete") is True and isinstance(smaps.get("regions"), dict) and isinstance(smaps.get("unlocked"), list)
            and counts(smaps.get("lockable_mappings")) and counts(smaps.get("unlocked_resident_bytes")))


def acquired(source: Any) -> tuple[int, int] | None:
    record = dict_value(dict_value(source).get("acquired"))
    return (record["seq"], record["mono_ns"]) if counts(record.get("seq")) and counts(record.get("mono_ns")) else None


def scan_complete(host: dict) -> bool:
    scan, owners = host.get("swap_scan"), host.get("swap_owners")
    return (isinstance(scan, dict) and isinstance(owners, list) and counts(host.get("swap_owned_bytes"))
            and all(counts(scan.get(k)) for k in SCAN_COUNTS)
            and isinstance(scan.get("complete"), bool) and isinstance(scan.get("deadline_hit"), bool)
            and all(isinstance(o, dict) and counts(o.get("pid")) and counts(o.get("swap_bytes")) for o in owners)
            and scan["owners"] == len(owners) + scan["omitted_owners"])


def stale_readings(rows: list[dict], source: str, slack: float, keys) -> list[dict]:
    stale, last = [], {}
    for r in rows:
        reading, now = acquired(r.get(source)), r.get("_time")
        if reading is None or now is None:
            continue
        key = keys(r)
        if key in last:
            (seq, mono), then = last[key]
            if reading[0] <= seq or reading[1] <= mono or abs((reading[1] - mono) / 1e9 - (now - then)) > slack:
                stale.append({"utc": utc(now), "source": source, "seq": reading[0], "previous_seq": seq})
        last[key] = reading, now
    return stale


def memory_evidence(samples: list[dict], groups: dict, policy: dict, budget: float | None, base: float | None) -> dict:
    studio_rows = [r for r in samples if pid_of(r) is not None]
    host = [dict_value(r.get("host_memory")) for r in samples]
    p = retention_policy(policy)
    missing = {
        "studio_memory": sum(not studio_memory_complete(r) for r in studio_rows),
        "studio_smaps": sum(not smaps_complete(r) for r in studio_rows),
        "acquisition": sum(acquired(r.get("studio")) is None or not counts(nested(r, "studio", "ctxt_switches"))
                           for r in studio_rows) + sum(acquired(h) is None for h in host),
        "memory_lock": sum(not isinstance(nested(r, "state", "memory_lock", "locked"), bool) for r in studio_rows),
        "input_history": sum(input_demand(r, RETENTION_DEFAULTS["demand_window_seconds"]) is None for r in studio_rows),
        "host_pressure": sum(any(not counts(h.get(k)) for k in ("psi_some_total_us", "psi_full_total_us")) for h in host),
        "host_swap": sum(any(not counts(h.get(k)) for k in ("swap_total_bytes", "swap_free_bytes")) for h in host),
        "swap_traffic": sum(any(not counts(h.get(k)) for k in ("pswpin", "pswpout")) for h in host),
        "swap_owners": sum(not scan_complete(h) for h in host),
        "capacity_meters": sum(not capacity_meters(r) for r in studio_rows)}
    unlocked = [r for r in studio_rows if nested(r, "state", "memory_lock", "locked") is False
                or (smaps_complete(r) and smaps_record(r)["unlocked_resident_bytes"] > 0)]
    incomplete_scans = sum(nested(h, "swap_scan", "complete") is not True for h in host)
    stale = stale_readings(samples, "host_memory", p["freshness_slack_seconds"], lambda r: r.get("run_id"))
    switches = []
    for records in groups.values():
        stale += stale_readings(records, "studio", p["freshness_slack_seconds"], lambda r: r.get("run_id"))
        values = [nested(r, "studio", "ctxt_switches") for r in records if counts(nested(r, "studio", "ctxt_switches"))]
        switches += [{"previous": a, "value": b} for a, b in zip(values, values[1:]) if b <= a]
    host_regressions = []
    for key in HOST_COUNTERS:
        last = {}
        for r in samples:
            value, boot = dict_value(r.get("host_memory")).get(key), nested(r, "studio", "boot_id")
            if not counts(value):
                continue
            if boot in last and value < last[boot]:
                host_regressions.append({"utc": utc(r.get("_time")), "counter": key, "previous": last[boot], "value": value})
            last[boot] = value
    inventory = policy.get("capacity_inventory")
    inventory = sorted(inventory) if isinstance(inventory, list) and inventory else None
    reporting = policy.get("acceptance") == "bounded_allocation" or any(capacity_meters(r) for r in studio_rows)
    faults, regressions, duplicates, raised, inventory_gaps, unexpected, ceilings = [], [], [], [], 0, set(), []
    for records in groups.values():
        last, frozen = {}, {}
        for r in records:
            items = [dict_value(c) for c in capacity_meters(r) or []]
            names = [c.get("name") for c in items]
            if inventory and reporting and set(inventory) - set(names):
                inventory_gaps += 1
            if not items:
                continue
            unexpected |= set(map(str, names)) - set(inventory or map(str, names))
            if duplicated(names) or duplicated([c.get("region") for c in items]):
                duplicates.append({"utc": utc(r.get("_time")), "names": names, "regions": [c.get("region") for c in items]})
            for c in items:
                cap, allocated, overflows = (number(c.get(k)) for k in ("cap_bytes", "allocated_bytes", "overflows"))
                if cap is not None:
                    frozen.setdefault(c.get("name"), cap)
                    if cap > frozen[c.get("name")]:
                        raised.append({"utc": utc(r.get("_time")), "name": c.get("name"), "first_cap_bytes": frozen[c.get("name")],
                                       "cap_bytes": cap})
                if capped_bytes(cap, allocated) is None or not c.get("overflow_policy") or overflows is None or overflows < 0:
                    faults.append({"utc": utc(r.get("_time")), "name": c.get("name"), "cap_bytes": cap,
                                   "allocated_bytes": allocated, "overflow_policy": c.get("overflow_policy")})
                elif c.get("name") in last and overflows < last[c.get("name")]:
                    regressions.append({"utc": utc(r.get("_time")), "name": c.get("name"),
                                        "previous": last[c.get("name")], "overflows": overflows})
                if overflows is not None:
                    last[c.get("name")] = overflows
        if frozen:
            ceilings.append(sum(frozen.values()))
    readings = [(r.get("_time"), dict_value(r.get("host_memory")).get("psi_full_total_us")) for r in samples]
    readings = [x for x in readings if x[0] is not None and counts(x[1])]
    times = [r.get("_time") for r in samples if r.get("_time") is not None]
    interval = p["interval_seconds"]
    covered = bool(readings) and bool(times) and readings[0][0] - min(times) <= interval and max(times) - readings[-1][0] <= interval \
        and all(b[0] - a[0] <= 2 * interval for a, b in zip(readings, readings[1:]))
    stall = sum(max(0.0, b[1] - a[1]) for a, b in zip(readings, readings[1:]))
    wall = readings[-1][0] - readings[0][0] if len(readings) > 1 else 0
    peak_ceiling = max(ceilings, default=None)
    return {"missing": missing, "unlocked_samples": len(unlocked), "incomplete_swap_scans": incomplete_scans,
            "stale_readings": stale, "context_switch_regressions": switches, "host_counter_regressions": host_regressions,
            "capacity_inventory": inventory, "capacity_inventory_gaps": inventory_gaps,
            "unexpected_capacities": sorted(unexpected), "capacity_faults": faults,
            "duplicate_capacities": duplicates, "raised_ceilings": raised,
            "overflow_counter_regressions": regressions, "capacity_ceiling_sum_bytes": peak_ceiling,
            "capacity_ceilings_over_budget": peak_ceiling is not None and budget is not None
            and peak_ceiling + (base or 0) > budget,
            "pressure_readings": len(readings), "pressure_covers_window": covered,
            "psi_full_stall_fraction": stall / 1e6 / wall if wall > 0 else None}


def resource_analysis(samples: list[dict], episodes: list[dict], origin: float | None,
                      policy: dict | None = None) -> dict:
    # Never infer process age from observer uptime or an unrelated HTTP API.
    policy = dict_value(policy)
    groups, missing, ring_missing = defaultdict(list), Counter(), Counter()
    budget, base = number(policy.get("rss_budget_bytes")), number(policy.get("rss_base_bytes"))
    serial, previous = 0, None
    for row in samples:
        studio, pid = dict_value(row.get("studio")), pid_of(row)
        if pid is None:
            if not during_yield(row.get("_time"), episodes):
                missing["studio_outside_yield"] += 1
            continue
        identity = (pid, studio.get("start_ticks"), studio.get("boot_id"), row.get("workload_id"))
        if identity != previous:
            serial += 1
            previous = identity
        groups[(serial, *identity)].append(row)
        for field in ("rss_bytes", "fds", "threads", "start_ticks"):
            if number(studio.get(field)) is None:
                missing[field] += 1
        if proc_age(row) is None:
            missing["attested_process_age"] += 1
        if number(ring_meter(row).get("bytes")) is None:
            ring_missing["ring_bytes"] += 1
        if base is not None and number(ring_meter(row).get("max_bytes")) is None:
            ring_missing["ring_max_bytes"] += 1
    incarnations, rss, hwm, over_budget, cap_over_budget = [], [], [], [], []
    for (serial, pid, ticks, boot, workload), records in groups.items():
        steady = [r for r in records if proc_age(r) is not None and proc_age(r) > 3600]
        points = [(proc_age(r) / 3600, number(r["studio"].get("rss_bytes")) / MB)
                  for r in steady if r.get("_time") is not None and number(r["studio"].get("rss_bytes")) is not None]
        net = [(proc_age(r) / 3600, (number(r["studio"].get("rss_bytes")) - number(ring_meter(r).get("bytes"))) / MB)
               for r in steady if r.get("_time") is not None and number(r["studio"].get("rss_bytes")) is not None
               and number(ring_meter(r).get("bytes")) is not None]
        net_slope = ols_slope(net) if len(net) == len(points) else None
        span = (points[-1][0] - points[0][0]) * 3600 if len(points) >= 2 else 0
        item = {"incarnation": serial, "pid": pid, "start_ticks": ticks, "boot_id": boot,
                "workload_id": workload, "samples": len(records),
                "first_utc": utc(records[0].get("_time")), "last_utc": utc(records[-1].get("_time")),
                "post_hour_samples": len(points), "steady_span_s": span,
                "sufficient_steady_exposure": len(points) >= 2 and span >= retention_policy(policy)["min_steady_seconds"],
                "rss_slope_mb_per_hour": ols_slope(points),
                "net_rss_slope_mb_per_hour": net_slope,
                "retention": retention_analysis(records, policy)}
        for row in records:
            for field, target in (("rss_bytes", rss), ("hwm_bytes", hwm)):
                value = number(dict_value(row.get("studio")).get(field))
                if value is not None:
                    target.append(value / MB)
            value, cap = number(dict_value(row.get("studio")).get("rss_bytes")), number(ring_meter(row).get("max_bytes"))
            if base is not None and cap is not None:
                if budget is not None and cap + base > budget:
                    cap_over_budget.append(cap)
                if value is not None and value > cap + base:
                    over_budget.append({"utc": utc(row.get("_time")), "rss_bytes": value, "ring_max_bytes": cap})
        for field in ("fds", "threads"):
            values = [number(dict_value(r.get("studio")).get(field)) for r in steady]
            values = [v for v in values if v is not None]
            item[field + "_first"] = values[0] if values else None
            item[field + "_last"] = values[-1] if values else None
            item[field + "_net_drift"] = values[-1] - values[0] if len(values) >= 2 else None
            item[field + "_peak_growth"] = max(values) - values[0] if values else None
        incarnations.append(item)
    pooled = retention_band([d for i in incarnations for d in i["retention"]["aa_differences_mb"]], policy)
    for item in incarnations:
        own = retention_band(item["retention"]["aa_differences_mb"], policy)
        item["retention"]["band_source"] = "incarnation" if own is not None else "pooled" if pooled is not None else None
        item["retention"]["verdict"] = retention_verdict(item["retention"], own if own is not None else pooled)
    swap = [number(dict_value(r.get("studio")).get("swap_bytes")) for r in samples if pid_of(r) is not None]
    return {"rss_slope_mb_per_hour": None, "aggregate_slope_not_used": True,
            "peak_studio_swap_bytes": max((v for v in swap if v is not None), default=None),
            "peak_rss_plus_swap_mb": max((number(dict_value(r.get("studio")).get("rss_bytes")) + (number(dict_value(r.get("studio")).get("swap_bytes")) or 0)) / MB
                                         for r in samples if number(dict_value(r.get("studio")).get("rss_bytes")) is not None) if rss else None,
            "evidence": memory_evidence(samples, groups, policy, budget, base),
            "post_hour_samples": sum(i["post_hour_samples"] for i in incarnations),
            "peak_rss_mb": max(rss, default=None), "peak_hwm_mb": max(hwm, default=None),
            "rss_budget_bytes": budget, "memory_policy": policy,
            "rss_base_bytes": base, "samples_over_ring_budget": over_budget,
            "max_ring_cap_over_budget": max(cap_over_budget, default=None),
            "ring_missing_measurements": dict(ring_missing),
            "global_net_drift": {"fds": None, "threads": None}, "incarnations": incarnations,
            "missing_measurements": dict(missing)}


def launch_key(event: dict) -> tuple | None:
    fields = tuple(event.get(k) for k in ("boot_id", "pid", "start_ticks", "launch_id", "exe_sha256"))
    return fields if (all(v is not None and v != "" for v in fields)
                      and event.get("run_id") and event.get("service_id")
                      and re.fullmatch(r"[0-9a-fA-F]{64}", str(event.get("exe_sha256", "")))) else None


def restart_analysis(rows: list[dict], samples: list[dict], episodes: list[dict], meta: dict | None = None) -> dict:
    events = [r for r in rows if r.get("type") == "lifecycle"]
    launches, intents, exits, releases = {}, {}, {}, {}
    unknown_events, unexplained_exits = [], []
    for event in events:
        key, kind = launch_key(event), event.get("event")
        origin = event.get("source_run_id", event.get("run_id"))
        service = event.get("source_service_id", event.get("service_id"))
        expected_origin = (meta or {}).get("studio_run_id", (meta or {}).get("run_id"))
        expected_service = (meta or {}).get("studio_service_id")
        if key is None or (meta is not None and (origin != expected_origin or (expected_service and service != expected_service))):
            unknown_events.append(event.get("_line"))
            continue
        if kind == "launch":
            launches[key] = event
        elif kind == "stop_intent":
            intents[key] = event
        elif kind == "child_exit":
            exits[key] = event
        elif kind == "ownership_release":
            releases[key] = event
    def event_time(event):
        return number(event.get("monotonic_s")) if number(event.get("monotonic_s")) is not None else event.get("_time")
    def declared_exit(key):
        launch, stop, exit_row, release = (mapping.get(key) for mapping in (launches, intents, exits, releases))
        if not all((launch, stop, exit_row, release)):
            return False
        times = [event_time(e) for e in (launch, stop, exit_row, release)]
        return (all(t is not None for t in times) and times == sorted(times)
                and stop.get("reason") in {"camera_yield", "signal"}
                and exit_row.get("reason") == "declared"
                and exit_row.get("stop_reason") == stop.get("reason")
                and (number(exit_row.get("status")) is not None or number(exit_row.get("signal")) is not None)
                and all(e.get("run_id") == launch.get("run_id") and e.get("service_id") == launch.get("service_id")
                        for e in (stop, exit_row, release))
                and all(e.get("source_run_id", e.get("run_id")) == launch.get("source_run_id", launch.get("run_id"))
                        for e in (stop, exit_row, release)))
    for key, event in exits.items():
        if not declared_exit(key):
            unexplained_exits.append({"line": event.get("_line"), "pid": event.get("pid"),
                                      "launch_id": event.get("launch_id"), "reason": event.get("reason")})
    changes, previous, untracked = [], None, set()
    for row in rows:
        if row.get("type") not in {"sample", "transition"} or pid_of(row) is None:
            continue
        studio = dict_value(row.get("studio"))
        observed = (pid_of(row), row.get("studio_start_ticks", studio.get("start_ticks")),
                    row.get("studio_boot_id", studio.get("boot_id")))
        if not any(k[1:3] == observed[:2] and (observed[2] is None or k[0] == observed[2]) for k in launches):
            untracked.add(observed)
        if previous is not None and observed != previous:
            old_keys = [k for k in launches if k[1:3] == previous[:2] and (previous[2] is None or k[0] == previous[2])]
            new_keys = [k for k in launches if k[1:3] == observed[:2] and (observed[2] is None or k[0] == observed[2])]
            expected = False
            for old in old_keys:
                for new in new_keys:
                    if (declared_exit(old) and old != new
                            and intents[old].get("reason") == "camera_yield"
                            and launches[new].get("run_id") == launches[old].get("run_id")
                            and launches[new].get("service_id") == launches[old].get("service_id")
                            and event_time(launches[new]) >= event_time(releases[old])):
                        expected = True
            changes.append({"utc": utc(row.get("_time")), "old_pid": previous[0], "new_pid": observed[0],
                            "expected_yield": expected, "identity_receipts_complete": expected})
        previous = observed
    restarts, mainpids, service_changes, reset_rows, increases = [], [], [], [], []
    missing = 0
    for row in samples:
        service = dict_value(row.get("service"))
        restart, mainpid = number(service.get("NRestarts")), number(service.get("MainPID"))
        missing += int(restart is None or mainpid is None)
        if restart is not None:
            if restarts:
                delta = restart - restarts[-1]
                if delta < 0:
                    reset_rows.append(utc(row.get("_time")))
                elif delta > 0:
                    increases.append({"utc": utc(row.get("_time")), "delta": delta})
            restarts.append(restart)
        if mainpid is not None and mainpid > 0:
            if mainpids and mainpid != mainpids[-1]:
                service_changes.append({"utc": utc(row.get("_time")), "old_pid": mainpids[-1], "new_pid": mainpid})
            mainpids.append(mainpid)
    return {"studio_pid_changes": changes, "expected_studio_pid_changes": sum(x["expected_yield"] for x in changes),
            "unexpected_studio_pid_changes": sum(not x["expected_yield"] for x in changes),
            "unexplained_child_exits": unexplained_exits, "lifecycle_receipts": len(events),
            "invalid_lifecycle_receipt_lines": unknown_events,
            "untracked_process_identities": [list(v) for v in sorted(untracked, key=str)],
            "service_mainpid_changes": service_changes,
            "service_nrestarts_first": restarts[0] if restarts else None,
            "service_nrestarts_last": restarts[-1] if restarts else None,
            "service_nrestarts_delta": sum(x["delta"] for x in increases),
            "service_nrestarts_increases": increases, "service_nrestarts_resets": reset_rows,
            "missing_service_samples": missing}


def ledger_objects(state: dict) -> list[dict]:
    result = []
    for parent in (state, dict_value(state.get("meters"))):
        ledger = parent.get("ledger")
        if isinstance(ledger, dict):
            result.append(ledger)
    return result


# Typed, path-scoped fields. Unknown numeric fields cannot silently become loss.
# Decoder aliases here come from the display decoder, not the record branch.
COUNTER_SCHEMA = {
    "lost_frames": ("data_loss", "frames", "source"),
    "source_lost": ("data_loss", "packets", "source"),
    "starved": ("data_loss", "packets", "source"),
    "oversize": ("data_loss", "packets", "source"),
    "uncertain": ("uncertainty", "frames", "source"),
    "rec_unwritten": ("data_loss", "packets", "record"),
    "events_lost": ("data_loss", "events", "source"),
    "events_lost_hi": ("uncertainty_bound", "events", "source"),
    "before_base": ("display_or_notification", "events", "display_decoder"),
    "holes": ("display_or_notification", "incidents", "display_decoder"),
    "out_of_range": ("display_or_notification", "events", "display_decoder"),
    "reserved": ("display_or_notification", "words", "display_decoder"),
    "time_breaks": ("display_or_notification", "incidents", "display_decoder"),
    "view_thinned": ("display_or_notification", "packets", "display"),
    "view_thinned_packets": ("display_or_notification", "packets", "display"),
    "filtered_display": ("display_or_notification", "events", "display"),
    "filter_masked": ("display_or_notification", "events", "display"),
    "filter_unsupported": ("display_or_notification", "events", "display"),
    "replay_filtered": ("display_or_notification", "events", "display"),
    "rec_written": ("progress", "packets", "record"),
}


def counter_spec(path: str) -> tuple[str, str, str, str] | None:
    if path == "meters.storage.lossless_ev_s":
        return path, "capacity", "events/s", "storage"
    if path == "event_notifications_dropped":
        return path, "display_or_notification", "notifications", "notification"
    leaf = path.rsplit(".", 1)[-1]
    if path.startswith(("meters.ledger.", "ledger.")) and leaf in COUNTER_SCHEMA:
        canonical = "meters.ledger." + leaf
        return (canonical, *COUNTER_SCHEMA[leaf])
    return None


def counter_kind(path: str) -> str:
    spec = counter_spec(path)
    return spec[1] if spec else "unclassified"


def declared_counter(state: dict, path: str, row: dict | None = None) -> bool:
    # A broad clean flag cannot excuse arbitrary observed increments.
    ledger = dict_value(dict_value(state.get("meters")).get("ledger"))
    spec = counter_spec(path)
    return bool(row is not None and spec and spec[1] == "data_loss"
                and authoritative_source_proof(ledger, row))


def capture_validation(capture: dict | None, samples: list[dict], meta: dict) -> tuple[list[str], dict]:
    reasons, coverage = [], {}
    if capture is None:
        return ["CLI capture ledger summary unavailable"], coverage
    for field in ("exit_code", "frames", "events", "lost"):
        value = number(capture.get(field))
        if value is None:
            reasons.append("CLI summary missing numeric " + field)
        elif field != "exit_code" and value < 0:
            reasons.append("CLI summary has negative " + field)
    if not isinstance(capture.get("clean_except_declared"), bool):
        reasons.append("CLI summary missing clean_except_declared")
    if not isinstance(capture.get("ledger"), dict) or not capture["ledger"]:
        reasons.append("embedded CLI ledger unavailable")
    if capture.get("ledger_sidecar_exists") is not True:
        reasons.append("CLI retained ledger receipt unavailable")
    if str(capture.get("status", "")).lower() not in {"completed", "complete", "done", "success", "ok"}:
        reasons.append("CLI capture has not completed")
    start, end = timestamp(capture.get("started_epoch")), timestamp(capture.get("ended_epoch"))
    times = [r["_time"] for r in samples if r.get("_time") is not None]
    first, last = (min(times), max(times)) if times else (None, None)
    overlap = max(0.0, min(end, last) - max(start, first)) if None not in (start, end, first, last) and end > start else 0
    coverage.update(start_epoch=start, end_epoch=end, sampled_overlap_s=overlap)
    if overlap <= 0:
        reasons.append("CLI capture has no temporal overlap with sampled window")
    run_ids = {r.get("run_id") for r in samples}
    expected_run = meta.get("run_id")
    if not expected_run or run_ids != {expected_run} or capture.get("run_id") != expected_run:
        reasons.append("CLI capture run identity is missing or mismatched")
    expected, actual = dict_value(meta.get("provenance")), dict_value(capture.get("provenance"))
    for field in ("executable_sha256", "source_commit"):
        if not expected.get(field) or actual.get(field) != expected[field]:
            reasons.append("CLI capture provenance missing or mismatched: " + field)
    ledger_coverage = dict_value(capture.get("ledger_coverage"))
    if (ledger_coverage.get("complete") is not True or ledger_coverage.get("run_id") != expected_run
            or timestamp(ledger_coverage.get("started_epoch")) != start
            or timestamp(ledger_coverage.get("ended_epoch")) != end):
        reasons.append("CLI ledger acquisition interval coverage is unverified")
    return reasons, coverage


def sdk_ledger_valid(ledger: Any) -> bool:
    if not isinstance(ledger, dict) or not all(isinstance(ledger.get(k), list) for k in ("records", "anomalies", "overlaps")):
        return False
    for record in ledger["records"]:
        if not isinstance(record, dict) or not record.get("stage") or not record.get("cause"):
            return False
        if any(number(record.get(k)) is None or record[k] < 0 for k in ("frames", "packets", "words", "bytes", "events")):
            return False
        hi = record.get("events_hi")
        if hi is not None and (number(hi) is None or hi < record["events"]):
            return False
        if record.get("events_kind") not in {"exact", "between", "at_least"}:
            return False
    return True


def scoped_accounting_proof(live: dict) -> bool:
    return bool(live.get("source_available") is True and live.get("source_scope") == "sdk_capture"
                and sdk_ledger_valid(live.get("source_ledger"))
                and live.get("record_clean") is True and live.get("coverage_valid") is True
                and live.get("clean_except_declared") is True
                and number(live.get("generation")) is not None
                and number(live.get("source_acquisition")) is not None
                and number(live.get("started_mono_us")) is not None
                and number(live.get("observed_mono_us")) is not None
                and live["observed_mono_us"] >= live["started_mono_us"]
                and not live.get("finish_error"))


def authoritative_source_proof(ledger: dict, row: dict) -> bool:
    history = ledger.get("live_history", [])
    prior_unknown = number(ledger.get("live_unverified_generations"))
    dropped = number(ledger.get("live_history_dropped")) or 0
    history_ok = (isinstance(history, list)
                  and all(isinstance(h, dict) and h.get("terminal") is True and scoped_accounting_proof(h) for h in history)
                  and (prior_unknown == 0 or (dropped == 0 and prior_unknown is not None and len(history) >= prior_unknown)))
    return bool(row.get("state_identity_attested") is True
                and scoped_accounting_proof(dict_value(ledger.get("live_accounting")))
                and history_ok and number(ledger.get("live_lossy_generations")) == 0)


def loss_evidence_rows(samples: list[dict], lifecycle_rows: list[dict], meta: dict) -> tuple[list[dict], int]:
    launches = {launch_key(r): r for r in lifecycle_rows if r.get("type") == "lifecycle"
                and r.get("event") == "launch" and launch_key(r) is not None}
    result, retained = list(samples), 0
    for receipt in lifecycle_rows:
        if receipt.get("event") != "terminal_accounting" or receipt.get("type") != "lifecycle":
            continue
        key = launch_key(receipt)
        launch = launches.get(key)
        if (launch is None or receipt.get("run_id") != meta.get("run_id")
                or receipt.get("source_run_id", receipt.get("run_id")) != meta.get("studio_run_id", meta.get("run_id"))
                or receipt.get("exe_sha256") != dict_value(meta.get("provenance")).get("studio_sha256")
                or (receipt.get("_time") or 0) < (launch.get("_time") or 0)):
            continue
        accounting = dict_value(receipt.get("accounting"))
        if accounting.get("terminal") is not True:
            continue
        prior = [r for r in samples if pid_of(r) == receipt.get("pid")
                 and dict_value(r.get("studio")).get("start_ticks") == receipt.get("start_ticks")
                 and (r.get("_time") or 0) <= (receipt.get("_time") or 0)]
        row = copy.deepcopy(prior[-1]) if prior else {"studio": {"pid": receipt.get("pid"), "start_ticks": receipt.get("start_ticks"), "boot_id": receipt.get("boot_id")}, "sensor": {"terminal_receipt": True}}
        row.update(_time=receipt.get("_time"), _line=receipt.get("_line"), run_id=receipt.get("run_id"), state_identity_attested=True)
        ledger = dict_value(dict_value(dict_value(row.get("state")).get("meters")).get("ledger"))
        ledger.update(live_accounting=accounting)
        ledger.setdefault("live_unverified_generations", 0)
        ledger.setdefault("live_lossy_generations", 0)
        ledger.setdefault("live_history", [])
        row["state"] = {"meters": {"ledger": ledger}}
        row["counters"] = {"meters.ledger."+k: value for k, value in dict_value(accounting.get("health")).items() if k in COUNTER_SCHEMA}
        row["counters"].update({"meters.ledger."+k: accounting[k] for k in ("events_lost", "events_lost_hi") if number(accounting.get(k)) is not None})
        result.append(row)
        retained += 1
    return sorted(result, key=lambda r: (r.get("_time") or 0, r.get("_line", 0))), retained


def loss_analysis(samples: list[dict], episodes: list[dict], capture: dict | None,
                  capture_path: Path | None, capture_error: str | None, meta: dict | None = None,
                  lifecycle_rows: list[dict] | None = None) -> dict:
    evidence_rows, terminal_receipts = loss_evidence_rows(samples, lifecycle_rows or [], meta or {})
    previous, counters = {}, {}
    missing_counters = missing_state = missing_sensor = unknown_upper = waiting = 0
    ledger_lossy_rows, clean_assertions, alias_conflicts, acquisition_loss, unknown_upper_rows = [], [], [], [], []
    last_identity, serial, launched_in_window = None, 0, set()
    window_start = min((r["_time"] for r in samples if r.get("_time") is not None), default=None)
    unknown_fields = set()
    for row in evidence_rows:
        if pid_of(row) is None and during_yield(row.get("_time"), episodes):
            continue
        studio = dict_value(row.get("studio"))
        identity = (pid_of(row), studio.get("start_ticks"), studio.get("boot_id"))
        if identity[0] is not None and identity != last_identity:
            serial += 1
            last_identity = identity
            age = proc_age(row)
            if age is not None and window_start is not None and row.get("_time") is not None and row["_time"] - age >= window_start:
                launched_in_window.add(serial)
        state, sensor = dict_value(row.get("state")), dict_value(row.get("sensor"))
        missing_state += int(not state or bool(state.get("error")))
        missing_sensor += int(not sensor or bool(sensor.get("error")))
        for ledger in ledger_objects(state):
            waiting += int(ledger.get("state") == "waiting")
            if ledger.get("state") == "lossy":
                ledger_lossy_rows.append(utc(row.get("_time")))
            # Display status cannot provide authoritative source proof.
            if not authoritative_source_proof(ledger, row):
                unknown_upper += 1
                unknown_upper_rows.append({"utc": utc(row.get("_time")), "pid": pid_of(row),
                                           "terminal": dict_value(ledger.get("live_accounting")).get("terminal") is True})
            if isinstance(ledger.get("clean_except_declared"), bool):
                clean_assertions.append({"utc": utc(row.get("_time")), "value": ledger["clean_except_declared"]})
            live = dict_value(ledger.get("live_accounting"))
            branches = dict_value(live.get("health")).get("branches", [])
            record_failed = any(isinstance(b, dict) and ((number(b.get("unwritten")) or 0) > 0 or bool(b.get("failed"))) for b in branches if isinstance(branches, list))
            if row.get("state_identity_attested") is True and (live.get("state") == "lossy" or record_failed):
                acquisition_loss.append(utc(row.get("_time")))
            if live.get("source_available") is True and isinstance(live.get("clean_except_declared"), bool):
                clean_assertions.append({"utc": utc(row.get("_time")), "value": live["clean_except_declared"]})
        if identity[0] is None:
            missing_counters += 1
            continue
        values = dict_value(row.get("counters"))
        canonical_values = {}
        for path, raw in values.items():
            value, spec = number(raw), counter_spec(path)
            if value is None:
                continue
            if spec is None:
                unknown_fields.add(path)
                continue
            canonical, kind, unit, scope = spec
            if canonical in canonical_values and canonical_values[canonical][0] != value:
                alias_conflicts.append({"utc": utc(row.get("_time")), "counter": canonical})
            old = canonical_values.get(canonical)
            canonical_values[canonical] = (max(value, old[0]) if old else value, kind, unit, scope)
            item = counters.setdefault(canonical, {"kind": kind, "unit": unit, "scope": scope,
                "first": value, "last": value, "maximum": value, "positive_delta": 0.0,
                "declared_positive_delta": 0.0, "unattributed_positive_delta": 0.0,
                "initial_by_incarnation": [], "resets": [], "aliases": []})
            if path not in item["aliases"]:
                item["aliases"].append(path)
        if not any(v[1] == "data_loss" for v in canonical_values.values()):
            missing_counters += 1
        for canonical, (value, kind, unit, scope) in canonical_values.items():
            item, key = counters[canonical], (serial, canonical)
            if key not in previous:
                item["initial_by_incarnation"].append({"incarnation": serial, "value": value, "declared": declared_counter(state, canonical, row),
                                                       "launched_in_window": serial in launched_in_window})
                if serial in launched_in_window:
                    previous[key] = 0.0
            if key in previous and value < previous[key]:
                item["resets"].append({"utc": utc(row.get("_time")), "before": previous[key], "after": value})
            elif key in previous:
                delta = value - previous[key]
                item["positive_delta"] += delta
                item["declared_positive_delta" if declared_counter(state, canonical, row) else "unattributed_positive_delta"] += delta
            previous[key] = value
            item["last"], item["maximum"] = value, max(value, item["maximum"])
    final_states = {}
    for row in evidence_rows:
        if pid_of(row) is not None and row.get("state_identity_attested") is True:
            st = dict_value(row.get("studio"))
            final_states[(pid_of(row), st.get("start_ticks"))] = row
    last_sample = max((r for r in samples if r.get("_time") is not None),
                      key=lambda r: (r["_time"], r.get("_line", 0)), default=None)
    exited = {(r.get("pid"), r.get("start_ticks")) for r in lifecycle_rows or [] if r.get("type") == "lifecycle"
              and r.get("event") in {"stop_intent", "binary_stop_intent", "child_exit", "binary_exit", "terminal_accounting"}}
    terminal_unknown = []
    for key, row in final_states.items():
        if any(dict_value(l.get("live_accounting")).get("terminal") is True for l in ledger_objects(dict_value(row.get("state")))):
            continue
        if row is last_sample and key not in exited:
            continue
        terminal_unknown.append({"pid": key[0], "start_ticks": key[1], "last_utc": utc(row.get("_time"))})
    capture_reasons, coverage = capture_validation(capture, samples, meta or {})
    expected_provenance = dict_value((meta or {}).get("provenance"))
    bound_capture = bool(capture and coverage.get("sampled_overlap_s", 0) > 0
                         and (meta or {}).get("run_id") == capture.get("run_id")
                         and all(expected_provenance.get(k) and dict_value(capture.get("provenance")).get(k) == expected_provenance[k]
                                 for k in ("executable_sha256", "source_commit")))
    # A rejected capture is retained as evidence, but cannot establish soak loss proof.
    capture_info = {"path": str(capture_path) if capture_path else None, "error": capture_error,
                    "provided": capture_path is not None, "summary": capture,
                    "accepted_for_window": not capture_reasons, "bound_to_window": bound_capture, "coverage": coverage}
    return {"counters": counters, "missing_counter_samples": missing_counters,
            "missing_state_samples": missing_state, "missing_sensor_samples": missing_sensor,
            "unknown_loss_upper_bound_samples": unknown_upper, "unknown_loss_upper_bound_rows": unknown_upper_rows,
            "ledger_waiting_samples": waiting,
            "ledger_lossy_utc": ledger_lossy_rows, "authoritative_acquisition_loss_utc": acquisition_loss,
            "clean_except_declared_assertions": clean_assertions,
            "capture": capture_info, "capture_unverified_reasons": capture_reasons,
            "alias_conflicts": alias_conflicts, "unclassified_numeric_path_count": len(unknown_fields),
            "terminal_accounting_unverified_incarnations": len(terminal_unknown),
            "terminal_accounting_unverified": terminal_unknown, "retained_terminal_receipts": terminal_receipts}


def diagnostics(samples: list[dict], rows: list[dict], episodes: list[dict]) -> dict:
    health = {"ok_samples": 0, "failed_samples": 0, "failed_during_declared_yield": 0,
              "failed_outside_declared_yield": 0, "failed_allowed_recovery": 0, "failed_overdue_recovery": 0, "failed_normal": 0, "unknown_samples": 0}
    latencies, temperatures, disk_free, memory_free = [], [], [], []
    kernel_lines, kernel_read_errors, read_errors = [], [], []
    throttle_samples, throttle_events, historical_samples, unknown_throttle = 0, [], 0, 0
    active_or, historical_or, previous_mask = 0, 0, None
    gaps, gap = [], None
    for row in samples:
        now = row.get("_time")
        declared = during_yield(now, episodes)
        ok = healthy(row)
        if ok is True:
            health["ok_samples"] += 1
        elif ok is False:
            health["failed_samples"] += 1
            health["failed_during_declared_yield" if declared else "failed_outside_declared_yield"] += 1
            phase = availability_phase(now, episodes)
            if phase in {"allowed_recovery", "overdue_recovery", "normal"}:
                health["failed_" + phase] += 1
        else:
            health["unknown_samples"] += 1
        latency = number(dict_value(row.get("health")).get("latency_ms"))
        if latency is not None:
            latencies.append(latency)
        eps = number(dict_value(dict_value(dict_value(row.get("state")).get("meters")).get("stats")).get("ev_s"))
        if eps is None:
            eps = number(row.get("event_rate_eps"))
        kind = "unavailable" if eps is None else "zero_eps" if eps <= 0 else None
        if kind is not None:
            if gap is None or gap["kind"] != kind or gap["declared_yield"] != declared:
                if gap is not None:
                    gap["end_epoch"] = now
                    gaps.append(gap)
                gap = {"kind": kind, "start_epoch": now, "last_epoch": now, "declared_yield": declared, "samples": 0}
            gap["samples"] += 1
            gap["last_epoch"] = now
        elif gap is not None:
            gap["end_epoch"] = now
            gaps.append(gap)
            gap = None
        temperature = number(row.get("temperature_c"))
        if temperature is not None:
            temperatures.append(temperature)
        disk = dict_value(row.get("disk"))
        memory = dict_value(row.get("memory"))
        for dest, value in ((disk_free, row.get("disk_free_bytes", disk.get("free_bytes"))),
                            (memory_free, row.get("mem_available_bytes", memory.get("available_bytes")))):
            value = number(value)
            if value is not None:
                dest.append(value)
        throttle = dict_value(row.get("throttled"))
        mask = number(throttle.get("value"))
        if mask is None:
            raw = str(throttle.get("raw", ""))
            match = re.search(r"(?:0x)[0-9a-fA-F]+", raw)
            mask = int(match.group(0), 16) if match else None
        if mask is None:
            unknown_throttle += 1
        else:
            mask = int(mask)
            active, historical = mask & 0xF, mask & 0xF0000
            active_or |= active
            historical_or |= historical
            throttle_samples += int(bool(active))
            historical_samples += int(bool(historical))
            if mask != previous_mask:
                throttle_events.append({"utc": utc(now), "mask": mask, "hex": hex(mask),
                                        "active_mask": active, "historical_mask": historical})
            previous_mask = mask
        kernel = dict_value(row.get("kernel"))
        if kernel.get("error"):
            kernel_read_errors.append({"utc": utc(now), "error": kernel["error"]})
        elif not kernel:
            kernel_read_errors.append({"utc": utc(now), "error": "kernel field unavailable"})
        lines = kernel.get("lines", [])
        if isinstance(lines, str):
            lines = lines.splitlines()
        for line in lines if isinstance(lines, list) else []:
            if KERNEL_MATCH.search(str(line)):
                kernel_lines.append({"utc": utc(now), "line": str(line), "error_match": bool(KERNEL_ERROR.search(str(line)))})
        errors = row.get("errors", [])
        if errors:
            read_errors.append({"utc": utc(now), "errors": errors})
    if gap is not None:
        gap["end_epoch"] = gap["last_epoch"]
        gap["pending"] = True
        gaps.append(gap)
    for item in gaps:
        start, end = item.get("start_epoch"), item.get("end_epoch")
        item["start_utc"], item["end_utc"] = utc(start), utc(end)
        item["duration_s"] = max(0, end - start) if start is not None and end is not None else None
    health["max_latency_ms"] = max(latencies, default=None)
    health["median_latency_ms"] = statistics.median(latencies) if latencies else None
    health_episodes, failure = [], None
    health["failed_transition_records"] = 0
    health["failed_transition_by_phase"] = dict.fromkeys(("external_ownership", "allowed_recovery", "overdue_recovery", "normal", "unknown"), 0)
    for row in rows:
        if row.get("type") not in {"sample", "transition"}:
            continue
        now, ok = row.get("_time"), healthy(row)
        if row.get("type") == "transition" and ok is False:
            health["failed_transition_records"] += 1
            health["failed_transition_by_phase"][availability_phase(now, episodes)] += 1
        if ok is False and failure is None:
            failure = {"start_epoch": now, "start_utc": utc(now),
                       "declared_yield_at_start": during_yield(now, episodes)}
            health_episodes.append(failure)
        if failure is not None and ok is True:
            failure.update(end_utc=utc(now), duration_s=now - failure["start_epoch"], pending=False)
            failure = None
    if failure is not None:
        end = max((r["_time"] for r in rows if r.get("_time") is not None), default=failure["start_epoch"])
        failure.update(end_utc=utc(end), duration_s=end - failure["start_epoch"], pending=True)
    return {"health": health, "event_rate_gaps": gaps,
            "health_failure_episodes": health_episodes,
            "zero_eps_gap_count": sum(g["kind"] == "zero_eps" for g in gaps),
            "unavailable_eps_gap_count": sum(g["kind"] == "unavailable" for g in gaps),
            "throttling": {"active_samples": throttle_samples, "historical_bit_samples": historical_samples,
                           "active_mask_or": active_or, "historical_mask_or": historical_or,
                           "unavailable_samples": unknown_throttle, "mask_events": throttle_events},
            "kernel": {"matching_line_count": len(kernel_lines),
                       "error_line_count": sum(k["error_match"] for k in kernel_lines),
                       "lines": kernel_lines, "read_errors": kernel_read_errors},
            "sampler_read_errors": read_errors, "max_temperature_c": max(temperatures, default=None),
            "min_disk_free_bytes": min(disk_free, default=None), "min_mem_available_bytes": min(memory_free, default=None)}


def verdict(name: str, failures: list[str], unknown: list[str], complete: dict, evidence: str,
            pending: bool = False) -> dict:
    status = ("FAIL" if failures else "INCOMPLETE" if pending or not complete["complete"]
              else "UNVERIFIED" if unknown else "PASS")
    return {"promise": name, "verdict": status, "evidence": evidence,
            "failures": failures, "unverified_reasons": list(dict.fromkeys(unknown))}


def acceptance_label(memory: dict) -> str:
    policy = memory.get("memory_policy", {})
    full = policy.get("acceptance") == "bounded_allocation"
    return "bounded allocation" if full and memory["evidence"]["capacity_inventory"] else "observed memory stability"


def memory_findings(memory: dict) -> tuple[list[str], list[str], bool]:
    failures, unknown = [], []
    policy = memory.get("memory_policy", {})
    budget = memory.get("rss_budget_bytes")
    if budget is None or budget <= 0 or policy.get("predeclared") is not True:
        unknown.append("absolute RSS budget was not predeclared before this run")
    elif memory["peak_rss_mb"] is not None and memory["peak_rss_mb"] * MB > budget:
        failures.append("absolute RSS budget exceeded")
    if memory.get("samples_over_ring_budget"):
        failures.append("RSS exceeded the reported ring cap plus the declared base")
    if memory.get("max_ring_cap_over_budget") is not None:
        failures.append("reported ring cap leaves less than the declared base under the budget")
    ring_missing = memory.get("ring_missing_measurements", {"ring_bytes": "unavailable"})
    for field, count in ring_missing.items():
        unknown.append(f"{count} Studio samples lack state.meters.ring.{field.removeprefix('ring_')}")
    if not memory["incarnations"]:
        unknown.append("no attested Studio incarnation samples")
    pending = bool(ring_missing)
    for inc in memory["incarnations"]:
        if not inc["sufficient_steady_exposure"]:
            unknown.append(f"incarnation {inc['incarnation']} has insufficient attested steady-state exposure")
        if inc.get("workload_id") not in policy.get("workloads", []):
            unknown.append(f"incarnation {inc['incarnation']} workload is undeclared")
        retention = inc.get("retention") or {"unknown": ["retained-memory analysis unavailable"], "verdict": {"status": "UNKNOWN"}}
        rv = retention["verdict"]
        unknown.extend(f"incarnation {inc['incarnation']}: {x}" for x in retention["unknown"])
        if rv["status"] == "FAIL":
            if rv["growth_mb"] > rv["limit_mb"]:
                failures.append(f"incarnation {inc['incarnation']} retained memory grew {rv['growth_mb']:.3g} MB after warm-up "
                                f"that no measured resident capacity explains (limit {rv['limit_mb']:.3g} MB A/A band)")
            if (rv.get("in_phase_growth_mb") or 0) > rv["limit_mb"]:
                failures.append(f"incarnation {inc['incarnation']} retained memory grew {rv['in_phase_growth_mb']:.3g} MB inside a "
                                f"high-input phase that no measured resident capacity explains (limit {rv['limit_mb']:.3g} MB A/A band)")
        elif rv["status"] == "NO_BAND":
            unknown.append(f"incarnation {inc['incarnation']} has fewer A/A quiet-block pairs than the noise band needs")
        elif rv["status"] == "NOT_YET_EVALUABLE":
            unknown.append(f"incarnation {inc['incarnation']} has insufficient attested steady-state exposure")
        elif rv["status"] == "INCOMPLETE":
            pending = True
            unknown.append(f"incarnation {inc['incarnation']} ends inside the high-input phase that began {rv['unfinished_peak_utc']}; "
                           f"no quiet block follows it")
        for field in ("fds", "threads"):
            delta = inc[field + "_net_drift"]
            if delta is None:
                unknown.append(f"incarnation {inc['incarnation']} has insufficient steady {field} samples")
            elif delta > 0:
                failures.append(f"incarnation {inc['incarnation']} steady {field} grew by {delta:g}")
    if memory["missing_measurements"]:
        unknown.append("resource measurements or independent process-age attestation unavailable")
    evidence = memory["evidence"]
    full = policy.get("acceptance") == "bounded_allocation"
    required = set(policy.get("require", [])) | (set(FULL_RULE_FIELDS) if full else set())
    if policy.get("memory_locked") is True:
        required |= {"memory_lock", "studio_smaps"}
    if budget and memory.get("peak_rss_plus_swap_mb") is not None and memory["peak_rss_plus_swap_mb"] * MB > budget:
        failures.append("resident plus swapped Studio memory exceeded the budget")
    for field in FULL_RULE_FIELDS:
        if field in required and evidence["missing"][field]:
            unknown.append(f"{evidence['missing'][field]} samples lack {field.replace('_', ' ')}")
    if evidence["stale_readings"]:
        failures.append(f"{len(evidence['stale_readings'])} memory readings were not fresh: their acquisition counter or "
                        f"timestamp repeated, went backwards or disagreed with the sample clock")
    if evidence["context_switch_regressions"]:
        failures.append(f"Studio's context-switch count did not advance in {len(evidence['context_switch_regressions'])} "
                        f"samples, so those readings were not fresh")
    for key in HOST_COUNTERS:
        count = sum(x["counter"] == key for x in evidence["host_counter_regressions"])
        if count:
            failures.append(f"host counter {key} went backwards {count} times within one boot")
    if policy.get("memory_locked") is True:
        if evidence["unlocked_samples"]:
            failures.append(f"Studio memory was not locked in {evidence['unlocked_samples']} samples "
                            f"(memory_lock false or a resident lockable mapping without the lo flag)")
        if (memory.get("peak_studio_swap_bytes") or 0) > 0:
            failures.append(f"locked Studio memory was swapped ({memory['peak_studio_swap_bytes']:g} bytes)")
    if "swap_owners" in required and evidence["incomplete_swap_scans"]:
        unknown.append(f"{evidence['incomplete_swap_scans']} swap-owner scans were not complete")
    if full or evidence["capacity_ceiling_sum_bytes"] is not None or evidence["capacity_inventory_gaps"]:
        if evidence["capacity_inventory"] is None:
            unknown.append("the soak settings declare no capacity inventory")
        elif evidence["capacity_inventory_gaps"]:
            unknown.append(f"{evidence['capacity_inventory_gaps']} samples lack part of the capacity inventory "
                           f"{evidence['capacity_inventory']}")
    if evidence["unexpected_capacities"]:
        unknown.append(f"capacities outside the declared inventory: {evidence['unexpected_capacities']}")
    if evidence["duplicate_capacities"]:
        failures.append(f"{len(evidence['duplicate_capacities'])} samples report duplicate capacity names or regions")
    if evidence["raised_ceilings"]:
        failures.append(f"capacity ceiling raised after the first sample in {len(evidence['raised_ceilings'])} readings "
                        f"({sorted({str(x['name']) for x in evidence['raised_ceilings']})})")
    if evidence["capacity_faults"]:
        failures.append(f"{len(evidence['capacity_faults'])} capacity readings lack a byte ceiling, overflow policy or "
                        f"overflow counter, or exceed their ceiling")
    if evidence["capacity_ceilings_over_budget"]:
        failures.append(f"capacity ceilings {evidence['capacity_ceiling_sum_bytes'] / MB:.6g} MB plus the declared base "
                        f"exceed the budget")
    if evidence["overflow_counter_regressions"]:
        failures.append(f"{len(evidence['overflow_counter_regressions'])} overflow counters went backwards")
    if "host_pressure" in required and not evidence["pressure_covers_window"]:
        unknown.append(f"memory pressure readings ({evidence['pressure_readings']}) do not cover the whole window")
    psi_limit = number(policy.get("psi_full_max_fraction"))
    if psi_limit is not None and (evidence["psi_full_stall_fraction"] or 0) > psi_limit:
        failures.append(f"memory pressure stalled all tasks {evidence['psi_full_stall_fraction']:.3%} of the time")
    return failures, unknown, pending


def promises(result: dict) -> list[dict]:
    complete, memory, restart, yields, loss = (result[k] for k in ("completeness", "resources", "restarts", "yields", "loss"))
    failures, unknown, pending = memory_findings(memory)
    budget, base = memory.get("rss_budget_bytes"), memory.get("rss_base_bytes")
    label = acceptance_label(memory)
    bounded = verdict("Bounded memory", failures, unknown, complete,
                      f"acceptance: {label}; per-incarnation warmup 3600 s; retained memory (RSS + swap - measured resident "
                      f"capacity) must not grow after warm-up, nor inside a high-input phase, beyond the A/A band calibrated "
                      f"on the first quiet hour; "
                      f"peak {fmt(memory['peak_rss_mb'])} MB; budget {fmt(budget / MB if budget else None)} MB; "
                      f"per-sample budget {'ring cap + ' + fmt(base / MB) + ' MB base' if base else 'not declared'}; "
                      f"{len(memory['incarnations'])} incarnations", pending=pending)
    bounded["acceptance"] = label
    failures, unknown = [], []
    if restart["unexpected_studio_pid_changes"]:
        failures.append("unexplained Studio process identity replacements")
    if restart.get("unexplained_child_exits"):
        failures.append("managed child exited without matching declared lifecycle receipts")
    if not restart.get("lifecycle_receipts") or restart.get("invalid_lifecycle_receipt_lines") or restart.get("untracked_process_identities"):
        unknown.append("complete managed-child lifecycle receipts unavailable")
    if restart["service_mainpid_changes"]:
        failures.append("service MainPID changed")
    if restart["service_nrestarts_delta"] > 0:
        failures.append("systemd NRestarts increased")
    if restart["missing_service_samples"] or restart["service_nrestarts_resets"]:
        unknown.append("service counters unavailable or reset")
    health = result["diagnostics"]["health"]
    if health["failed_outside_declared_yield"]:
        unknown.append("health failures outside declared yields need inspection")
    if health["unknown_samples"]:
        unknown.append("health observations unavailable")
    if memory["missing_measurements"].get("studio_outside_yield") or memory["missing_measurements"].get("start_ticks"):
        unknown.append("Studio process identity unavailable in some samples")
    no_restarts = verdict("No unexpected restarts", failures, unknown, complete,
                          f"unexplained process changes {restart['unexpected_studio_pid_changes']}; "
                          f"yield PID changes {restart['expected_studio_pid_changes']}; NRestarts +{restart['service_nrestarts_delta']:g}")
    failures, unknown = [], []
    for episode in yields["episodes"]:
        if episode["verdict"] == "FAIL":
            failures.append(f"yield at {episode['yield_utc']} was not ready within 30 seconds")
        elif episode["verdict"] != "PASS":
            unknown.append(f"yield at {episode['yield_utc']} has incomplete or ambiguous recovery evidence")
    if yields["unknown_camera_lock_rows"]:
        unknown.append("camera lock holder unavailable in some observations")
    if not yields["transition_records"]:
        unknown.append("one-second transition observations unavailable")
    recovery = verdict("Every yield resumed within 30 s", failures, unknown, complete,
                       f"yields {yields['expected_yields']}; resumed {yields['resumed_yields']}; pending {yields['pending_yields']}",
                       pending=bool(yields["pending_yields"]))
    failures, unknown = [], list(loss["capture_unverified_reasons"])
    for path, counter in loss["counters"].items():
        if counter["kind"] != "data_loss":
            continue
        if counter["unattributed_positive_delta"] > 0:
            failures.append(f"{path} increased by {counter['unattributed_positive_delta']:g} without source-specific clean_except_declared proof")
        if any(x["value"] > 0 and not x.get("declared") and not x.get("launched_in_window") for x in counter["initial_by_incarnation"]):
            unknown.append(f"{path} has positive initial/preexisting readings")
        if counter["resets"]:
            unknown.append(f"{path} reset within an incarnation")
    if loss.get("authoritative_acquisition_loss_utc"):
        failures.append("authoritative source/record accounting reports acquisition loss")
    if loss.get("terminal_accounting_unverified_incarnations"):
        unknown.append("terminal Studio generation accounting is unavailable")
    if loss.get("alias_conflicts"):
        unknown.append("counter aliases disagree")
    capture = loss["capture"]["summary"]
    if capture is not None and loss["capture"].get("bound_to_window"):
        if number(capture.get("exit_code")) not in (None, 0):
            failures.append("CLI capture exited unsuccessfully")
        if capture.get("clean_except_declared") is False:
            failures.append("CLI ledger reports loss outside declared records")
    if any(not x["value"] for x in loss["clean_except_declared_assertions"]):
        failures.append("Studio ledger clean_except_declared is false")
    for key, message in (("missing_counter_samples", "loss counters unavailable"),
                         ("missing_state_samples", "state endpoint unavailable"),
                         ("missing_sensor_samples", "sensor endpoint unavailable"),
                         ("unknown_loss_upper_bound_samples", "lost-event upper bound is unknown"),
                         ("ledger_waiting_samples", "Studio ledger was waiting for camera data")):
        if loss[key]:
            unknown.append(f"{message} in {loss[key]} samples")
    data_counters = [x for x in loss["counters"].values() if x["kind"] == "data_loss"]
    if not data_counters:
        unknown.append("no Studio data-loss counters")
    no_loss = verdict("No loss outside declared records", failures, unknown, complete,
                      f"data-loss counters {len(data_counters)}; positive increments "
                      f"{sum(x['positive_delta'] > 0 for x in data_counters)}; CLI ledger "
                      f"{capture.get('clean_except_declared') if capture else 'unavailable'}")
    return [bounded, no_restarts, recovery, no_loss]


def fmt(value: Any) -> str:
    return "unavailable" if value is None else f"{value:.6g}" if isinstance(value, (int, float)) else str(value)


def print_report(result: dict) -> None:
    comp = result["completeness"]
    print(f"Input: {result['artifacts']['input']}")
    print(f"Window: {comp['first_utc']} to {comp['last_utc']} ({comp['observed_duration_s'] / 3600:.3f} h)")
    print("Completeness: " + ("COMPLETE" if comp["complete"] else "INCOMPLETE: " + "; ".join(comp["reasons"])))
    print("\n| Promise | Verdict | Evidence |\n|---|---|---|")
    for item in result["promises"]:
        print(f"| {item['promise']} | {item['verdict']} | {item['evidence']} |")
    print("\nMB = 1,000,000 bytes. Retained memory (RSS + swap - the measured resident bytes of each declared capacity, up to its first ceiling) is judged per incarnation after its first hour; a step only such a capacity explains is not a leak.")
    print("Recovery requires attested fresh camera packet progress. HTTP availability is a separate diagnostic. Every release attempt is retained.")
    for item in result["promises"]:
        for message in item["failures"] + item["unverified_reasons"]:
            print(f"  {item['promise']}: {message}")
    diagnostics = result["diagnostics"]
    health = diagnostics["health"]
    print(f"\nSamples: {result['records']['samples']}; transitions: {result['records']['transitions']}; JSONL errors: {len(result['parse_errors'])}")
    print(f"Health failures: {health['failed_samples']} ({health['failed_during_declared_yield']} during declared yields, {health['failed_outside_declared_yield']} outside); unknown {health['unknown_samples']}; max latency {fmt(health['max_latency_ms'])} ms")
    print(f"Health failure episodes including transitions: {len(diagnostics['health_failure_episodes'])}; failed transition records {health['failed_transition_records']}")
    gaps = diagnostics["event_rate_gaps"]
    print(f"EPS gaps: {diagnostics['zero_eps_gap_count']} at zero EPS, {diagnostics['unavailable_eps_gap_count']} unavailable; total observed duration {sum(g['duration_s'] or 0 for g in gaps):.3f} s")
    for gap in gaps:
        print(f"  {gap['kind']}: {gap['start_utc']} to {gap['end_utc']}, {fmt(gap['duration_s'])} s, declared_yield={gap['declared_yield']}, pending={gap.get('pending', False)}")
    throttle = diagnostics["throttling"]
    print(f"Throttling: {throttle['active_samples']} active samples, {throttle['historical_bit_samples']} with historical bits; active mask {hex(throttle['active_mask_or'])}, historical mask {hex(throttle['historical_mask_or'])}, unknown {throttle['unavailable_samples']}")
    kernel = diagnostics["kernel"]
    print(f"Kernel: {kernel['matching_line_count']} matching lines, {kernel['error_line_count']} error matches, {len(kernel['read_errors'])} read errors")
    print(f"Other sampler read-error rows: {len(diagnostics['sampler_read_errors'])}; max temperature {fmt(diagnostics['max_temperature_c'])} C")
    for inc in result["resources"]["incarnations"]:
        rv = inc["retention"]["verdict"]
        print(f"  Incarnation {inc['incarnation']} PID {inc['pid']}: retained memory {rv['status']}, growth {fmt(rv['growth_mb'])} MB "
              f"against {fmt(rv['limit_mb'])} MB, {inc['retention']['judged_peaks']} input peaks after warm-up; "
              f"RSS slope {fmt(inc['rss_slope_mb_per_hour'])} MB/hour (diagnostic only); fd drift {fmt(inc['fds_net_drift'])}, thread drift {fmt(inc['threads_net_drift'])}")
    for episode in result["yields"]["episodes"]:
        print(f"  Yield {episode['yield_utc']}: release {episode['release_utc']}, recovered {episode['recovered_utc']}, observed {fmt(episode.get('recovery_s'))} s, bounds [{fmt(episode.get('recovery_lower_bound_s', episode.get('pending_recovery_lower_bound_s')))}, {fmt(episode.get('recovery_upper_bound_s'))}] s, {episode['verdict']}")
    for error in result["parse_errors"]:
        print(f"  JSONL line {error['line']}: {error['error']}")
    print("\nArtifacts:")
    for key, value in result["artifacts"].items():
        print(f"  {key}: {value or 'unavailable'}")


def memory_policy(meta: dict | None) -> dict:
    meta = meta or {}
    policy = dict(dict_value(meta.get("memory_policy")))
    declared, start = timestamp(policy.get("declared_epoch")), timestamp(meta.get("started_epoch"))
    policy["predeclared"] = declared is not None and start is not None and declared <= start
    return policy


def analyze(args: argparse.Namespace) -> dict:
    source = Path(args.input).resolve()
    meta_path = discover(source, args.meta, "sampler.meta.json")
    done_path = discover(source, args.done, "sampler.complete.json")
    capture_path = Path(args.capture_summary).resolve() if args.capture_summary else None
    rows, parse_errors = read_rows(source)
    meta, meta_error = load_object(meta_path)
    done, done_error = load_object(done_path)
    capture, capture_error = load_object(capture_path)
    samples = [r for r in rows if r.get("type") == "sample"]
    complete = completeness(rows, samples, parse_errors, meta, done)
    timeline = sorted((r for r in rows if r.get("_time") is not None), key=lambda r: (r["_time"], r["_line"]))
    samples = [r for r in timeline if r.get("type") == "sample"]
    origin = min((r["_time"] for r in timeline), default=None)
    yields, episodes = yield_analysis(timeline)
    result = {"schema_version": 2,
              "artifacts": {"input": str(source), "meta": str(meta_path) if meta_path else None,
                            "done": str(done_path) if done_path else None,
                            "capture_summary": str(capture_path) if capture_path else None,
                            "capture_ledger": (str(capture_path) + "#ledger") if capture and isinstance(capture.get("ledger"), dict) else None,
                            "output_json": str(Path(args.output_json).resolve()) if args.output_json else None},
              "artifact_errors": {"meta": meta_error, "done": done_error, "capture_summary": capture_error},
              "records": {"total": len(rows), "samples": len(samples),
                          "transitions": sum(r.get("type") == "transition" for r in rows),
                          "wrapper": sum(r.get("type") == "wrapper" for r in rows)},
              "parse_errors": parse_errors, "completeness": complete,
              "resources": resource_analysis(samples, episodes, origin, memory_policy(meta)),
              "restarts": restart_analysis(timeline, samples, episodes, meta), "yields": yields,
              "loss": loss_analysis(samples, episodes, capture, capture_path, capture_error, meta, timeline),
              "diagnostics": diagnostics(samples, timeline, episodes)}
    result["promises"] = promises(result)
    return result


def analyze_prefix(raw: bytes, meta: dict, done: dict | None, capture: dict | None,
                   *, boundary_s: int, observed_elapsed_s: float) -> dict:
    """Evaluate unchanged acceptance thresholds on an immutable JSONL byte prefix.

    PASS is scoped to the covered prefix. Future exposure is explicit, and a
    final checkpoint still requires the original clean DONE/full-day semantics.
    The caller supplies stable bytes, never a concurrently growing pathname.
    """
    if boundary_s not in (21600, 43200, 64800, 86400) or not math.isfinite(observed_elapsed_s) or observed_elapsed_s < boundary_s:
        raise ValueError("checkpoint boundary has not been observed")
    rows, errors, deferred = [], [], 0
    for line_no, line in enumerate(raw.decode('utf-8-sig').splitlines(), 1):
        try:
            row = json.loads(line, parse_constant=invalid_constant, parse_float=finite_float)
            if not isinstance(row, dict):
                raise ValueError("expected a JSON object")
            elapsed = number(row.get('elapsed_s'))
            if elapsed is None or elapsed < 0:
                raise ValueError("checkpoint record lacks finite nonnegative observer elapsed_s")
            if elapsed > boundary_s:
                deferred += 1
                continue
            row['_line'], row['_time'] = line_no, row_time(row)
            rows.append(row)
        except (ValueError, TypeError) as error:
            errors.append({'line': line_no, 'error': str(error)})
    samples = [r for r in rows if r.get('type') == 'sample']
    final = boundary_s == DAY
    complete = completeness(rows, samples, errors, meta, done)
    if not final:
        removable = {'24-hour window incomplete'}
        if done is None:
            removable.add('clean sampler DONE marker unavailable')
        complete['reasons'] = [r for r in complete['reasons'] if r not in removable]
    interval = first_numeric(meta, 'interval_seconds', 'interval_s') or 60
    tolerance = max(interval * 1.75, interval + 10)
    elapsed_samples = sorted(r['elapsed_s'] for r in samples)
    if not elapsed_samples or elapsed_samples[0] > tolerance or boundary_s - elapsed_samples[-1] > tolerance:
        complete['reasons'].append('checkpoint periodic samples do not cover the boundary')
    if any(b-a > tolerance for a,b in zip(elapsed_samples, elapsed_samples[1:])):
        complete['reasons'].append('checkpoint observer-clock sample coverage has gaps')
    complete['complete'] = not complete['reasons']
    timeline = sorted((r for r in rows if r.get('_time') is not None), key=lambda r: (r['_time'], r['_line']))
    samples = [r for r in timeline if r.get('type') == 'sample']
    origin = min((r['_time'] for r in timeline), default=None)
    yields, episodes = yield_analysis(timeline)
    resources = resource_analysis(samples, episodes, origin, memory_policy(meta))
    pending = []
    for inc in resources['incarnations']:
        if not inc['sufficient_steady_exposure']:
            pending.append({'rule': 'Bounded memory', 'incarnation': inc['incarnation'],
                            'requirement': '3600s steady exposure after 3600s warmup',
                            'status': 'not_yet_evaluable'})
            # Short-span estimates cannot decide the steady-state rule. Absolute
            # RSS, missing age attestation, and every other rule remain active.
            inc['rss_slope_mb_per_hour'] = inc['net_rss_slope_mb_per_hour'] = None
            inc['fds_net_drift'] = inc['threads_net_drift'] = None
    loss = loss_analysis(samples, episodes, capture, Path('capture/capture.summary.json') if capture else None,
                         None, meta, timeline)
    result = {'schema_version': 3, 'completeness': complete, 'resources': resources,
              'restarts': restart_analysis(timeline, samples, episodes, meta), 'yields': yields,
              'loss': loss, 'diagnostics': diagnostics(samples, timeline, episodes),
              'parse_errors': errors, 'records': {'total':len(rows), 'deferred_after_boundary':deferred}}
    result['promises'] = promises(result)
    if not final:
        pending.append({'rule': 'Full 24h exposure', 'requirement':'clean 86400s observer completion',
                        'status':'not_yet_evaluable'})
        for claim in result['promises']:
            # Only temporal requirements are deferred. Missing/invalid evidence
            # for the already observed interval remains INCOMPLETE.
            deferred_reasons = [r for r in claim['unverified_reasons'] if
                               'insufficient attested steady-state exposure' in r or
                               'has insufficient steady fds samples' in r or
                               'has insufficient steady threads samples' in r]
            claim['unverified_reasons'] = [r for r in claim['unverified_reasons'] if r not in deferred_reasons]
            if claim['verdict'] != 'FAIL':
                claim['verdict'] = 'INCOMPLETE' if not complete['complete'] or claim['unverified_reasons'] or (claim['promise'] == 'Every yield resumed within 30 s' and yields['pending_yields']) else 'PASS'
    for claim in result['promises']:
        if claim['verdict'] == 'UNVERIFIED':
            claim['verdict'] = 'INCOMPLETE'
        claim['scope'] = 'data_through_checkpoint'
        claim['not_yet_evaluable'] = [p for p in pending if p['rule'] == claim['promise']]
    verdicts = [p['verdict'] for p in result['promises']]
    result.update(boundary_s=boundary_s, observed_elapsed_s=observed_elapsed_s,
                  scope='data_through_checkpoint', not_yet_evaluable=pending,
                  verdict='FAIL' if 'FAIL' in verdicts else 'INCOMPLETE' if 'INCOMPLETE' in verdicts or (final and pending) else 'PASS')
    result['full_24h_acceptance'] = final and result['verdict'] == 'PASS'
    return result


def offline_checkpoint(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    source = Path(args.input).resolve()
    raw = gzip.decompress(source.read_bytes()) if source.suffix.lower() == ".gz" else source.read_bytes()
    paths = {"meta": discover(source, args.meta, "sampler.meta.json"),
             "done": discover(source, args.done, "sampler.complete.json"),
             "capture": Path(args.capture_summary).resolve() if args.capture_summary else None}
    loaded = {name: load_object(path) for name, path in paths.items()}
    if loaded["meta"][0] is None:
        parser.error("sampler metadata unavailable: " + str(loaded["meta"][1]))
    observed = number(dict_value(loaded["done"][0]).get("elapsed_s")) or -1.0
    for line in raw.decode("utf-8-sig").splitlines():
        try:
            observed = max(observed, number(json.loads(line).get("elapsed_s")) or -1.0)
        except (ValueError, AttributeError):
            continue
    result = analyze_prefix(raw, loaded["meta"][0], loaded["done"][0], loaded["capture"][0],
                            boundary_s=args.checkpoint_boundary, observed_elapsed_s=observed)
    result["artifacts"] = {"input": str(source), **{k: str(v) if v else None for k, v in paths.items()}}
    if args.output_json:
        output = Path(args.output_json).resolve()
        if output in {source, *(p for p in paths.values() if p)}:
            parser.error("--output-json must differ from the evidence artifacts")
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Checkpoint {result['boundary_s']} s: {result['verdict']}; full 24 h acceptance {result['full_24h_acceptance']}")
    for item in result["promises"]:
        print(f"| {item['promise']} | {item['verdict']} | {item['evidence']} |")
        for message in item["failures"] + item["unverified_reasons"]:
            print(f"  {item['promise']}: {message}")
    for row in result["loss"]["unknown_loss_upper_bound_rows"]:
        print(f"  unknown loss upper bound: {row['utc']} pid {row['pid']} terminal={row['terminal']}")
    for row in result["loss"]["terminal_accounting_unverified"]:
        print(f"  no terminal accounting: pid {row['pid']} start_ticks {row['start_ticks']} last seen {row['last_utc']}")
    return 2 if result["parse_errors"] else 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("input", help="sampler JSONL or gzip-compressed JSONL")
    parser.add_argument("--capture-summary", help="CLI capture summary JSON (including its embedded ledger)")
    parser.add_argument("--meta", help="sampler metadata JSON; default sibling sampler.meta.json")
    parser.add_argument("--done", help="sampler completion JSON; default sibling sampler.complete.json")
    parser.add_argument("--output-json", help="also save the full machine-readable analysis")
    parser.add_argument("--checkpoint-boundary", type=int, choices=(21600, 43200, 64800, 86400),
                        help="re-run the controller's checkpoint analysis offline on harvested files")
    args = parser.parse_args()
    if args.checkpoint_boundary:
        return offline_checkpoint(args, parser)
    result = analyze(args)
    if args.output_json:
        output = Path(args.output_json).resolve()
        inputs = [result["artifacts"][key] for key in ("input", "meta", "done", "capture_summary")]
        if any(value and output == Path(value).resolve() for value in inputs):
            parser.error("--output-json must differ from the evidence artifacts")
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print_report(result)
    # Verdicts exit zero for harvest pipelines. Malformed/unreadable input exits two.
    return 2 if result["parse_errors"] else 0


if __name__ == "__main__":
    sys.exit(main())
