#!/usr/bin/env python3
"""Frozen 24-hour Pi soak controller. No deployment or service restart is performed.

`freeze` requires a receipt for an already approved deployment. `run` verifies
that receipt and every artifact again, reserves scheduling, and starts its own
observer/capture. `dry-run` uses local files and supplied snapshots, never Pi I/O.
"""
import argparse
import contextlib
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
import urllib.parse

SCHEMA = 1
DURATION = 86400
CAPTURE_SECONDS = 3600
OVERHEAD_SECONDS = 120
PILOT_SECONDS = 5
SUPERVISOR_ADMISSION_SECONDS = 5400
CAPTURE_START_SECONDS = 7200
CAPTURE_ENVELOPE_SECONDS = CAPTURE_SECONDS + OVERHEAD_SECONDS
CAPTURE_LATEST_END_SECONDS = CAPTURE_START_SECONDS + CAPTURE_ENVELOPE_SECONDS
RESERVE = 20 * 1024**3
HEADROOM = 1024**3
TRIM_MAX_AGE_SECONDS = 3600
PLANNED_CAPTURE_BPS = 4_000_000
SERVICE_PROPERTIES = ["ExecStart", "FragmentPath", "DropInPaths", "Environment", "User", "Group",
                      "WorkingDirectory", "Restart", "RestartUSec", "KillMode", "ControlGroup"]
WORKLOAD = "live_normal_scene_state10s_no_ws"
STATE_DIR = os.environ.get("STATE_DIR", "/var/lib/openevent-studio")
REFUSE_MARKER = os.path.join(STATE_DIR, "changing_scene.REFUSE")
DIRTY_MARKER = os.path.join(STATE_DIR, "changing_scene.DIRTY")
ARTIFACTS = {"studio", "wrapper", "wrapper_python", "cli", "sampler", "analyzer", "controller", "memcap"}
BACKGROUND_DAEMONS = {"systemd", "dbus-daemon", "dbus-broker", "pipewire", "wireplumber",
                      "pulseaudio", "wayfire", "labwc", "Xwayland", "ssh-agent", "sshd",
                      "gnome-keyring-daemon", "gvfsd", "gvfsd-fuse", "xdg-document-portal",
                      "xdg-permission-store", "xdg-desktop-portal", "xdg-desktop-portal-wlr"}


CHECKPOINTS = (21600, 43200, 64800, 86400)


class ProductFailure(RuntimeError):
    """A retained checkpoint proved a product acceptance failure."""


def immutable_json(path, value):
    """Exclusive-create, sync, and retain exact bytes; never replace a verdict."""
    raw = (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + '\n').encode()
    with Path(path).open('xb') as out:
        out.write(raw)
        out.flush()
        os.fsync(out.fileno())
    return raw


def delivery_policy(url, run_id):
    parsed = urllib.parse.urlsplit(url)
    if (parsed.scheme not in ('http', 'https') or not parsed.hostname or parsed.username is not None
            or parsed.password is not None or parsed.query or parsed.fragment
            or parsed.path != '/soak/' + run_id or parsed.port == 0):
        raise Incomplete('checkpoint receiver requires exact HTTP(S) /soak/<run_id> URL without credentials/query/fragment')
    return {'url': url, 'run_id': run_id, 'timeout_s': 2, 'retry_interval_s': 60, 'max_attempts': 3}


class NoDeliveryRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise Incomplete('checkpoint receiver redirect refused')


def post_verdict(request, timeout):
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoDeliveryRedirect())
    return opener.open(request, timeout=timeout)


def stable_input(path, *, optional=False, jsonl=False):
    """Pin a bounded file prefix; concurrent appends are deferred to next cut."""
    path = Path(path)
    try:
        with path.open('rb') as inp:
            before = os.fstat(inp.fileno())
            raw = inp.read(before.st_size)
            inp.seek(0)
            repeated = inp.read(before.st_size)
            after = os.fstat(inp.fileno())
        live = path.stat()
        if (raw != repeated or len(raw) != before.st_size or
                (before.st_dev, before.st_ino) != (after.st_dev, after.st_ino) or
                (before.st_dev, before.st_ino) != (live.st_dev, live.st_ino) or after.st_size < before.st_size):
            raise Incomplete('checkpoint input changed while capturing prefix: ' + str(path))
    except FileNotFoundError:
        if not optional:
            raise
        return None, {'path':str(path), 'present':False, 'bytes':0, 'sha256':None}
    used = raw[:raw.rfind(b'\n')+1] if jsonl else raw
    return used, {'path':str(path), 'present':True, 'bytes':len(raw),
                  'sha256':hashlib.sha256(raw).hexdigest(), 'analyzed_bytes':len(used),
                  'analyzed_sha256':hashlib.sha256(used).hexdigest(), 'deferred_tail_bytes':len(raw)-len(used),
                  'device':before.st_dev, 'inode':before.st_ino}


class Incomplete(RuntimeError):
    """An admission, provenance, scheduling or instrumentation problem, not a product verdict."""


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".%s.tmp" % os.getpid())
    with tmp.open("w", encoding="utf-8", newline="\n") as out:
        json.dump(value, out, indent=2, allow_nan=False)
        out.write("\n")
        out.flush()
        os.fsync(out.fileno())
    os.replace(tmp, path)


def read_json(path):
    with Path(path).open(encoding="utf-8") as inp:
        value = json.load(inp)
    if not isinstance(value, dict):
        raise Incomplete("JSON root must be an object: " + str(path))
    return value


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as inp:
        for block in iter(lambda: inp.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def schedule():
    return [{"id": "cli", "kind": "capture", "at_s": CAPTURE_START_SECONDS, "duration_s": CAPTURE_SECONDS,
             "latest_end_s": CAPTURE_LATEST_END_SECONDS, "lock_wait_s": 5400},
            *[{"id": "yield%d" % hour, "kind": "yield", "at_s": hour * 3600,
               "duration_s": 10, "latest_end_s": hour * 3600 + 120,
               "lock_wait_s": 5400} for hour in (10, 15, 20)]]


def validate_schedule(entries, supervisor_wait_s=SUPERVISOR_ADMISSION_SECONDS):
    try:
        for entry in entries:
            envelope = entry["latest_end_s"] - entry["at_s"]
            minimum = entry["duration_s"] + (PILOT_SECONDS if entry["kind"] == "capture" else 0)
            if not all(isinstance(value, (int, float)) and math.isfinite(value) and value > 0
                       for value in (envelope, minimum, supervisor_wait_s)):
                raise Incomplete("schedule requires finite positive exclusive durations")
            if minimum > envelope or envelope >= supervisor_wait_s:
                raise Incomplete("exclusive phase must include its pilot and remain below supervisor admission budget")
    except (KeyError, TypeError, ValueError) as error:
        raise Incomplete("malformed exclusive schedule") from error


def memory_policy(declared):
    return {"declared_epoch": declared, "rss_budget_bytes": 512 * 1024**2,
            "rss_base_bytes": 512 * 1024**2 - 256_000_000,
            "leak_rule": "retained_growth_net_of_measured_resident_capacity_within_first_quiet_hour_aa_band",
            "acceptance": "observed_memory_stability",
            "warmup_seconds": 3600, "min_steady_seconds": 3600, "peak_factor": 1.4,
            "settle_samples": 1, "block_samples": 10, "min_block_samples": 5, "min_aa_pairs": 5,
            "calibration_seconds": 3600, "freshness_slack_seconds": 5,
            "band_floor_bytes": 2_000_000, "band_sigmas": 3.0, "interval_seconds": 60,
            "require": ["studio_memory", "studio_smaps", "acquisition", "memory_lock", "input_history",
                        "host_pressure", "host_swap", "swap_traffic", "swap_owners"],
            "record_when_present": ["capacity_meters"], "capacity_inventory": ["ring"],
            "memory_locked": True, "psi_full_max_fraction": 0.001, "workloads": [WORKLOAD]}


def refuse_if_marked(marker=None, dirty=None):
    reasons = []
    for path, meaning in ((Path(marker or REFUSE_MARKER), "REFUSE: a diagnostic could not restore the Pi"),
                          (Path(dirty or DIRTY_MARKER), "DIRTY: a diagnostic changed the Pi and never confirmed its restore")):
        if path.exists():
            reasons.append("%s (%s): %s" % (meaning, path, path.read_text(errors="replace").strip()[:500]))
    if reasons:
        raise Incomplete("read, restore and clear before any soak; " + " | ".join(reasons))


def launcher_policy(root, python_executable, python_sha256):
    return {"max_gb": 2, "wait_admission_s": 900, "ulimit_v_kib": 4194304,
            "nice": 19, "io_class": 3, "cpu_affinity": [0, 1, 2],
            "python_executable": str(Path(python_executable).resolve()), "python_sha256": python_sha256,
            "memcap_output": str(Path(root).resolve() / "rerun.memcap")}


def memcap_command(manifest, manifest_path):
    policy = manifest["launcher"]
    return [policy["python_executable"], "-B", manifest["artifacts"]["memcap"]["path"],
            "--max-gb", "2", "--wait-admission", "900", "--out", policy["memcap_output"], "--",
            policy["python_executable"], "-B", manifest["artifacts"]["controller"]["path"],
            "run", "--manifest", str(Path(manifest_path).resolve())]


def validate_resource_snapshot(policy, snapshot):
    expected = {"rlimit_as_bytes": [policy["ulimit_v_kib"] * 1024] * 2,
                "nice": policy["nice"], "io_class": policy["io_class"], "cpu_affinity": policy["cpu_affinity"]}
    if snapshot != expected:
        raise Incomplete("launcher resource limits differ from frozen policy: " + repr(snapshot))


def resource_snapshot(pid=None):
    import resource
    pid = os.getpid() if pid is None else pid
    limits = resource.prlimit(pid, resource.RLIMIT_AS)
    io_text = command_output(["ionice", "-p", str(pid)], env={**os.environ, "LC_ALL": "C"}).strip()
    return {"rlimit_as_bytes": list(limits), "nice": os.getpriority(os.PRIO_PROCESS, pid),
            "io_class": 3 if io_text == "idle" else None, "cpu_affinity": sorted(os.sched_getaffinity(pid))}


def apply_own_resources(policy):
    import resource
    limit = policy["ulimit_v_kib"] * 1024
    resource.setrlimit(resource.RLIMIT_AS, (limit, limit))
    os.setpriority(os.PRIO_PROCESS, 0, policy["nice"])
    os.sched_setaffinity(0, set(policy["cpu_affinity"]))
    command_output(["ionice", "-c", str(policy["io_class"]), "-p", str(os.getpid())])
    snapshot = resource_snapshot()
    validate_resource_snapshot(policy, snapshot)
    return snapshot


def validate_launcher_chain(manifest, manifest_path, current, parent, launcher, receipt):
    policy = manifest["launcher"]
    expected_launch = ["-B", manifest["artifacts"]["controller"]["path"], "launch", "--manifest", str(Path(manifest_path).resolve())]
    if not all((current, parent, launcher)) or current["ppid"] != parent["pid"] or parent["ppid"] != launcher["pid"]:
        raise Incomplete("controller lacks its exact direct memcap/launcher ancestry")
    if parent.get("argv") != memcap_command(manifest, manifest_path) or launcher.get("argv", [])[1:] != expected_launch:
        raise Incomplete("launcher or memcap arguments differ from frozen command")
    for row in (parent, launcher):
        if str(Path(row["exe"]).resolve()) != policy["python_executable"]:
            raise Incomplete("launcher ancestry uses a different Python executable")
    if receipt.get("run_id") != manifest["run_id"] or receipt.get("manifest_sha256") != sha256(manifest_path):
        raise Incomplete("launcher receipt does not match the frozen run")
    for key, actual in (("launcher_identity", launcher), ("memcap_identity", parent)):
        expected = receipt.get(key, {})
        if (expected.get("pid"), expected.get("start_ticks")) != (actual["pid"], actual["start_ticks"]):
            raise Incomplete("launcher ancestor identity changed or PID was reused")
    return {parent["pid"], launcher["pid"]}


def launcher_completion(cap_receipt, memcap_pid, controller_pid, returncode):
    completed = bool(returncode == 0 and cap_receipt.get("memcap_pid") == memcap_pid
                     and cap_receipt.get("child_pid") == controller_pid and controller_pid is not None
                     and cap_receipt.get("child_returncode") == 0 and cap_receipt.get("limit_gib") == 2
                     and cap_receipt.get("status") == "exited" and not cap_receipt.get("first_trigger")
                     and cap_receipt.get("survivors") == [] and cap_receipt.get("signals_sent") == []
                     and cap_receipt.get("unobservable_pids") == [] and cap_receipt.get("kill_errors") == []
                     and cap_receipt.get("over_ceiling_unenforced") is False
                     and cap_receipt.get("breach_observed") is False)
    return {"completed": completed, "status": "complete_pending_analysis" if completed else "incomplete",
            "reason": "matching protected controller subtree exited" if completed else "launcher/memcap evidence incomplete or policy breached"}


def validate_manifest(value, now=None):
    try:
        assert value["schema_version"] == SCHEMA
        assert re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,79}", value["run_id"])
        assert value["deployment_approved"] is True
        assert value["duration_seconds"] == DURATION
        assert value["checkpoint_delivery"] == delivery_policy(value["checkpoint_delivery"]["url"], value["run_id"])
        assert value["admission"] == {"same_workload_seconds": 180, "min_process_age_s": 180}
        assert isinstance(value["studio_run_id"], str) and value["studio_run_id"]
        assert isinstance(value["studio_service_id"], str) and value["studio_service_id"]
        assert value["schedule"] == schedule()
        validate_schedule(value["schedule"])
        declared = value["declared_epoch"]
        assert isinstance(declared, (int, float)) and math.isfinite(declared)
        assert now is None or declared <= now
        assert value["memory_policy"] == memory_policy(declared)
        policy = value["launcher"]
        assert Path(policy["python_executable"]).is_absolute()
        assert re.fullmatch(r"[0-9a-f]{64}", policy["python_sha256"])
        assert policy == launcher_policy(Path(value["artifacts"]["controller"]["path"]).parent,
                                         policy["python_executable"], policy["python_sha256"])
        assert value["workload"] == {"id": WORKLOAD, "scene": "live camera, normal unchanged scene",
                                      "request_path": "/api/v1/state", "request_interval_s": 10,
                                      "websocket_clients": 0, "browser_clients": 0,
                                      "unscheduled_jobs_allowed": False}
        assert set(value["artifacts"]) == ARTIFACTS
        for name, artifact in value["artifacts"].items():
            assert Path(artifact["path"]).is_absolute(), name
            assert re.fullmatch(r"[0-9a-f]{64}", artifact["sha256"]), name
        assert value["provenance"]["executable_sha256"] == value["artifacts"]["cli"]["sha256"]
        assert value["provenance"]["studio_sha256"] == value["artifacts"]["studio"]["sha256"]
        assert re.fullmatch(r"[0-9a-f]{7,40}", value["provenance"]["source_commit"])
        assert value["service"]["name"] == "studio"
        assert isinstance(value["service"]["effective_config"], dict)
        assert value["service"]["effective_config"]["show"]
        assert value["service"]["effective_config"]["cat"]
        assert value["locks"] == {"owner": "/tmp/pi_soak_owner.lock", "camera": "/tmp/genx_camera.lock",
                                  "timing": "/tmp/pi_timing.lock", "wait_s": 5400}
        assert value["observer"] == {"interval_s": 60, "transition_interval_s": 1,
                                      "base_url": "http://127.0.0.1:8070"}
        assert Path(value["lifecycle_log"]).is_absolute()
        receipt = value["deployment_receipt"]
        assert Path(receipt["path"]).is_absolute()
        assert re.fullmatch(r"[0-9a-f]{64}", receipt["sha256"])
    except (AssertionError, KeyError, TypeError, ValueError) as error:
        raise Incomplete("missing, malformed, or changed frozen manifest: " + str(error)) from error
    return value


def verify_files(manifest):
    checked = {}
    for name, artifact in manifest["artifacts"].items():
        try:
            actual = sha256(artifact["path"])
        except OSError as error:
            raise Incomplete("missing frozen artifact %s: %s" % (name, error)) from error
        if actual != artifact["sha256"]:
            raise Incomplete("artifact mutation or wrong deployment: " + name)
        checked[name] = actual
    receipt = manifest["deployment_receipt"]
    if sha256(receipt["path"]) != receipt["sha256"]:
        raise Incomplete("approved-deployment receipt changed")
    approved = read_json(receipt["path"])
    if approved.get("deployment_approved") is not True:
        raise Incomplete("deployment receipt does not approve the existing deployment")
    for name in ("studio", "wrapper", "wrapper_python", "cli", "memcap"):
        if approved.get("artifacts", {}).get(name) != manifest["artifacts"][name]:
            raise Incomplete("manifest differs from approved deployment: " + name)
    if approved.get("source_commit") != manifest["provenance"]["source_commit"]:
        raise Incomplete("source commit differs from approved deployment")
    for key in ("studio_run_id", "studio_service_id"):
        if approved.get(key) != manifest[key]:
            raise Incomplete("source Studio identity differs from approved deployment: " + key)
    if sha256(manifest["launcher"]["python_executable"]) != manifest["launcher"]["python_sha256"]:
        raise Incomplete("frozen launcher Python executable changed")
    return checked


def command_output(command, env=None):
    result = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=20, env=env)
    if result.returncode:
        raise Incomplete("read-only command failed: %r: %s" % (command, result.stderr.strip()))
    return result.stdout


def service_config():
    return {"show": command_output(["systemctl", "show", "studio", *["--property=" + x for x in SERVICE_PROPERTIES]]),
            "cat": command_output(["systemctl", "cat", "studio"])}


def process(pid):
    root = Path("/proc") / str(pid)
    try:
        text = (root / "stat").read_text()
        parts = text[text.rfind(")") + 2:].split()
        argv = (root / "cmdline").read_bytes().rstrip(b"\0").split(b"\0")
        argv = [item.decode(errors="replace") for item in argv]
        return {"pid": pid, "ppid": int(parts[1]), "start_ticks": int(parts[19]),
                "uid": root.stat().st_uid,
                "exe": os.readlink(root / "exe"),
                "argv": argv, "cmdline": " ".join(argv)}
    except (OSError, ValueError, IndexError):
        return None


def descendants_of(pid, ancestor):
    seen = set()
    while pid > 1 and pid not in seen:
        if pid == ancestor:
            return True
        seen.add(pid)
        info = process(pid)
        if info is None:
            return False
        pid = info["ppid"]
    return False


def lock_rows(paths):
    identities = {}
    for name, path in paths.items():
        stat = Path(path).stat()
        identities[(os.major(stat.st_dev), os.minor(stat.st_dev), stat.st_ino)] = name
    result = []
    for line in Path("/proc/locks").read_text().splitlines():
        fields = line.split()
        waiting = len(fields) > 1 and fields[1] == "->"
        if waiting:
            fields.pop(1)
        if len(fields) < 6:
            continue
        try:
            dev = fields[5].split(":")
            identity = (int(dev[0], 16), int(dev[1], 16), int(dev[2]))
            if identity not in identities:
                continue
            pid = int(fields[4])
        except (ValueError, IndexError):
            continue
        result.append({"lock": identities[identity], "pid": pid, "waiting": waiting,
                       "process": process(pid), "raw": line})
    return result


def authorized_snapshot(snapshot, active_worker=None):
    """Fail closed on both holders and queued jobs outside the frozen ownership set."""
    service = snapshot["service_pid"]
    for row in snapshot["locks"]:
        pid = row["pid"]
        ancestors = row.get("ancestors", [])
        own = active_worker is not None and (pid == active_worker or active_worker in ancestors)
        studio = pid == service or service in ancestors
        if not row.get("process") or pid <= 0 or not (own or studio):
            raise Incomplete("unexpected %s %s PID %s: %s" %
                             (row["lock"], "waiter" if row.get("waiting") else "holder", pid, row))


def primary_window(manifest, started_elapsed, ended_elapsed=None):
    event = manifest["schedule"][0]
    if started_elapsed < event["at_s"] or started_elapsed + CAPTURE_SECONDS > event["latest_end_s"]:
        raise Incomplete("primary CLI cannot fit its full %d seconds in frozen capture envelope" % CAPTURE_SECONDS)
    if ended_elapsed is not None and (ended_elapsed > event["latest_end_s"] or ended_elapsed < started_elapsed):
        raise Incomplete("primary CLI acquisition ended outside frozen capture envelope")


def process_age_seconds(start_ticks, uptime_s, hertz):
    age = uptime_s - start_ticks / hertz
    if not math.isfinite(age) or age < 0:
        raise Incomplete("invalid kernel-attested process age")
    return age


def recovery_observation(previous, current, before_yield):
    """Per-process clocks stay inside their own process; proof is observed progress."""
    if not previous or not current or not before_yield:
        return False
    identity = lambda row: (row["launch_id"], row["camera_generation"])
    return (identity(current) == identity(previous) and identity(current) != identity(before_yield)
            and current["camera_packets"] > previous["camera_packets"]
            and current["camera_events"] > previous["camera_events"]
            and current["last_packet_mono_us"] > previous["last_packet_mono_us"]
            and current["camera_last_event_mono_us"] > previous["camera_last_event_mono_us"])


def recovery_bounds(release, observed_mono, last_not_ready_mono=None):
    lower = max(0, last_not_ready_mono - release["camera_unlock_after_monotonic_s"]) if last_not_ready_mono is not None else 0
    upper = max(0, observed_mono - release["camera_unlock_before_monotonic_s"])
    return {"recovery_lower_bound_s": lower, "recovery_upper_bound_s": upper,
            "last_explicit_not_ready_monotonic_s": last_not_ready_mono,
            "verdict": "pass" if upper <= 30 else ("fail" if lower > 30 else "unverified")}


def unscheduled_processes(rows, own_uid, authorized_pids, baseline=None):
    changes = []
    for row in rows:
        if row["pid"] in authorized_pids:
            continue
        command = row["cmdline"].lower()
        experiment = bool(re.search(r"(?:^|[ /])(cargo|rustc|event_vision_sdk|event-vision-sdk-studio|perf|stress-ng)(?:[ ]|$)", command)
                          or ("python" in command and re.search(r"(?:capture|bench|campaign|profile|timing|ledger|soak)[^ /]*\.py", command)))
        key = (row["pid"], row["start_ticks"])
        daemon = row.get("exe", "").startswith(("/usr/", "/bin/", "/sbin/", "/lib/")) and Path(row.get("exe", "")).name in BACKGROUND_DAEMONS
        # Existing user experiments are rejected at admission. Only these known
        # system daemons receive baseline identities; a new daemon PID also
        # invalidates the frozen exposure, rather than widening the allow set.
        external_user_job = row["uid"] == own_uid and (not daemon or (baseline is not None and key not in baseline))
        if experiment or external_user_job:
            changes.append(row)
    return changes


def authorized_inventory(rows, controller_pid, service_pid, launcher_pids, descendant=None):
    descendant = descendant or descendants_of
    roots = {controller_pid} | (set(service_pid) if isinstance(service_pid, (set, frozenset, list, tuple)) else {service_pid})
    parents = {row["pid"]: row["ppid"] for row in rows if "ppid" in row}

    def within(pid):
        seen = set()
        while pid > 1 and pid not in seen:
            if pid in roots:
                return True
            seen.add(pid)
            if pid not in parents:
                return any(descendant(pid, root) for root in roots)
            pid = parents[pid]
        return False
    return set(launcher_pids) | {row["pid"] for row in rows if within(row["pid"])}


def service_identity(info):
    return None if not info else {k: info.get(k) for k in ("exe", "argv", "uid", "ppid")}


def explicit_unlock(root, manifest, job, receipt):
    """Release inherited OFDs in reverse acquisition order and bracket the unlock."""
    import fcntl
    found, release = {}, {"run_id": manifest["run_id"], "job": job, "locks": []}
    identities = {}
    for name in ("camera", "timing"):
        stat = Path(manifest["locks"][name]).stat()
        identities[(stat.st_dev, stat.st_ino)] = name
    for item in Path("/proc/self/fd").iterdir():
        try:
            fd = int(item.name)
            stat = os.fstat(fd)
            name = identities.get((stat.st_dev, stat.st_ino))
            if name and "FLOCK" in (Path("/proc/self/fdinfo") / item.name).read_text():
                found.setdefault(name, fd)
        except (OSError, ValueError):
            continue
    if set(found) != {"camera", "timing"}:
        raise Incomplete("cannot attest both inherited FLOCK descriptors before release")
    for name in ("timing", "camera"):
        before_epoch, before_mono = time.time(), time.monotonic()
        fcntl.flock(found[name], fcntl.LOCK_UN)
        after_mono, after_epoch = time.monotonic(), time.time()
        release["locks"].append({"lock": name, "fd": found[name], "before_epoch": before_epoch,
                                 "after_epoch": after_epoch, "before_monotonic_s": before_mono,
                                 "after_monotonic_s": after_mono})
        if name == "camera":
            release.update(camera_unlock_before_monotonic_s=before_mono, camera_unlock_after_monotonic_s=after_mono,
                           camera_unlock_before_epoch=before_epoch, camera_unlock_after_epoch=after_epoch)
    atomic_json(Path(root) / ("rerun.%s.release.json" % job), release)
    receipt.event("actual_lock_release", release=release)
    return release


def parse_report(text):
    decoder, fields, records = json.JSONDecoder(), {}, []
    for line in text.splitlines():
        row, pos = {}, 0
        while pos < len(line):
            match = re.search(r"(?:^|\s)([A-Za-z_][A-Za-z_0-9]*)=", line[pos:])
            if not match:
                break
            start = pos + match.end()
            try:
                value, used = decoder.raw_decode(line[start:])
            except ValueError:
                pos = start
                continue
            row[match.group(1)] = value
            pos = start + used
        if row:
            records.append(row)
            for key, value in row.items():
                fields.setdefault(key, value)
    fields["report_rows"] = records
    return fields


def disk_projection(bps, free):
    if not isinstance(bps, (int, float)) or not math.isfinite(bps) or bps <= 0:
        return {"admitted": False, "reason": "no finite positive pilot byte rate"}
    projected = math.ceil(bps * CAPTURE_SECONDS + 4096)
    return {"admitted": free - projected - HEADROOM >= RESERVE, "free_bytes": free,
            "projected_raw_bytes": projected, "projected_bytes_per_second": bps,
            "reserve_bytes": RESERVE, "additional_headroom_bytes": HEADROOM,
            "pilot_seconds": PILOT_SECONDS, "margin": 1.5}


def capture_disk_plan(free):
    plan = disk_projection(PLANNED_CAPTURE_BPS, free)
    if not plan["admitted"]:
        raise Incomplete("hour-2 capture would fail disk admission: %d bytes free, %d required at a planned %d B/s"
                         % (free, plan["projected_raw_bytes"] + HEADROOM + RESERVE, PLANNED_CAPTURE_BPS))
    return plan


def trim_receipt(path, root, now=None, stat_path=None):
    path, root = Path(path), Path(root)
    text = path.read_text()
    match = re.fullmatch(r"(/\S*): .*\((\d+) bytes\) trimmed(?: on \S+)?\s*", text)
    if not match:
        raise Incomplete("trim receipt is not fstrim -v output")
    mount, trimmed = match.group(1), int(match.group(2))
    age = (time.time() if now is None else now) - path.stat().st_mtime
    if not 0 <= age <= TRIM_MAX_AGE_SECONDS:
        raise Incomplete("capture filesystem trim is %.0f s old; at most %d s" % (age, TRIM_MAX_AGE_SECONDS))
    dev = os.stat(root).st_dev
    if os.stat(mount).st_dev != dev:
        raise Incomplete("trim receipt covers %s, not the capture filesystem" % mount)
    stat_path = Path(stat_path or "/sys/dev/block/%d:%d/stat" % (os.major(dev), os.minor(dev)))
    try:
        discarded = int(stat_path.read_text().split()[13]) * 512
    except (OSError, ValueError, IndexError) as error:
        raise Incomplete("kernel discard counter unreadable at %s: %s" % (stat_path, error)) from error
    if discarded < trimmed:
        raise Incomplete("kernel discard counter %d below the receipt's %d trimmed bytes" % (discarded, trimmed))
    return {"mount": mount, "trimmed_bytes": trimmed, "receipt_age_s": age,
            "discarded_bytes_since_boot": discarded, "receipt_sha256": sha256(path)}


TRIM_COMMAND = ("sudo", "-n", "fstrim", "-v")


def mount_point(path):
    path = Path(path).resolve()
    while not os.path.ismount(path):
        path = path.parent
    return path


def pre_capture_trim(root, receipt_path, command=TRIM_COMMAND, stat_path=None):
    receipt_path = Path(receipt_path)
    with receipt_path.open("wb") as out:
        try:
            done = subprocess.run([*command, str(mount_point(root))], stdin=subprocess.DEVNULL, stdout=out,
                                  stderr=subprocess.PIPE, timeout=120)
        except (OSError, subprocess.TimeoutExpired) as error:
            raise Incomplete("pre-capture trim did not run: %s" % error) from error
    if done.returncode:
        raise Incomplete("pre-capture trim failed (%d): %s" % (done.returncode, done.stderr.decode(errors="replace").strip()))
    return trim_receipt(receipt_path, root, stat_path=stat_path)


class Receipt:
    def __init__(self, root, run_id):
        self.root, self.run_id = Path(root), run_id
        self.root.mkdir(parents=True, exist_ok=True)

    def event(self, kind, **fields):
        row = {"schema_version": SCHEMA, "run_id": self.run_id, "type": kind,
               "epoch": time.time(), "monotonic_s": time.monotonic(), **fields}
        with (self.root / "rerun.events.jsonl").open("a", encoding="utf-8") as out:
            out.write(json.dumps(row, allow_nan=False) + "\n")
            out.flush()
            os.fsync(out.fileno())
        return row


def freeze(args):
    """Only read the existing deployment; never infer expected product hashes from it."""
    refuse_if_marked()
    root = Path(args.output).resolve().parent
    approval_path = Path(args.approval_receipt).resolve()
    approved = read_json(approval_path)
    if approved.get("deployment_approved") is not True:
        raise Incomplete("an externally approved deployment receipt is required")
    artifacts = {}
    for name in ("studio", "wrapper", "wrapper_python", "cli", "memcap"):
        try:
            artifacts[name] = approved["artifacts"][name]
            assert Path(artifacts[name]["path"]).is_absolute()
            assert re.fullmatch(r"[0-9a-f]{64}", artifacts[name]["sha256"])
        except (KeyError, AssertionError, TypeError) as error:
            raise Incomplete("approved receipt missing exact expected hash/path: " + name) from error
    for name, filename in (("sampler", "sample_soak.py"), ("analyzer", "analyze_soak.py"), ("controller", "rerun_soak.py")):
        path = root / filename
        artifacts[name] = {"path": str(path), "sha256": sha256(path)}
    storage = trim_receipt(args.trim_receipt, root)
    disk_plan = capture_disk_plan(shutil.disk_usage(root).free)
    declared = time.time()
    value = {"schema_version": SCHEMA, "run_id": args.run_id, "declared_epoch": declared,
             "capture_storage": storage, "capture_disk_plan": disk_plan,
             "deployment_approved": True, "deployment_receipt": {"path": str(approval_path), "sha256": sha256(approval_path)},
             "duration_seconds": DURATION, "schedule": schedule(), "artifacts": artifacts,
             "checkpoint_delivery": delivery_policy(args.checkpoint_url, args.run_id),
             "launcher": launcher_policy(root, sys.executable, sha256(sys.executable)),
             "admission": {"same_workload_seconds": 180, "min_process_age_s": 180},
             "studio_run_id": approved.get("studio_run_id"), "studio_service_id": approved.get("studio_service_id"),
             "memory_policy": memory_policy(declared),
             "provenance": {"executable_sha256": artifacts["cli"]["sha256"],
                            "studio_sha256": artifacts["studio"]["sha256"], "source_commit": approved.get("source_commit")},
             "workload": {"id": WORKLOAD, "scene": "live camera, normal unchanged scene",
                          "request_path": "/api/v1/state", "request_interval_s": 10,
                          "websocket_clients": 0, "browser_clients": 0, "unscheduled_jobs_allowed": False},
             "locks": {"owner": "/tmp/pi_soak_owner.lock", "camera": "/tmp/genx_camera.lock",
                       "timing": "/tmp/pi_timing.lock", "wait_s": 5400},
             "service": {"name": "studio", "effective_config": service_config()},
             "observer": {"interval_s": 60, "transition_interval_s": 1, "base_url": "http://127.0.0.1:8070"},
             "lifecycle_log": approved.get("lifecycle_log", os.path.join(os.environ.get("STUDIO_DIR", os.path.expanduser("~/.local/share/openevent-studio")), "studio_lifecycle.jsonl")),
             "deviations": ["Fixed 512 MiB budget on resident plus swapped memory; the straight-line slope is replaced by the retained-memory rule of MEMORY_RULE.md.",
                            "Capture phase has a predeclared 120s handoff/pilot/exit allowance; uninterrupted Studio resumes at 3h+120s; the 3720s envelope stays below the 5400s supervisor admission.",
                            "Live normal scene; only HTTP state requests every10s; no browser or WebSocket display client.",
                            "5s default-lossless bench under both locks always supplies rate pilot; 1.5 multiplier is projection, not worst-case proof.",
                            "Freeze requires the disk to admit the hour-2 capture at a planned 4 MB/s (above the 3.35 MB/s pilot projection of 10-25); the hour-2 pilot check still binds."]}
    validate_manifest(value, time.time())
    verify_files(value)
    if Path(args.output).exists():
        raise Incomplete("refusing to replace a previously frozen manifest")
    atomic_json(args.output, value)
    print(json.dumps({"manifest": str(Path(args.output).resolve()), "sha256": sha256(args.output), "run_id": args.run_id}))


def launch(args):
    refuse_if_marked()
    path = Path(args.manifest).resolve()
    m = validate_manifest(read_json(path), time.time())
    verify_files(m)
    if Path(__file__).resolve() != Path(m["artifacts"]["controller"]["path"]).resolve():
        raise Incomplete("launcher is not the frozen controller artifact")
    root, own_identity = path.parent, process(os.getpid())
    expected_argv = ["-B", m["artifacts"]["controller"]["path"], "launch", "--manifest", str(path)]
    if not own_identity or own_identity.get("argv", [])[1:] != expected_argv:
        raise Incomplete("invoke frozen launch with absolute controller and manifest paths")
    for name in ("rerun.meta.json", "sampler.meta.json", "rerun.launcher.json", "rerun.launcher.complete.json"):
        if (root / name).exists():
            raise Incomplete("fresh launcher directory required: " + name)
    if Path(m["launcher"]["memcap_output"]).exists():
        raise Incomplete("fresh memcap output directory required")
    descriptor = os.open(root / "rerun.launcher.json", os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    os.close(descriptor)
    receipt = {"schema_version": SCHEMA, "run_id": m["run_id"], "manifest_sha256": sha256(path),
               "launcher_identity": own_identity, "policy": m["launcher"], "started_epoch": time.time(),
               "memcap_command": memcap_command(m, path), "memcap_identity": None}
    atomic_json(root / "rerun.launcher.json", receipt)
    child, error_text, returncode = None, None, None
    try:
        receipt["resources"] = apply_own_resources(m["launcher"])
        atomic_json(root / "rerun.launcher.json", receipt)
        child = subprocess.Popen(receipt["memcap_command"], stdin=subprocess.DEVNULL)
        receipt["memcap_identity"] = process(child.pid)
        atomic_json(root / "rerun.launcher.json", receipt)
        returncode = child.wait()
    except (Incomplete, OSError, InterruptedError) as error:
        error_text = str(error)
    finally:
        if child and child.poll() is None:
            actual, expected = process(child.pid), receipt.get("memcap_identity")
            if actual and expected and actual["start_ticks"] == expected["start_ticks"]:
                child.terminate()
                try:
                    returncode = child.wait(timeout=35)
                except subprocess.TimeoutExpired:
                    error_text = (error_text or "") + "; own memcap did not exit within35s"
        cap_receipt, cap_path, controller_pid = {}, None, None
        if child:
            for candidate in Path(m["launcher"]["memcap_output"]).glob("*.json"):
                try:
                    candidate_receipt = read_json(candidate)
                except (OSError, ValueError, Incomplete) as error:
                    error_text = "unreadable memcap terminal receipt: " + str(error)
                    continue
                if candidate_receipt.get("memcap_pid") == child.pid:
                    if cap_path is not None:
                        error_text = "multiple matching memcap terminal receipts"
                        cap_receipt = {}
                        break
                    cap_path, cap_receipt = str(candidate), candidate_receipt
        attestation = root / "rerun.launcher.attestation.json"
        if attestation.exists():
            try:
                attested = read_json(attestation)
            except (OSError, ValueError, Incomplete) as error:
                attested = {}
                error_text = "unreadable controller launcher attestation: " + str(error)
            if attested.get("run_id") == m["run_id"] and attested.get("manifest_sha256") == receipt["manifest_sha256"]:
                controller_pid = attested.get("controller_identity", {}).get("pid")
        result = launcher_completion(cap_receipt, child.pid if child else None, controller_pid, returncode)
        if error_text:
            result.update(completed=False, status="incomplete", reason=error_text)
        result.update(schema_version=SCHEMA, run_id=m["run_id"], manifest_sha256=receipt["manifest_sha256"],
                      finished_epoch=time.time(), memcap_returncode=returncode, memcap_receipt=cap_receipt,
                      memcap_receipt_path=cap_path, memcap_receipt_sha256=sha256(cap_path) if cap_path else None,
                      launcher_identity=own_identity, controller_pid=controller_pid)
        atomic_json(root / "rerun.launcher.complete.json", result)
    return 0 if result["completed"] else 2


class Controller:
    def __init__(self, manifest_path):
        self.path = Path(manifest_path).resolve()
        self.m = validate_manifest(read_json(self.path), time.time())
        self.manifest_sha = sha256(self.path)
        self.root = self.path.parent
        self.receipt = Receipt(self.root, self.m["run_id"])
        self.worker = self.observer = None
        self.worker_identity = self.observer_identity = None
        self.service_pid = None
        self.service_identity = None
        self.service_roots = set()
        self.service_id = self.m["studio_service_id"]
        self.started_mono = None
        self.next_attest = self.next_display = 0
        self.failures = []
        self.lifecycle_offset = None
        self.lifecycle_inode = None
        self.process_baseline = None
        self.process_last = None
        self.last_ready = None
        self.unverified = []
        self.last_probe = None
        self.launcher_pids = set()
        self.launcher_context = None
        self.checkpoint_attempted = set()
        self.checkpoint_results = []
        self.delivery_queue = []

    def deliver(self, path):
        raw = Path(path).read_bytes()
        item = {'path':str(path), 'raw':raw, 'attempts':0, 'next_mono':time.monotonic()}
        self.delivery_queue.append(item)
        self.retry_deliveries()

    def retry_deliveries(self):
        policy = self.m['checkpoint_delivery']
        for item in list(self.delivery_queue):
            if item['attempts'] >= policy['max_attempts'] or time.monotonic() < item['next_mono']:
                continue
            item['attempts'] += 1
            raw = item['raw']
            payload = {'run_id':self.m['run_id'], 'name':Path(item['path']).name,
                       'sha256':hashlib.sha256(raw).hexdigest(), 'bytes':len(raw),
                       'content':raw.decode('utf-8')}
            receipt = {'schema_version':1, 'run_id':self.m['run_id'], 'name':payload['name'],
                       'sha256':payload['sha256'], 'attempt':item['attempts'],
                       'epoch':time.time(), 'monotonic_s':time.monotonic(), 'product_failure':False}
            try:
                request = urllib.request.Request(policy['url'], data=json.dumps(payload).encode(),
                                                 headers={'Content-Type':'application/json'}, method='POST')
                # Disable ambient proxies and redirects: only the declared URL
                # may receive a verdict, and a redirect is infrastructure failure.
                with post_verdict(request, timeout=policy['timeout_s']) as response:
                    ack_raw = response.read(4097)
                    if response.geturl() != policy['url']:
                        raise Incomplete('checkpoint delivery redirected away from declared URL')
                if len(ack_raw) > 4096:
                    raise Incomplete('checkpoint delivery acknowledgement too large')
                ack = json.loads(ack_raw)
                if any(ack.get(k) != payload[k] for k in ('run_id','name','sha256','bytes')):
                    raise Incomplete('checkpoint delivery acknowledgement identity/hash mismatch')
                receipt.update(status='delivered', acknowledgement=ack)
                self.delivery_queue.remove(item)
            except (OSError, ValueError, Incomplete) as error:
                receipt.update(status='incomplete', error=str(error), infrastructure=True)
                item['next_mono'] = time.monotonic() + policy['retry_interval_s']
            immutable_json(self.root / ('rerun.delivery.%s.%d.json' % (payload['name'], item['attempts'])), receipt)

    def undelivered(self):
        return [item['path'] for item in self.delivery_queue]

    def flush_deliveries(self):
        while any(item['attempts'] < self.m['checkpoint_delivery']['max_attempts'] for item in self.delivery_queue):
            self.retry_deliveries()
            if any(item['attempts'] < self.m['checkpoint_delivery']['max_attempts'] for item in self.delivery_queue):
                time.sleep(1)

    def checkpoint(self, boundary, final=False):
        observed = time.monotonic() - self.started_mono
        value = {'schema_version':1, 'run_id':self.m['run_id'], 'boundary_s':boundary,
                 'observed_elapsed_s':observed, 'observed_monotonic_s':time.monotonic(),
                 'observed_epoch':time.time(), 'manifest_sha256':self.manifest_sha,
                 'source':self.m['provenance'], 'artifacts':self.m['artifacts'],
                 'scope':'data_through_checkpoint', 'full_24h_acceptance':False, 'inputs':{}}
        try:
            self.attest()
            import importlib.util
            path = self.m['artifacts']['analyzer']['path']
            if sha256(path) != self.m['artifacts']['analyzer']['sha256']:
                raise Incomplete('checkpoint analyzer artifact changed')
            module_spec = importlib.util.spec_from_file_location('soak_checkpoint_analyzer', path)
            analyzer = importlib.util.module_from_spec(module_spec)
            module_spec.loader.exec_module(analyzer)
            inputs = {}
            for name, relative, optional, jsonl in (
                    ('samples','soak.jsonl',False,True), ('meta','sampler.meta.json',False,False),
                    ('done','sampler.complete.json',True,False), ('capture','capture/capture.summary.json',True,False)):
                raw, seal = stable_input(self.root/relative, optional=optional, jsonl=jsonl)
                value['inputs'][name] = seal
                inputs[name] = raw if jsonl else json.loads(raw) if raw is not None else None
            if inputs['meta'].get('run_id') != self.m['run_id'] or inputs['meta'].get('provenance') != self.m['provenance']:
                raise Incomplete('checkpoint metadata run/source identity mismatch')
            result = analyzer.analyze_prefix(inputs['samples'], inputs['meta'], inputs['done'], inputs['capture'],
                                             boundary_s=boundary, observed_elapsed_s=observed)
            if final and value['inputs']['samples'].get('deferred_tail_bytes'):
                result.update(verdict='INCOMPLETE', full_24h_acceptance=False)
                result.setdefault('infrastructure_reasons', []).append('final sampler JSONL has an unfinished record')
            value.update(verdict=result['verdict'], full_24h_acceptance=result['full_24h_acceptance'], analysis=result)
            if self.failures:
                value.update(verdict='FAIL', full_24h_acceptance=False, controller_product_failures=self.failures)
            elif self.unverified:
                value.update(verdict='INCOMPLETE', full_24h_acceptance=False, controller_unverified_checks=self.unverified)
        except (OSError, ValueError, KeyError, TypeError, Incomplete) as error:
            value.update(verdict='FAIL' if self.failures else 'INCOMPLETE', infrastructure_reasons=[str(error)])
        path = self.root / ('rerun.checkpoint.%05d.json' % boundary)
        immutable_json(path, value)
        self.checkpoint_results.append(value)
        self.deliver(path)
        if value['verdict'] == 'FAIL':
            self.failures.append({'check':'checkpoint', 'boundary_s':boundary, 'path':str(path),
                                  'failed_rules':[p for p in value.get('analysis',{}).get('promises',[]) if p['verdict']=='FAIL']})
            raise ProductFailure('checkpoint %ss failed; immutable verdict %s' % (boundary, path.name))

    def checkpoints_due(self):
        if self.started_mono is None:
            return
        self.retry_deliveries()
        for boundary in CHECKPOINTS[:-1]:
            if boundary not in self.checkpoint_attempted and time.monotonic() - self.started_mono >= boundary:
                self.checkpoint_attempted.add(boundary)
                self.checkpoint(boundary)

    def attest_launcher(self, full=False):
        receipt_path = self.root / "rerun.launcher.json"
        deadline = time.monotonic() + 5
        while True:
            receipt = read_json(receipt_path)
            if receipt.get("memcap_identity"):
                break
            if time.monotonic() >= deadline:
                raise Incomplete("launcher did not publish its direct memcap identity")
            time.sleep(0.05)
        current = process(os.getpid())
        parent = process(current["ppid"]) if current else None
        launcher = process(parent["ppid"]) if parent else None
        allowed = validate_launcher_chain(self.m, self.path, current, parent, launcher, receipt)
        resources = {}
        for name, row in (("controller", current), ("memcap", parent), ("launcher", launcher)):
            resources[name] = resource_snapshot(row["pid"])
            validate_resource_snapshot(self.m["launcher"], resources[name])
            after = process(row["pid"])
            if not after or after["start_ticks"] != row["start_ticks"]:
                raise Incomplete("launcher identity changed during resource attestation")
            if full and sha256("/proc/%s/exe" % row["pid"]) != self.m["launcher"]["python_sha256"]:
                raise Incomplete("running launcher Python differs from frozen runtime hash")
        context = {"schema_version": SCHEMA, "run_id": self.m["run_id"], "manifest_sha256": self.manifest_sha,
                   "controller_identity": current, "memcap_identity": parent, "launcher_identity": launcher,
                   "authorized_ancestor_pids": sorted(allowed), "resources": resources, "epoch": time.time()}
        self.launcher_pids, self.launcher_context = allowed, context
        if full:
            atomic_json(self.root / "rerun.launcher.attestation.json", context)
            self.receipt.event("launcher_attestation", context=context)
        return context

    def attest(self, supplied_config=None):
        if sha256(self.path) != self.manifest_sha:
            raise Incomplete("frozen manifest mutated after controller start")
        hashes = verify_files(self.m)
        config = service_config() if supplied_config is None else supplied_config
        if config != self.m["service"]["effective_config"]:
            raise Incomplete("effective Studio service configuration changed")
        if self.launcher_context is not None:
            self.attest_launcher(full=True)
        self.receipt.event("attestation", hashes=hashes, manifest_sha256=self.manifest_sha,
                           effective_config_sha256=hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest())

    def inspect(self, snapshot):
        if self.service_pid is None:
            self.service_pid = snapshot["service_pid"]
            self.service_identity = service_identity(process(self.service_pid))
            self.service_roots = {self.service_pid}
        if snapshot["service_pid"] != self.service_pid:
            self.rebind_service(snapshot["service_pid"])
        authorized_snapshot(snapshot, self.worker.pid if self.worker else None)

    def rebind_service(self, pid):
        current = service_identity(process(pid))
        reasons = []
        if self.service_identity is None or current is None or None in self.service_identity.values() or None in current.values():
            reasons.append("wrapper identity unreadable")
        elif current != self.service_identity:
            reasons.append("wrapper executable, arguments, uid or parent differ")
        try:
            hashes = verify_files(self.m)
            if service_config() != self.m["service"]["effective_config"]:
                reasons.append("effective unit configuration differs")
            invocation = command_output(["systemctl", "show", "studio", "--value", "--property=InvocationID"]).strip()
            if not re.fullmatch(r"[0-9a-f]{32}", invocation):
                reasons.append("unit invocation id unreadable")
        except (Incomplete, OSError, RuntimeError, subprocess.SubprocessError) as error:
            reasons.append(str(error))
        if reasons:
            raise Incomplete("managed wrapper PID changed to a process that is not the frozen Studio service: " + "; ".join(reasons))
        self.receipt.event("service_rebind", previous_pid=self.service_pid, pid=pid, previous_service_id=self.service_id,
                           service_id=invocation, identity=current, hashes=hashes,
                           judged_by="analyzer restart promise; the controller only recognises the service")
        self.service_roots.add(pid)
        self.service_pid, self.service_id = pid, invocation

    def snapshot(self):
        pid = int(command_output(["systemctl", "show", "studio", "--value", "--property=MainPID"]).strip())
        if pid <= 1 or process(pid) is None:
            raise Incomplete("managed Studio wrapper is unavailable")
        rows = lock_rows({key: self.m["locks"][key] for key in ("camera", "timing")})
        for row in rows:
            ancestors, current = [], row.get("process")
            while current and current["ppid"] > 1 and current["ppid"] not in ancestors:
                ancestors.append(current["ppid"])
                current = process(current["ppid"])
            row["ancestors"] = ancestors
        return {"service_pid": pid, "locks": rows}

    def lifecycle(self):
        path = Path(self.m["lifecycle_log"])
        stat = path.stat()
        identity = (stat.st_dev, stat.st_ino)
        if self.lifecycle_offset is None:
            self.lifecycle_inode = identity
            self.lifecycle_offset = stat.st_size
            self.receipt.event("lifecycle_baseline", path=str(path), offset=self.lifecycle_offset,
                               dev=stat.st_dev, inode=stat.st_ino)
        elif identity != self.lifecycle_inode or stat.st_size < self.lifecycle_offset:
            raise Incomplete("lifecycle log rotated or truncated during frozen run")
        with path.open("rb") as inp:
            inp.seek(self.lifecycle_offset)
            while True:
                offset = inp.tell()
                line = inp.readline()
                if not line or not line.endswith(b"\n"):
                    self.lifecycle_offset = offset
                    break
                try:
                    row = json.loads(line)
                except ValueError as error:
                    raise Incomplete("malformed authoritative lifecycle event") from error
                self.receipt.event("lifecycle", source_run_id=row.get("run_id"), event=row)
                self.lifecycle_offset = inp.tell()

    def audit_processes(self):
        rows = [info for item in Path("/proc").iterdir() if item.name.isdigit()
                for info in [process(int(item.name))] if info]
        inventory = {(row["pid"], row["start_ticks"]): row for row in rows}
        own_uid = os.getuid()
        authorized_pids = authorized_inventory(rows, os.getpid(), self.service_roots | {self.service_pid}, self.launcher_pids)
        changes = unscheduled_processes(rows, own_uid, authorized_pids, self.process_baseline)
        if changes:
            self.receipt.event("unexpected_processes", processes=changes)
            raise Incomplete("unscheduled experiment/user job observed outside controller/service ancestry")
        if self.process_baseline is None:
            self.process_baseline = set(inventory)
            self.receipt.event("process_inventory_baseline", processes=rows,
                               detection_limit="/proc polls may miss jobs shorter than one tick or opaque other-user workloads; only known user daemons admitted")
        current = set(inventory)
        if self.process_last is not None and current != self.process_last:
            self.receipt.event("process_inventory_change", started=[inventory[key] for key in current - self.process_last],
                               ended=[list(key) for key in self.process_last - current])
        self.process_last = current

    def ready(self):
        self.last_probe = {"started_monotonic_s": time.monotonic(), "explicit_not_ready": False}
        try:
            try:
                with urllib.request.urlopen(self.m["observer"]["base_url"] + "/readyz", timeout=0.8) as response:
                    row = json.load(response)
            except urllib.error.HTTPError as error:
                if error.code != 503:
                    return None
                row = json.loads(error.read())
            info = process(int(row["pid"]))
            if not info or info["start_ticks"] != row["start_ticks"]:
                raise Incomplete("readiness endpoint process identity does not match /proc")
            expected = self.m["artifacts"]["studio"]["sha256"]
            if row.get("exe_sha256") != expected or sha256("/proc/%s/exe" % row["pid"]) != expected:
                raise Incomplete("readiness executable differs from frozen Studio")
            if row.get("run_id") != self.m["studio_run_id"] or row.get("service_id") != self.service_id:
                raise Incomplete("readiness source run/service identity differs from approved deployment")
            if not descendants_of(row["pid"], self.service_pid):
                raise Incomplete("readiness endpoint is outside the managed service")
            if row.get("ready") is False:
                self.last_probe.update(explicit_not_ready=True, source=row, observed_monotonic_s=time.monotonic())
                return None
            if row.get("ready") is not True:
                raise Incomplete("readiness endpoint missing authoritative ready boolean")
            required = ("launch_id", "camera_generation", "camera_packets", "camera_events",
                        "last_packet_mono_us", "camera_last_event_mono_us", "mono_us")
            if any(key not in row for key in required):
                raise Incomplete("authoritative fresh-packet readiness schema is missing")
            if row.get("source_state") != "streaming" or row["camera_generation"] <= 0 or row["camera_packets"] <= 0 or row["camera_events"] <= 0:
                raise Incomplete("readiness claims ready without a live camera generation")
            if not 0 <= row["mono_us"] - row["last_packet_mono_us"] <= 2_000_000:
                raise Incomplete("readiness packet progress is stale")
            if not 0 <= row["mono_us"] - row["camera_last_event_mono_us"] <= 2_000_000:
                raise Incomplete("readiness event progress is stale")
            self.last_ready = row
            return row
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            return None

    def admission(self):
        initial = self.ready()
        if initial is None:
            raise Incomplete("already deployed service is not fresh-packet ready at admission")
        identity = (initial["launch_id"], initial["camera_generation"])
        started = self.receipt.event("admission_workload_started", ready=initial, duration_seconds=180)
        deadline = time.monotonic() + self.m["admission"]["same_workload_seconds"]
        ready = initial
        while time.monotonic() < deadline:
            self.tick()
            ready = self.ready()
            if not ready or (ready["launch_id"], ready["camera_generation"]) != identity:
                raise Incomplete("admission requires180s fresh unchanged generation under frozen workload")
            time.sleep(min(1, max(0, deadline - time.monotonic())))
        ready = self.ready()
        if not ready or (ready["launch_id"], ready["camera_generation"]) != identity:
            raise Incomplete("Studio generation changed before observer start")
        age = process_age_seconds(ready["start_ticks"], float(Path("/proc/uptime").read_text().split()[0]), os.sysconf("SC_CLK_TCK"))
        if age < self.m["admission"]["min_process_age_s"] or ready["mono_us"] < 180_000_000:
            raise Incomplete("Studio lacks required180s attested process age before observer")
        if ready["mono_us"] - initial["mono_us"] < 179_000_000 or not all(ready[key] > initial[key] for key in ("camera_packets", "camera_events", "last_packet_mono_us", "camera_last_event_mono_us")):
            raise Incomplete("admission lacks fresh event/packet progression over180s workload")
        ledger = self.entry_ledger()
        self.receipt.event("admission_workload_completed", started_epoch=started["epoch"], ready=ready,
                           kernel_attested_process_age_s=age, ledger=ledger)
        return ready, age

    def entry_ledger(self):
        with urllib.request.urlopen(self.m["observer"]["base_url"] + "/api/v1/state", timeout=2) as response:
            state = json.load(response)
        live = (((state.get("meters") or {}).get("ledger") or {}).get("live_accounting")) or {}
        if live.get("source_available") is not True or live.get("clean_except_declared") is not True or live.get("state") == "lossy":
            raise Incomplete("Studio ledger reports loss outside declared records before the window (clean_except_declared %r, state %r); "
                             "restart Studio before admission" % (live.get("clean_except_declared"), live.get("state")))
        return {"clean_except_declared": True, "state": live.get("state"), "source_ledger": live.get("source_ledger"),
                "last_seq": live.get("last_seq"), "generation": live.get("generation")}

    def tick(self):
        if self.launcher_context is not None:
            self.attest_launcher()
        snapshot = self.snapshot()
        self.inspect(snapshot)
        self.lifecycle()
        self.audit_processes()
        now = time.monotonic()
        if now >= self.next_attest:
            self.attest()
            self.receipt.event("ownership", snapshot=snapshot)
            self.next_attest = now + 60
        if now >= self.next_display:
            try:
                with urllib.request.urlopen(self.m["observer"]["base_url"] + self.m["workload"]["request_path"], timeout=0.8) as response:
                    body = response.read(2 * 1024**2 + 1)
                self.receipt.event("workload_request", path=self.m["workload"]["request_path"], bytes=len(body), ok=len(body) <= 2 * 1024**2)
            except (urllib.error.URLError, TimeoutError, ConnectionError) as error:
                self.receipt.event("workload_request", ok=False, error=repr(error))
            self.next_display = now + 10
        if self.observer and self.observer.poll() is not None and now < self.started_mono + DURATION - 2:
            raise Incomplete("observer exited before the 24h deadline")

        self.checkpoints_due()

    def wait_to(self, elapsed):
        while time.monotonic() < self.started_mono + elapsed:
            self.tick()
            time.sleep(min(1, max(0, self.started_mono + elapsed - time.monotonic())))
        self.checkpoints_due()

    def stop_own(self, child, identity, reason):
        if not child or child.poll() is not None:
            return
        actual = process(child.pid)
        if not identity or not actual or actual["start_ticks"] != identity["start_ticks"]:
            self.receipt.event("stop_error", pid=child.pid, reason="own child identity no longer matches; no signal sent")
            return
        self.receipt.event("stop_intent", pid=child.pid, reason=reason)
        child.terminate()
        try:
            child.wait(timeout=30)
        except subprocess.TimeoutExpired:
            self.receipt.event("stop_intent", pid=child.pid, reason="own child failed graceful exit", signal="SIGKILL")
            child.kill()
            child.wait(timeout=10)
        self.receipt.event("actual_exit", pid=child.pid, returncode=child.returncode, reason=reason)

    def scheduled_job(self, entry):
        self.wait_to(entry["at_s"])
        self.attest()
        before = self.ready() or self.last_ready
        command = ["flock", "--no-fork", "-w", "5400", self.m["locks"]["camera"],
                   "flock", "--no-fork", "-w", "5400", self.m["locks"]["timing"],
                   sys.executable, "-B", str(self.path.parent / "rerun_soak.py"),
                   "worker", "--manifest", str(self.path), "--job", entry["id"]]
        self.receipt.event("launch_intent", job=entry, command=command, previous_ready=before)
        with (self.root / ("rerun.%s.log" % entry["id"])).open("wb") as log:
            # flock --no-fork preserves the tracked PID through the Python worker,
            # so abort targets only this job and never a process selected by name.
            self.worker = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
            self.worker_identity = process(self.worker.pid)
            self.receipt.event("actual_launch", pid=self.worker.pid, identity=self.worker_identity, command=command)
            while self.worker.poll() is None:
                self.tick()
                if time.monotonic() > self.started_mono + entry["latest_end_s"]:
                    raise Incomplete("scheduled %s exceeded its frozen admission/execution envelope" % entry["id"])
                time.sleep(0.5)
        self.receipt.event("actual_exit", job=entry["id"], pid=self.worker.pid, returncode=self.worker.returncode)
        # --no-fork chain means worker exit closes both inherited locks.
        release = read_json(self.root / ("rerun.%s.release.json" % entry["id"]))
        if release.get("run_id") != self.m["run_id"] or release.get("job") != entry["id"]:
            raise Incomplete("owned job lacks matching explicit unlock receipt")
        self.receipt.event("lock_release_observed", job=entry["id"], release=release)
        exit_code = self.worker.returncode
        self.worker = None
        terminal = read_json(self.root / ("rerun.%s.terminal.json" % entry["id"]))
        if terminal.get("run_id") != self.m["run_id"] or terminal.get("status") == "incomplete":
            raise Incomplete("scheduled job lacks a matching complete terminal receipt: " + entry["id"])
        if exit_code or terminal.get("status") == "failed":
            self.failures.append({"check": entry["id"], "terminal": terminal})
        recovered, previous, last_not_ready = None, None, None
        while time.monotonic() - release["camera_unlock_before_monotonic_s"] <= 120:
            self.tick()
            ready = self.ready()
            self.receipt.event("recovery_probe", job=entry["id"], ready=ready, probe=self.last_probe)
            if self.last_probe["explicit_not_ready"]:
                last_not_ready = self.last_probe["started_monotonic_s"]
            if recovery_observation(previous, ready, before):
                bounds = recovery_bounds(release, time.monotonic(), last_not_ready)
                recovered = self.receipt.event("fresh_readiness", job=entry["id"], ready=ready,
                                               previous_post_unlock_ready=previous, release=release, **bounds)
                break
            previous = ready
            time.sleep(0.25)
        if not recovered:
            bounds = recovery_bounds(release, time.monotonic(), last_not_ready)
            # No positive proof means no PASS, even if the loop budget were changed.
            bounds["verdict"] = "fail" if bounds["recovery_lower_bound_s"] > 30 else "unverified"
            recovered = self.receipt.event("recovery_missing", job=entry["id"], release=release, **bounds)
        if recovered["verdict"] == "unverified":
            self.unverified.append({"check": "release_to_fresh_events_30s", "job": entry["id"], "recovery": recovered})
        if recovered["verdict"] == "fail":
            failure = {"check": "release_to_fresh_packets_30s", "job": entry["id"], "recovery": recovered}
            self.failures.append(failure)
            self.receipt.event("product_failure", **failure)

    def run(self):
        import fcntl
        if Path(__file__).resolve() != Path(self.m["artifacts"]["controller"]["path"]).resolve() or sha256(__file__) != self.m["artifacts"]["controller"]["sha256"]:
            raise Incomplete("executing controller is not the frozen controller artifact")
        if (self.root / "rerun.meta.json").exists() or (self.root / "sampler.meta.json").exists():
            raise Incomplete("fresh run directory required; refusing to reuse prior evidence")
        verify_files(self.m)
        self.attest_launcher(full=True)
        self.attest()
        owner = Path(self.m["locks"]["owner"]).open("a+")
        try:
            fcntl.flock(owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            owner.close()
            raise Incomplete("Pi scheduling reservation is already held; no product check ran") from error
        status, reason = "incomplete", "controller did not reach completion"
        try:
            owner.seek(0)
            owner.truncate()
            json.dump({"run_id": self.m["run_id"], "pid": os.getpid(), "manifest_sha256": self.manifest_sha}, owner)
            owner.flush()
            self.receipt.event("reservation_acquired", path=self.m["locks"]["owner"], pid=os.getpid())
            self.inspect(self.snapshot())
            self.lifecycle()
            self.audit_processes()
            ready, admission_age = self.admission()
            self.receipt.event("initial_readiness", ready=ready)
            observer_command = [sys.executable, "-B", self.m["artifacts"]["sampler"]["path"],
                                "--output", str(self.root / "soak.jsonl"), "--duration-seconds", str(DURATION),
                                "--run-id", self.m["run_id"], "--manifest", str(self.path), "--workload-id", WORKLOAD,
                                "--wrapper-log", self.m["lifecycle_log"],
                                "--studio-dir", str(Path(self.m["artifacts"]["studio"]["path"]).parent)]
            self.started_mono = time.monotonic()
            with (self.root / "rerun.observer.log").open("wb") as log:
                self.observer = subprocess.Popen(observer_command, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
                self.observer_identity = process(self.observer.pid)
                self.receipt.event("observer_launch", pid=self.observer.pid, identity=self.observer_identity, command=observer_command)
                deadline = time.monotonic() + 20
                while not (self.root / "sampler.meta.json").exists():
                    if self.observer.poll() is not None or time.monotonic() > deadline:
                        raise Incomplete("observer did not publish matching metadata")
                    time.sleep(0.1)
                meta = read_json(self.root / "sampler.meta.json")
                if meta.get("run_id") != self.m["run_id"]:
                    raise Incomplete("observer run_id mismatch")
                self.started_mono = time.monotonic() - (time.time() - meta["started_epoch"])
                atomic_json(self.root / "rerun.meta.json", {"schema_version": SCHEMA, "run_id": self.m["run_id"],
                            "pid": os.getpid(), "manifest_sha256": self.manifest_sha, "manifest": self.m,
                            "controller_identity": process(os.getpid()),
                            "started_epoch": meta["started_epoch"], "started_monotonic_s": self.started_mono,
                            "observer_pid": self.observer.pid, "initial_readiness": ready})
                meta_receipt = read_json(self.root / "rerun.meta.json")
                meta_receipt["initial_kernel_attested_process_age_s"] = admission_age
                atomic_json(self.root / "rerun.meta.json", meta_receipt)
                for entry in self.m["schedule"]:
                    self.scheduled_job(entry)
                self.wait_to(DURATION)
                try:
                    self.observer.wait(timeout=15)
                except subprocess.TimeoutExpired as error:
                    raise Incomplete("observer exceeded completion grace") from error
                done = read_json(self.root / "sampler.complete.json")
                if self.observer.returncode or done.get("run_id") != self.m["run_id"] or not done.get("completed"):
                    raise Incomplete("observer lacks clean matching 24h completion")
                self.attest()
                self.receipt.event("end_of_window_live_snapshot", ready=self.ready(),
                                   terminal=False, meaning="ongoing final generation; no fabricated terminal proof")
                self.checkpoint_attempted.add(DURATION)
                self.checkpoint(DURATION, final=True)
                final_pass = self.checkpoint_results[-1]['full_24h_acceptance']
                status = 'complete_checkpoint_pass' if final_pass else 'incomplete'
                reason = '24h checkpoint passed' if status == 'complete_checkpoint_pass' else 'final acceptance or checkpoint delivery incomplete' 
        except ProductFailure as error:
            status, reason = 'failed_checkpoint', str(error)
            self.receipt.event('product_failure', reason=reason, checkpoint=True)
        except (Incomplete, OSError, ValueError, KeyError, InterruptedError) as error:
            reason = str(error)
            self.receipt.event("exposure_invalidated", reason=reason, product_failure=False,
                               action="stop only own capture/observer; do not signal unexpected jobs")
        finally:
            self.stop_own(self.worker, self.worker_identity, "controller ending: " + reason)
            self.stop_own(self.observer, self.observer_identity, "controller ending: " + reason)
            with contextlib.suppress(OSError, Incomplete):
                self.lifecycle()
            # Publish terminal evidence only after actual child exit and unlock.
            fcntl.flock(owner, fcntl.LOCK_UN)
            owner.close()
            self.receipt.event("reservation_release", path=self.m["locks"]["owner"], released=True)
            alive = [child.pid for child in (self.worker, self.observer) if child and child.poll() is None]
            if alive:
                status = 'incomplete'
                reason += '; owned children remain alive'
            if status.startswith("complete_"):
                self.flush_deliveries()
            undelivered = self.undelivered()
            if undelivered and status.startswith("complete_"):
                status = 'incomplete'
                reason += '; checkpoint verdicts undelivered: ' + ', '.join(Path(p).name for p in undelivered)
            terminal = {"schema_version": SCHEMA, "run_id": self.m["run_id"],
                        "status": status, "reason": reason, "completed": status.startswith("complete_"),
                        "product_failures": self.failures, "finished_epoch": time.time(),
                        "unverified_checks": self.unverified, "delivery_incomplete": bool(undelivered), "undelivered": undelivered,
                        "terminal_delivery_pending": True,
                        "accessibility_completion": "requires matching delivered receipt for this terminal SHA256",
                        "manifest_sha256": self.manifest_sha,
                        "cleanup": {"reservation_released":owner.closed, "owned_children_alive":alive,
                                    "finished_monotonic_s":time.monotonic(),
                                    "observer_returncode":self.observer.poll() if self.observer else None,
                                    "worker_returncode":self.worker.poll() if self.worker else None},
                        "raw_cleanup": "retained remotely; explicit cleanup command required"}
            terminal_path = self.root / "rerun.complete.json"
            immutable_json(terminal_path, terminal)
            self.deliver(terminal_path)
            self.flush_deliveries()
        return 0 if status.startswith("complete_") and not self.undelivered() else 2


def run_cli(command, log_path, seconds, root, receipt, raw=None, bps=0):
    import resource
    free = shutil.disk_usage(root).free
    file_limit = max(0, free - RESERVE - HEADROOM) if raw else None

    def limits():
        resource.setrlimit(resource.RLIMIT_AS, (2 * 1024**3, 2 * 1024**3))
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        if file_limit is not None:
            signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
            resource.setrlimit(resource.RLIMIT_FSIZE, (file_limit, file_limit))

    result = {"command": command, "started_epoch": time.time(), "started_monotonic_s": time.monotonic(),
              "file_size_limit_bytes": file_limit}
    receipt.event("cli_launch_intent", **result)
    with Path(log_path).open("wb") as log:
        child = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, preexec_fn=limits)
        result["pid"] = child.pid
        result["identity"] = process(child.pid)
        result["executable_sha256"] = sha256("/proc/%s/exe" % child.pid)
        receipt.event("cli_actual_launch", **result)
        stop_at = None
        try:
            while child.poll() is None:
                free = shutil.disk_usage(root).free
                result["minimum_free_bytes"] = min(result.get("minimum_free_bytes", free), free)
                guard = RESERVE + max(HEADROOM, math.ceil(bps * 15))
                if raw and free <= guard and stop_at is None:
                    current = Path(raw).stat().st_size
                    limit = min(file_limit, max(current, 1024**2))
                    resource.prlimit(child.pid, resource.RLIMIT_FSIZE, (limit, limit))
                    stop_at = time.monotonic()
                    result["disk_abort"] = True
                    receipt.event("cli_stop_intent", pid=child.pid, reason="disk reserve", method="EFBIG", file_limit=limit)
                if (stop_at is not None and time.monotonic() - stop_at >= 20) or time.monotonic() > result["started_monotonic_s"] + seconds + 30:
                    result["timeout"] = True
                    receipt.event("cli_stop_intent", pid=child.pid, reason="own CLI exit deadline", signal="SIGTERM")
                    child.terminate()
                    break
                time.sleep(0.5)
            try:
                result["exit_code"] = child.wait(timeout=10)
            except subprocess.TimeoutExpired:
                receipt.event("cli_stop_intent", pid=child.pid, reason="own CLI ignored SIGTERM", signal="SIGKILL")
                child.kill()
                result["exit_code"] = child.wait(timeout=10)
        except InterruptedError as error:
            result["interrupted"] = str(error)
        finally:
            if child.poll() is None:
                receipt.event("cli_stop_intent", pid=child.pid, reason="worker interrupted", signal="SIGTERM")
                child.terminate()
                try:
                    child.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait(timeout=10)
            result["exit_code"] = child.returncode
            result["ended_epoch"] = time.time()
            result["elapsed_s"] = time.monotonic() - result["started_monotonic_s"]
            receipt.event("cli_actual_exit", **result)
    result["report"] = parse_report(Path(log_path).read_text(errors="replace"))
    return result


def worker(args):
    manifest_path = Path(args.manifest).resolve()
    m = validate_manifest(read_json(manifest_path), time.time())
    root, receipt = manifest_path.parent, Receipt(manifest_path.parent, m["run_id"])
    entry = next((entry for entry in m["schedule"] if entry["id"] == args.job), None)
    if entry is None:
        raise Incomplete("worker job is not in the frozen schedule")
    terminal = {"schema_version": SCHEMA, "run_id": m["run_id"], "job": args.job,
                "status": "incomplete", "started_epoch": time.time(), "provenance": m["provenance"]}
    cap = root / "capture"
    raw = cap / "capture.raw"
    result = None
    try:
        verify_files(m)
        if sha256(__file__) != m["artifacts"]["controller"]["sha256"]:
            raise Incomplete("executing capture worker differs from frozen controller")
        meta = read_json(root / "rerun.meta.json")
        if meta.get("run_id") != m["run_id"] or meta.get("manifest_sha256") != sha256(manifest_path):
            raise Incomplete("worker not attached to this controller and sampler run")
        lock_receipt = lock_rows({key: m["locks"][key] for key in ("owner", "camera", "timing")})
        owned = {row["lock"] for row in lock_receipt if not row["waiting"] and row["pid"] == os.getpid()}
        reserved = any(row["lock"] == "owner" and not row["waiting"] and row["pid"] == meta["pid"] for row in lock_receipt)
        controller_identity = process(meta["pid"])
        if owned != {"camera", "timing"} or not reserved or not controller_identity or controller_identity["start_ticks"] != meta.get("controller_identity", {}).get("start_ticks"):
            raise Incomplete("worker requires both inherited locks and this live controller's scheduling reservation")
        elapsed = time.monotonic() - meta["started_monotonic_s"]
        receipt.event("locks_acquired", job=args.job, pid=os.getpid(), elapsed_s=elapsed)
        if elapsed < entry["at_s"] or elapsed + entry["duration_s"] > entry["latest_end_s"]:
            raise Incomplete("lock admission too late/early for frozen schedule")
        if entry["kind"] == "yield":
            time.sleep(entry["duration_s"])
            terminal.update(status="completed", held_seconds=entry["duration_s"])
            return 0
        cap.mkdir(exist_ok=False)
        cli = m["artifacts"]["cli"]["path"]
        pilot = run_cli([cli, "bench", "--secs", str(PILOT_SECONDS)], cap / "pilot.log", PILOT_SECONDS, root, receipt)
        atomic_json(cap / "pilot.summary.json", pilot)
        report = pilot["report"]
        payload, wall = report.get("received_payload_bytes", report.get("payload_bytes")), report.get("wall_s")
        if pilot["exit_code"] or report.get("clean_except_declared") is not True:
            raise Incomplete("default-lossless pilot did not provide a clean terminal ledger")
        if not isinstance(payload, (int, float)) or not isinstance(wall, (int, float)) or wall <= 0 or payload <= 0:
            raise Incomplete("pilot lacks positive payload byte rate")
        bps = payload / wall * 1.5
        projection = disk_projection(bps, shutil.disk_usage(root).free)
        atomic_json(cap / "projection.json", projection)
        if not projection["admitted"]:
            raise Incomplete("disk admission rejected; 20 GiB floor plus1 GiB headroom required")
        atomic_json(cap / "trim.summary.json", pre_capture_trim(root, cap / "trim.txt"))
        primary_window(m, time.monotonic() - meta["started_monotonic_s"])
        descriptor = os.open(raw, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
        stat = os.fstat(descriptor)
        os.close(descriptor)
        atomic_json(cap / "raw.owner.json", {"run_id": m["run_id"], "path": str(raw), "dev": stat.st_dev,
                    "inode": stat.st_ino, "created_epoch": time.time(), "raw_deletion_requires_explicit_command": True})
        result = run_cli([cli, "capture", "--secs", str(CAPTURE_SECONDS), "--out", str(raw)],
                         cap / "capture.log", CAPTURE_SECONDS, root, receipt, raw, bps)
        record_published_raw(cap, raw, m["run_id"])
        primary_window(m, result["started_monotonic_s"] - meta["started_monotonic_s"],
                       result["started_monotonic_s"] - meta["started_monotonic_s"] + result["elapsed_s"])
        sidecar = cap / "capture.raw.ledger.txt"
        report = parse_report(sidecar.read_text(errors="replace")) if sidecar.exists() else result["report"]
        clean = result["exit_code"] == 0 and report.get("clean_except_declared") is True and sidecar.exists() and isinstance(report.get("ledger"), dict)
        complete = not result.get("disk_abort") and not result.get("timeout") and result["elapsed_s"] >= CAPTURE_SECONDS
        terminal.update(status="completed" if clean and complete else ("failed" if complete else "incomplete"),
                        reason="primary CLI terminal accounting" if complete else "insufficient primary acquisition exposure",
                        started_epoch=result["started_epoch"], ended_epoch=result["ended_epoch"],
                        requested_duration_s=CAPTURE_SECONDS, exit_code=result["exit_code"],
                        ledger_sidecar_exists=sidecar.exists(), clean_except_declared=report.get("clean_except_declared"),
                        ledger=report.get("ledger"), ledger_coverage={"complete": bool(clean and complete), "run_id": m["run_id"],
                        "started_epoch": result["started_epoch"], "ended_epoch": result["ended_epoch"]},
                        frames=report.get("frames"), events=report.get("events"), lost=report.get("lane_lost"),
                        source_lost=report.get("source_lost"), ledger_clean=report.get("ledger_clean"), cli=result,
                        projection=projection, raw_path=str(raw), raw_retained=True,
                        raw_bytes=raw.stat().st_size if raw.exists() else None,
                        lost_definition="lost is CLI lane_lost; source_lost remains separate")
        if isinstance(report.get("ledger"), dict):
            atomic_json(cap / "capture.ledger.json", report["ledger"])
        return 0 if terminal["status"] == "completed" else 1
    except (Incomplete, OSError, ValueError, KeyError, InterruptedError) as error:
        terminal.update(status="incomplete", reason=str(error))
        return 2
    finally:
        if entry["kind"] == "capture" and cap.exists():
            sidecar = cap / "capture.raw.ledger.txt"
            terminal.setdefault("ledger_sidecar_exists", sidecar.exists())
            terminal.setdefault("raw_retained", raw.exists())
            terminal.setdefault("raw_path", str(raw))
            if result is not None:
                terminal.setdefault("cli", result)
                terminal["started_epoch"] = result["started_epoch"]
                terminal["ended_epoch"] = result["ended_epoch"]
                terminal.setdefault("exit_code", result["exit_code"])
            if sidecar.exists():
                retained = parse_report(sidecar.read_text(errors="replace"))
                terminal.setdefault("ledger", retained.get("ledger"))
                terminal.setdefault("clean_except_declared", retained.get("clean_except_declared"))
                for name in ("frames", "events", "ledger_clean"):
                    terminal.setdefault(name, retained.get(name))
                if isinstance(retained.get("ledger"), dict):
                    atomic_json(cap / "capture.ledger.json", retained["ledger"])
        try:
            explicit_unlock(root, m, args.job, receipt)
        except (Incomplete, OSError) as error:
            terminal.update(status="incomplete", reason="explicit lock release failed: " + str(error))
        terminal.setdefault("ended_epoch", time.time())
        if entry["kind"] == "capture":
            cap.mkdir(exist_ok=True)
            atomic_json(cap / "capture.summary.json", terminal)
        atomic_json(root / ("rerun.%s.terminal.json" % args.job), terminal)
        receipt.event("worker_terminal", terminal=terminal)


def record_published_raw(cap, raw, run_id):
    """The CLI publishes its recording by renaming a temporary file over the placeholder, so the raw gets a new inode."""
    if raw.is_symlink() or not raw.is_file():
        return
    stat = raw.stat()
    atomic_json(cap / "raw.published.json", {"run_id": run_id, "path": str(raw), "dev": stat.st_dev,
                "inode": stat.st_ino, "bytes": stat.st_size, "epoch": time.time()})


def cleanup_raw(args):
    """Explicit, inode-checked cleanup of this invocation's sole raw file."""
    path = Path(args.manifest).resolve()
    m = validate_manifest(read_json(path))
    cap = path.parent / "capture"
    summary, owner = read_json(cap / "capture.summary.json"), read_json(cap / "raw.owner.json")
    raw = cap / "capture.raw"
    if summary.get("run_id") != m["run_id"] or owner.get("run_id") != m["run_id"] or owner.get("path") != str(raw):
        raise Incomplete("raw cleanup provenance mismatch")
    if not summary.get("ended_epoch"):
        raise Incomplete("summarize the primary capture before raw cleanup")
    if not (path.parent / "rerun.complete.json").exists():
        raise Incomplete("wait for controller completion before explicit raw cleanup")
    if raw.is_symlink():
        raise Incomplete("refusing a symlink raw path")
    stat = raw.stat()
    owned = {(owner["dev"], owner["inode"], None)}
    if (cap / "raw.published.json").exists():
        published = read_json(cap / "raw.published.json")
        if published.get("run_id") != m["run_id"] or published.get("path") != str(raw):
            raise Incomplete("raw cleanup provenance mismatch")
        owned.add((published["dev"], published["inode"], published["bytes"]))
    if not any((stat.st_dev, stat.st_ino) == (dev, inode) and size in (None, stat.st_size) for dev, inode, size in owned):
        raise Incomplete("raw inode changed; no deletion permitted")
    raw.unlink()
    atomic_json(cap / "raw.cleanup.json", {"run_id": m["run_id"], "path": str(raw), "deleted_bytes": stat.st_size,
                "epoch": time.time(), "summary_sha256": sha256(cap / "capture.summary.json")})
    print(json.dumps({"deleted_own_raw_bytes": stat.st_size, "path": str(raw)}))


def dry_run(args):
    controller = Controller(args.manifest)
    scenario = read_json(args.scenario)
    status, reason = "complete_pending_analysis", "deterministic dry-run; no camera or service operation"
    try:
        controller.attest(scenario["effective_config"])
        for row in scenario["snapshots"]:
            controller.inspect(row)
        primary_window(controller.m, scenario["primary_started_s"], scenario["primary_ended_s"])
    except (Incomplete, OSError, KeyError, ValueError) as error:
        status, reason = "incomplete", str(error)
        controller.receipt.event("exposure_invalidated", reason=reason, product_failure=False)
    atomic_json(controller.root / "rerun.dry-run.json", {"run_id": controller.m["run_id"], "status": status, "reason": reason})
    return 0 if status.startswith("complete_") else 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="action", required=True)
    freeze_parser = subs.add_parser("freeze", help="freeze an already approved, deployed artifact set")
    freeze_parser.add_argument("--approval-receipt", required=True)
    freeze_parser.add_argument("--run-id", required=True)
    freeze_parser.add_argument("--output", required=True)
    freeze_parser.add_argument("--checkpoint-url", required=True)
    freeze_parser.add_argument("--trim-receipt", required=True)
    for name in ("launch", "run", "worker", "cleanup-raw", "dry-run"):
        child = subs.add_parser(name)
        child.add_argument("--manifest", required=True)
        if name == "worker":
            child.add_argument("--job", required=True)
        if name == "dry-run":
            child.add_argument("--scenario", required=True)
    args = parser.parse_args()

    def interrupted(signum, _frame):
        raise InterruptedError("owned process received signal %s" % signum)

    for name in ("SIGTERM", "SIGINT"):
        signal.signal(getattr(signal, name), interrupted)
    try:
        if args.action == "freeze":
            freeze(args)
            return 0
        if args.action == "run":
            return Controller(args.manifest).run()
        if args.action == "launch":
            return launch(args)
        if args.action == "worker":
            return worker(args)
        if args.action == "cleanup-raw":
            cleanup_raw(args)
            return 0
        return dry_run(args)
    except (Incomplete, OSError, ValueError, KeyError, InterruptedError) as error:
        print(json.dumps({"status": "incomplete", "reason": str(error), "product_failure": False}), file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
