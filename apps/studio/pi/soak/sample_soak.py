#!/usr/bin/env python3
"""Bounded, read-only Studio soak observer (Python standard library only).

Run on the Pi, for example:
  setsid nohup python3 sample_soak.py --output "$SOAK_DIR/samples.jsonl" \
      > "$SOAK_DIR/sampler.log" 2>&1 < /dev/null &

Use a separate output directory for each run: sampler.meta.json and
sampler.complete.json are written beside the JSONL. No camera locks are acquired.
"""

import argparse
from collections import deque
from datetime import datetime, timezone
import hashlib
import heapq
import http.client
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from urllib.parse import urlsplit
import uuid

SWAP_OWNERS_KEPT = 10
SWAP_SCAN_SECONDS = 2.0
SMAPS_HEADER = re.compile(r"^[0-9a-f]+-[0-9a-f]+$")
UNLOCKABLE_FLAGS = {"io", "pf", "de", "mm", "ht"}
CAPACITY_REGION_PREFIXES = ("[anon:", "/memfd:")
UNLOCKED_KEPT = 10


def parse_smaps(text):
    result = {"complete": True, "mappings": 0, "lockable_mappings": 0, "unlocked_resident_bytes": 0,
              "unlocked": [], "regions": {}}
    mappings, current = [], None
    for line in text.splitlines():
        parts = line.split()
        if parts and SMAPS_HEADER.match(parts[0]):
            current = {"range": parts[0], "name": " ".join(parts[5:]), "rss": None, "swap": 0, "flags": None}
            mappings.append(current)
        elif current is not None and parts and parts[0] in ("Rss:", "Swap:"):
            current["rss" if parts[0] == "Rss:" else "swap"] = int(parts[1]) * 1024
        elif current is not None and parts and parts[0] == "VmFlags:":
            current["flags"] = set(parts[1:])
    for m in mappings:
        result["mappings"] += 1
        if m["flags"] is None or m["rss"] is None:
            result["complete"] = False
            continue
        if not m["flags"] & UNLOCKABLE_FLAGS:
            result["lockable_mappings"] += 1
            if m["rss"] and "lo" not in m["flags"]:
                result["unlocked_resident_bytes"] += m["rss"]
                result["unlocked"].append({"range": m["range"], "name": m["name"], "rss_bytes": m["rss"]})
        if m["name"].startswith(CAPACITY_REGION_PREFIXES):
            region = result["regions"].setdefault(m["name"], {"rss_bytes": 0, "swap_bytes": 0, "mappings": 0})
            region["rss_bytes"] += m["rss"]
            region["swap_bytes"] += m["swap"]
            region["mappings"] += 1
    result["unlocked"] = sorted(result["unlocked"], key=lambda x: -x["rss_bytes"])[:UNLOCKED_KEPT]
    return result


class DeadlineReached(Exception):
    pass


def utc(epoch):
    return datetime.fromtimestamp(epoch, timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def error_text(exc):
    return "{}: {}".format(type(exc).__name__, exc)


def atomic_json(path, value):
    temporary = path.with_name(path.name + ".tmp.{}.{}".format(os.getpid(), uuid.uuid4().hex))
    try:
        with temporary.open("x", encoding="utf-8", newline="\n") as stream:
            json.dump(value, stream, sort_keys=True, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(str(temporary), str(path))
        if os.name == "posix":
            descriptor = os.open(str(path.parent), os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
            try:
                os.fsync(descriptor)
            finally:
                os.close(descriptor)
    finally:
        if temporary.exists():
            temporary.unlink()


class Sampler:
    def __init__(self, args):
        self.args = args
        self.output = Path(args.output).expanduser().resolve()
        self.output.parent.mkdir(parents=True, exist_ok=True)
        if self.output.exists() and self.output.stat().st_size:
            raise ValueError("output already contains data; choose a fresh run output: " + str(self.output))
        self.studio_dir = Path(args.studio_dir).expanduser().resolve()
        self.wrapper_log = Path(args.wrapper_log).expanduser() if args.wrapper_log else self.studio_dir / "studio_lifecycle.jsonl"
        self.proc = Path(args.proc_root)
        self.started_epoch = time.time()
        self.started_mono = time.monotonic()
        self.deadline = self.started_mono + args.duration_seconds
        self.deadline_epoch = self.started_epoch + args.duration_seconds
        self.manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8-sig")) if args.manifest else {}
        self.run_id = args.run_id or self.manifest.get("run_id") or uuid.uuid4().hex
        if self.manifest.get("run_id") and self.manifest["run_id"] != self.run_id:
            raise ValueError("manifest run_id differs from --run-id")
        self.identity_cache = {}
        self.managed_launches = {}
        self.source_run_id = self.manifest.get("studio_run_id", self.run_id)
        self.source_service_id = self.manifest.get("studio_service_id")
        self.baseline_receipts = []
        self.boot_id = (self.proc / "sys/kernel/random/boot_id").read_text().strip()
        self.stop = threading.Event()
        self.write_lock = threading.Lock()
        self.health_lock = threading.Lock()
        self.latest_health = None
        self.latest_health_at = -1.0
        self.cached_pid = None
        self.lock_owner_cache = {}
        self.kernel_since = self.started_epoch
        self.kernel_seen = set()
        self.kernel_recent = deque()
        self.row_counts = {}
        self.write_errors = []
        self.stop_reason = "deadline"
        self.wrapper_key = None
        self.wrapper_offset = 0
        self.wrapper_partial = b""
        try:
            stat = self.wrapper_log.stat()
            self.wrapper_key = (stat.st_dev, stat.st_ino)
            self.wrapper_offset = stat.st_size
        except OSError:
            pass
        flags = os.O_WRONLY | os.O_CREAT | os.O_APPEND | getattr(os, "O_BINARY", 0) | getattr(os, "O_CLOEXEC", 0)
        self.fd = os.open(str(self.output), flags, 0o600)
        self.seed_lifecycle_baseline()

    def lifecycle_row(self, receipt):
        row = self.stamp("lifecycle")
        observer_epoch, observer_elapsed = row["epoch"], row["elapsed_s"]
        row.update(receipt, type="lifecycle", run_id=self.run_id,
                   source_run_id=receipt.get("run_id"), source_service_id=receipt.get("service_id"),
                   observed_epoch=observer_epoch, epoch=observer_epoch, elapsed_s=observer_elapsed,
                   ts=utc(observer_epoch), path=str(self.wrapper_log))
        return row

    def seed_lifecycle_baseline(self):
        """Retain the actual active launch receipt before observing this window.

        A bounded tail scan is sufficient only if it contains an intact launch.
        Failure to find and attest one leaves readiness unverified.
        """
        if not self.source_service_id:
            return
        try:
            stat = self.wrapper_log.stat()
            start = max(0, stat.st_size - 8 * 1024 * 1024)
            with self.wrapper_log.open("rb") as stream:
                stream.seek(start)
                raw = stream.read(stat.st_size - start)
            digest = hashlib.sha256(raw).hexdigest()
            active, offset = {}, start
            for line in raw.splitlines(keepends=True):
                current_offset, offset = offset, offset + len(line)
                if start and current_offset == start:
                    continue
                try:
                    event = json.loads(line)
                except (ValueError, UnicodeError):
                    continue
                if not isinstance(event, dict):
                    continue
                key = (event.get("pid"), event.get("start_ticks"))
                if event.get("event") == "launch":
                    active[key] = (event, current_offset, line.decode("utf-8").rstrip())
                elif event.get("event") == "child_exit":
                    active.pop(key, None)
            for key, (event, offset, original) in active.items():
                if (event.get("run_id") != self.source_run_id or event.get("service_id") != self.source_service_id
                        or event.get("boot_id") != self.boot_id
                        or event.get("exe_sha256") != self.manifest.get("provenance", {}).get("studio_sha256")
                        or not self.is_studio(key[0])):
                    continue
                self.cached_pid = key[0]
                process = self.studio([])
                wrapper_pid = event.get("wrapper_pid", event.get("parent_pid"))
                if (process.get("pid") != key[0] or process.get("start_ticks") != key[1]
                        or process.get("exe_sha256") != event.get("exe_sha256")
                        or process.get("boot_id") != event.get("boot_id")
                        or not process.get("proc_age_attested")
                        or wrapper_pid is None or process.get("parent_pid") != wrapper_pid):
                    self.managed_launches.pop(key, None)
                    continue
                parent = self.proc / str(wrapper_pid)
                command = (parent / "cmdline").read_bytes().replace(b"\0", b" ").decode("utf-8", "replace")
                if "studio_yield" not in command:
                    self.managed_launches.pop(key, None)
                    continue
                row = self.lifecycle_row(event)
                row.update(baseline=True, baseline_receipt={"original": event, "raw": original,
                           "offset": offset, "scan_start_offset": start, "scan_end_offset": stat.st_size,
                           "scanned_bytes_sha256": digest, "device": stat.st_dev, "inode": stat.st_ino,
                           "process_attestation": process, "parent_cmdline": command})
                self.managed_launches[key] = row
                self.baseline_receipts.append(row)
            self.wrapper_key = (stat.st_dev, stat.st_ino)
            self.wrapper_offset = stat.st_size
        except (OSError, ValueError, TypeError):
            # No guessed launch receipt; later real launch events can establish it.
            return

    def remaining(self, maximum=None):
        remaining = self.deadline - time.monotonic()
        if remaining <= 0 or self.stop.is_set():
            raise DeadlineReached()
        return min(remaining, maximum) if maximum is not None else remaining

    def stamp(self, kind):
        epoch = time.time()
        return {"type": kind, "ts": utc(epoch), "epoch": epoch,
                "elapsed_s": time.monotonic() - self.started_mono, "run_id": self.run_id,
                "workload_id": self.args.workload_id}

    def emit(self, row):
        try:
            encoded = (json.dumps(row, separators=(",", ":"), ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")
            with self.write_lock:
                self.remaining()
                # One O_APPEND write is one complete serialized row; never split it.
                count = os.write(self.fd, encoded)
                if count != len(encoded):
                    raise OSError("short JSONL write: {} of {} bytes".format(count, len(encoded)))
                os.fsync(self.fd)
                self.row_counts[row["type"]] = self.row_counts.get(row["type"], 0) + 1
            return True
        except DeadlineReached:
            return False
        except Exception as exc:
            message = error_text(exc)
            self.write_errors.append({"ts": utc(time.time()), "error": message})
            print("sampler append failed: " + message, file=sys.stderr, flush=True)
            return False

    @staticmethod
    def attempt(errors, field, action, fallback=None):
        try:
            return action()
        except DeadlineReached:
            raise
        except Exception as exc:
            errors.append({"field": field, "error": error_text(exc)})
            return fallback

    def command(self, argv, timeout=1.5):
        result = subprocess.run(argv, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                timeout=self.remaining(timeout), check=False)
        self.remaining()
        stdout = result.stdout.decode("utf-8", "replace").strip()
        stderr = result.stderr.decode("utf-8", "replace").strip()
        if result.returncode:
            raise RuntimeError("{} exited {}: {}".format(argv[0], result.returncode, stderr or stdout))
        return stdout, stderr

    def http(self, route, require_json=True, allow_error=False):
        parsed = urlsplit(self.args.base_url)
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            raise ValueError("base URL must be http:// or https://")
        connection_type = http.client.HTTPSConnection if parsed.scheme == "https" else http.client.HTTPConnection
        budget_end = min(self.deadline, time.monotonic() + self.args.http_timeout_seconds)
        connection = connection_type(parsed.hostname, parsed.port, timeout=self.remaining(self.args.http_timeout_seconds))
        try:
            connection.request("GET", parsed.path.rstrip("/") + route, headers={"Connection": "close"})
            response = connection.getresponse()
            data = bytearray()
            while True:
                budget = min(self.remaining(), budget_end - time.monotonic())
                if budget <= 0:
                    raise TimeoutError("HTTP total request timeout")
                if connection.sock is not None:
                    connection.sock.settimeout(budget)
                chunk = response.read1(65536)
                if not chunk:
                    break
                data.extend(chunk)
                if len(data) > 8 * 1024 * 1024:
                    raise ValueError("HTTP response exceeds 8 MiB")
            body = data.decode("utf-8")
            if not allow_error and not 200 <= response.status < 300:
                raise RuntimeError("HTTP {}: {}".format(response.status, body[:400]))
            return response.status, json.loads(body, parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value))) if require_json else body
        finally:
            connection.close()

    def health(self):
        began = time.monotonic()
        health = {"ok": False, "status": None, "latency_ms": None, "error": None}
        try:
            status, body = self.http("/healthz", False)
            health.update(ok=True, status=status)
            try:
                payload = json.loads(body)
                if isinstance(payload, dict) and payload.get("ok") is False:
                    health.update(ok=False, error="health payload reports ok=false")
            except (ValueError, TypeError):
                pass  # Studio returns the plain text body "ok".
        except DeadlineReached:
            raise
        except Exception as exc:
            health["error"] = error_text(exc)
            match = re.search(r"HTTP (\d{3})", str(exc))
            if match:
                health["status"] = int(match.group(1))
        health["latency_ms"] = (time.monotonic() - began) * 1000
        health["observed_epoch"] = time.time()
        health["observed_elapsed_s"] = time.monotonic() - self.started_mono
        return health

    def identity(self, pid, errors, field):
        base = self.proc / str(pid)
        result = {"pid": pid, "command": None, "cmdline": None, "exe": None, "start_ticks": None}
        result["command"] = self.attempt(errors, field + ".command", lambda: (base / "comm").read_text().strip())
        result["cmdline"] = self.attempt(errors, field + ".cmdline", lambda: (base / "cmdline").read_bytes().replace(b"\0", b" ").decode("utf-8", "replace").strip())
        result["exe"] = self.attempt(errors, field + ".exe", lambda: os.readlink(str(base / "exe")))
        result["start_ticks"] = self.attempt(errors, field + ".start_ticks", lambda: int((base / "stat").read_text().rsplit(")", 1)[1].split()[19]))
        result["is_wrapper"] = "studio_yield" in (result["cmdline"] or "")
        result["is_studio"] = Path((result["exe"] or "").removesuffix(" (deleted)")).name == "event-vision-sdk-studio"
        return result

    def is_studio(self, pid):
        base = self.proc / str(pid)
        try:
            executable = os.readlink(str(base / "exe")).removesuffix(" (deleted)")
            return Path(executable).name == "event-vision-sdk-studio"
        except OSError:
            try:
                first = (base / "cmdline").read_bytes().split(b"\0", 1)[0].decode("utf-8", "replace")
                return Path(first).name == "event-vision-sdk-studio"
            except OSError:
                return False

    def studio_pid(self, errors):
        managed = [pid for (pid, ticks), event in list(self.managed_launches.items())
                   if event.get("source_run_id", event.get("run_id")) == self.source_run_id and self.is_studio(pid)]
        if len(managed) == 1:
            self.cached_pid = managed[0]
            return self.cached_pid
        if len(managed) > 1:
            errors.append({"field": "studio.pid", "error": "multiple managed Studio children", "candidates": managed})
            return None
        if self.cached_pid and self.is_studio(self.cached_pid):
            return self.cached_pid
        self.cached_pid = None
        pid_file = self.studio_dir / "studio.pid"
        try:
            candidate = int(pid_file.read_text().strip())
            if self.is_studio(candidate):
                self.cached_pid = candidate
                return candidate
        except FileNotFoundError:
            pass
        except Exception as exc:
            errors.append({"field": "studio.pid_file", "error": error_text(exc)})
        try:
            candidates = sorted(int(entry.name) for entry in self.proc.iterdir() if entry.name.isdigit() and self.is_studio(int(entry.name)))
            if candidates:
                if len(candidates) > 1:
                    errors.append({"field": "studio.pid", "error": "multiple Studio binaries", "candidates": candidates})
                    return None
                self.cached_pid = candidates[0]
                return self.cached_pid
        except Exception as exc:
            errors.append({"field": "studio.pid", "error": error_text(exc)})
        return None

    def studio(self, errors):
        pid = self.studio_pid(errors)
        result = dict.fromkeys(("pid", "start_ticks", "rss_bytes", "hwm_bytes", "threads", "fds", "cpu_s", "proc_age_s"))
        result.update(pid=pid, boot_id=self.boot_id, proc_age_attested=False,
                      age_source="proc_uptime_start_ticks")
        if pid is None:
            errors.append({"field": "studio.pid", "error": "no live event-vision-sdk-studio binary found"})
            return result
        base = self.proc / str(pid)
        first_stat = self.attempt(errors, "studio.stat", lambda: (base / "stat").read_text().rsplit(")", 1)[1].split())
        status = self.attempt(errors, "studio.status", lambda: (base / "status").read_text())
        if status is not None:
            fields = dict(line.split(":", 1) for line in status.splitlines() if ":" in line)
            for target, source, factor in (("rss_bytes", "VmRSS", 1024), ("hwm_bytes", "VmHWM", 1024), ("swap_bytes", "VmSwap", 1024),
                                           ("locked_bytes", "VmLck", 1024), ("threads", "Threads", 1), ("parent_pid", "PPid", 1)):
                result[target] = self.attempt(errors, "studio." + target, lambda source=source, factor=factor: int(fields[source].split()[0]) * factor)
            result["ctxt_switches"] = self.attempt(errors, "studio.ctxt_switches", lambda: int(fields["voluntary_ctxt_switches"])
                                                   + int(fields["nonvoluntary_ctxt_switches"]))
            result["acquired"] = self.acquire("studio")
            result["smaps"] = self.attempt(errors, "studio.smaps", lambda: parse_smaps((base / "smaps").read_text()))
        if first_stat is not None:
            ticks = self.attempt(errors, "studio.start_ticks", lambda: int(first_stat[19]))
            hz = self.attempt(errors, "studio.clock_ticks_per_s", lambda: os.sysconf("SC_CLK_TCK"))
            uptime = self.attempt(errors, "studio.proc_uptime_s", lambda: float((self.proc / "uptime").read_text().split()[0]))
            final_ticks = self.attempt(errors, "studio.final_start_ticks", lambda: int((base / "stat").read_text().rsplit(")", 1)[1].split()[19]))
            result.update(start_ticks=ticks, clock_ticks_per_s=hz, proc_uptime_s=uptime)
            if ticks is not None and hz and uptime is not None and final_ticks == ticks:
                age = uptime - ticks / hz
                if age >= 0:
                    result.update(proc_age_s=age, proc_age_attested=True)
            result["cpu_s"] = self.attempt(errors, "studio.cpu_s", lambda: (int(first_stat[11]) + int(first_stat[12])) / hz)
            result["launch_id"] = "{}:{}:{}".format(self.boot_id, pid, ticks)
            key = (pid, ticks)
            if key not in self.identity_cache:
                self.identity_cache[key] = self.attempt(errors, "studio.exe_sha256", lambda: hashlib.sha256((base / "exe").read_bytes()).hexdigest())
                if len(self.identity_cache) > 128:
                    self.identity_cache = {key: self.identity_cache[key]}
            result["exe_sha256"] = self.identity_cache[key]
        result["cgroup"] = self.attempt(errors, "studio.cgroup", lambda: (base / "cgroup").read_text().splitlines())
        result["fds"] = self.attempt(errors, "studio.fds", lambda: sum(1 for _ in (base / "fd").iterdir()))
        return result

    def readiness(self, studio=None):
        began = time.monotonic()
        result = {"ready": False, "identity_attested": False}
        try:
            status, payload = self.http("/readyz", allow_error=True)
            if not isinstance(payload, dict):
                raise ValueError("readiness payload must be an object")
            result.update(payload, http_status=status)
            if studio is None:
                studio = self.studio([])
            expected = (studio.get("pid"), studio.get("start_ticks"), studio.get("boot_id"), studio.get("exe_sha256"))
            actual = tuple(result.get(k) for k in ("pid", "start_ticks", "boot_id", "exe_sha256"))
            final_ticks = int((self.proc / str(studio.get("pid")) / "stat").read_text().rsplit(")", 1)[1].split()[19])
            managed = self.managed_launches.get((studio.get("pid"), studio.get("start_ticks")), {})
            frozen_hash = self.manifest.get("provenance", {}).get("studio_sha256")
            result["identity_attested"] = (all(v is not None for v in expected) and expected == actual
                                            and frozen_hash == studio.get("exe_sha256")
                                            and managed.get("source_run_id", managed.get("run_id")) == getattr(self, "source_run_id", self.run_id)
                                            and managed.get("launch_id") == result.get("launch_id")
                                            and managed.get("service_id") and managed.get("service_id") == result.get("service_id")
                                            and managed.get("exe_sha256") == result.get("exe_sha256")
                                            and final_ticks == studio.get("start_ticks")
                                            and result.get("run_id") == getattr(self, "source_run_id", self.run_id)
                                            and (not getattr(self, "source_service_id", None) or result.get("service_id") == self.source_service_id))
            if status != 200:
                result["ready"] = False
            if result.get("ready"):
                def numeric(key):
                    value = result.get(key)
                    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
                fields = ("camera_generation", "camera_packets", "camera_events", "mono_us",
                          "last_packet_mono_us", "camera_last_event_mono_us", "freshness_ms")
                fresh = (all(numeric(key) for key in fields)
                         and all(result[key] > 0 for key in ("camera_generation", "camera_packets", "camera_events", "freshness_ms"))
                         and all(0 <= result["mono_us"] - result[key] <= result["freshness_ms"] * 1000
                                 for key in ("last_packet_mono_us", "camera_last_event_mono_us"))
                         and result.get("source_state") == "streaming")
                result["ready"] = fresh and result.get("identity_attested") is True
        except DeadlineReached:
            raise
        except Exception as exc:
            result.update(ready=False, error=error_text(exc))
        result.update(observed_epoch=time.time(), observed_elapsed_s=time.monotonic() - self.started_mono,
                      latency_ms=(time.monotonic() - began) * 1000)
        return result


    def lock_descriptors(self, pid, signature):
        """Match fdinfo's actual lock record, never merely an open lock file."""
        descriptors = []
        try:
            for info in (self.proc / str(pid) / "fdinfo").iterdir():
                try:
                    for line in info.read_text().splitlines():
                        if line.startswith("lock:"):
                            fields = line.split()[1:]
                            if len(fields) > 1 and tuple(fields[1:]) == signature:
                                descriptors.append(int(info.name))
                                break
                except (OSError, ValueError):
                    continue
        except OSError:
            pass
        return descriptors

    def lock_owner(self, fields, errors, field):
        # `flock 9` may exit after locking an inherited file description. Linux
        # keeps the departed child's PID in /proc/locks; the retaining wrapper's
        # fdinfo still contains the exact FLOCK record (including device/inode).
        reported_pid = int(fields[4])
        signature = tuple(fields[1:])
        cached = self.lock_owner_cache.get(signature)
        owner_pid = None
        descriptors = []
        if cached is not None:
            descriptors = self.lock_descriptors(cached, signature)
            if descriptors:
                owner_pid = cached
        if owner_pid is None and reported_pid > 0:
            descriptors = self.lock_descriptors(reported_pid, signature)
            if descriptors:
                owner_pid = reported_pid
                # A still-live flock helper also shares the wrapper's open file
                # description. Prefer that retaining parent when identifiable.
                try:
                    status = (self.proc / str(reported_pid) / "status").read_text()
                    parent_pid = int(re.search(r"^PPid:\s*(\d+)", status, re.M).group(1))
                    parent_cmd = (self.proc / str(parent_pid) / "cmdline").read_bytes()
                    parent_fds = self.lock_descriptors(parent_pid, signature)
                    if b"studio_yield" in parent_cmd and parent_fds:
                        owner_pid, descriptors = parent_pid, parent_fds
                except (OSError, AttributeError, ValueError):
                    pass
        if owner_pid is None:
            candidates = []
            try:
                for process in self.proc.iterdir():
                    if not process.name.isdigit():
                        continue
                    try:
                        command = (process / "cmdline").read_bytes()
                        candidates.append((b"studio_yield" not in command, int(process.name)))
                    except OSError:
                        continue
                # Inspect known wrappers first; an inherited Studio/sleep fd is
                # part of the same ownership, rather than an external claimant.
                for _, pid in sorted(candidates):
                    self.remaining()
                    descriptors = self.lock_descriptors(pid, signature)
                    if descriptors:
                        owner_pid = pid
                        break
            except DeadlineReached:
                raise
            except OSError as exc:
                errors.append({"field": field + ".owner_scan", "error": error_text(exc)})
        if owner_pid is None:
            errors.append({"field": field + ".owner", "error": "no readable fdinfo retains this FLOCK", "reported_pid": reported_pid})
            owner = {"pid": reported_pid, "command": None, "cmdline": None,
                     "exe": None, "start_ticks": None, "is_wrapper": False,
                     "is_studio": False, "ownership_resolved": False}
        else:
            self.lock_owner_cache[signature] = owner_pid
            # Bound the cache across many short external lock owners.
            if len(self.lock_owner_cache) > 128:
                self.lock_owner_cache = {signature: owner_pid}
            owner = self.identity(owner_pid, errors, field)
            owner["ownership_resolved"] = True
        owner.update(reported_pid=reported_pid, owner_source="fdinfo" if owner_pid is not None else "unresolved",
                     fds=descriptors, lock_id=fields[0].rstrip(":"), mode=fields[3], kind=fields[1])
        return owner

    def locks(self, errors):
        result = {}
        raw = self.attempt(errors, "locks.proc", lambda: (self.proc / "locks").read_text())
        for name, path in (("camera", self.args.camera_lock), ("timing", self.args.timing_lock)):
            entry = {"held": None, "holders": [], "waiters": [], "path": path, "error": None}
            result[name] = entry
            try:
                stat = Path(path).stat()
                if raw is None:
                    raise RuntimeError("/proc/locks unavailable")
                device = (os.major(stat.st_dev), os.minor(stat.st_dev), stat.st_ino)
                entry.update(held=False, device="{:x}:{:x}".format(device[0], device[1]), inode=device[2])
                for line in raw.splitlines():
                    fields = line.split()
                    waiter = len(fields) > 1 and fields[1] == "->"
                    if waiter:
                        fields.pop(1)
                    if len(fields) < 8 or fields[1] != "FLOCK":
                        continue
                    major, minor, inode = fields[5].split(":")
                    if (int(major, 16), int(minor, 16), int(inode)) != device:
                        continue
                    if waiter:
                        holder = self.identity(int(fields[4]), errors, "locks." + name)
                        holder.update(reported_pid=int(fields[4]), owner_source="proc_locks_waiter",
                                      lock_id=fields[0].rstrip(":"), mode=fields[3], kind=fields[1])
                    else:
                        holder = self.lock_owner(fields, errors, "locks." + name)
                    entry["waiters" if waiter else "holders"].append(holder)
                entry["held"] = bool(entry["holders"])
            except DeadlineReached:
                raise
            except FileNotFoundError:
                entry.update(held=False, error="lock path does not exist")
                errors.append({"field": "locks." + name, "error": entry["error"]})
            except Exception as exc:
                entry["error"] = error_text(exc)
                errors.append({"field": "locks." + name, "error": entry["error"]})
        return result

    def service(self, errors):
        result = {"MainPID": None, "NRestarts": None, "ActiveState": None}
        output = self.attempt(errors, "service", lambda: self.command(["systemctl", "show", "studio", "--property=MainPID,NRestarts,ActiveState", "--no-pager"])[0])
        if output is not None:
            values = dict(line.split("=", 1) for line in output.splitlines() if "=" in line)
            for key in result:
                result[key] = self.attempt(errors, "service." + key, lambda key=key: int(values[key]) if key != "ActiveState" else values[key])
        return result

    def kernel(self, errors):
        until = time.time()
        result = {"lines": [], "error": None, "since_epoch": self.kernel_since, "until_epoch": until}
        try:
            output, stderr = self.command(["journalctl", "-k", "--since=@{:.6f}".format(self.kernel_since), "--until=@{:.6f}".format(until), "--no-pager", "-o", "short-iso-precise"])
            if stderr:
                raise RuntimeError(stderr)
            if re.search(r"permission denied|not seeing messages|no journal files|failed to open", output, re.I):
                raise RuntimeError(output[:1000])
            for line in output.splitlines():
                if re.search(r"rp1|csi|genx|oom|error", line, re.I) and line not in self.kernel_seen:
                    result["lines"].append(line)
                    self.kernel_seen.add(line)
                    self.kernel_recent.append(line)
                    if len(self.kernel_recent) > 20000:
                        self.kernel_seen.discard(self.kernel_recent.popleft())
            self.kernel_since = until
        except DeadlineReached:
            raise
        except Exception as exc:
            result["error"] = error_text(exc)
            errors.append({"field": "kernel", "error": result["error"]})
        return result

    @staticmethod
    def event_metrics(state):
        counters, rates = {}, []
        aliases = ("ev_s", "event_rate_eps", "events_per_second", "events_per_sec", "events_s", "rate_eps", "eps", "event_rate", "event_rate_hz")

        def walk(value, path):
            if isinstance(value, dict):
                for key, child in value.items():
                    walk(child, path + [str(key)])
            elif isinstance(value, list):
                for index, child in enumerate(value):
                    walk(child, path + [str(index)])
            elif isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
                joined = ".".join(path)
                key = path[-1].lower() if path else ""
                lower = joined.lower()
                # Keep all numeric fields: ledger aliases such as `holes` and
                # `starved` must not vanish just because they lack `loss`.
                counters[joined] = value
                if key in aliases:
                    # Prefer the live meter over the transport/playback meter.
                    source_rank = 0 if lower == "meters.stats.ev_s" else 1 if lower == "meters.live.ev_s" else 2 if "live" in path else 3
                    rates.append((source_rank, aliases.index(key), len(path), joined, value))

        walk(state, [])
        rates.sort()
        return (rates[0][4] if rates else None), counters

    def snapshot(self):
        row = self.stamp("sample")
        errors = row["errors"] = []
        row["studio"] = self.studio(errors)
        row["service"] = self.service(errors)
        row["health"] = self.health()
        with self.health_lock:
            self.latest_health = row["health"]
            self.latest_health_at = time.monotonic()
        if row["health"]["error"]:
            errors.append({"field": "health", "error": row["health"]["error"]})
        for name in ("state", "sensor"):
            try:
                row[name] = self.http("/api/v1/" + name)[1]
            except DeadlineReached:
                raise
            except Exception as exc:
                row[name] = {"error": error_text(exc)}
                errors.append({"field": name, "error": row[name]["error"]})
        row["readiness"] = self.readiness(row["studio"])
        row["state_identity_attested"] = row["readiness"].get("identity_attested") is True
        row["event_rate_eps"], row["counters"] = self.event_metrics(row["state"])
        row["temperature_c"] = self.attempt(errors, "temperature_c", lambda: float(Path(self.args.temperature_path).read_text().strip()) / 1000)
        row["throttled"] = {"raw": None, "value": None}
        throttled = self.attempt(errors, "throttled", lambda: self.command(["vcgencmd", "get_throttled"])[0])
        if throttled is not None:
            row["throttled"]["raw"] = throttled
            row["throttled"]["value"] = self.attempt(errors, "throttled.value", lambda: int(re.search(r"0x[0-9a-f]+", throttled, re.I).group(), 16))
        row["disk"] = {"free_bytes": None, "total_bytes": None, "path": "/home"}
        disk = self.attempt(errors, "disk", lambda: shutil.disk_usage("/home"))
        if disk:
            row["disk"].update(free_bytes=disk.free, total_bytes=disk.total)
        row["memory"] = {"available_bytes": None, "free_bytes": None}
        memory = self.attempt(errors, "memory", lambda: (self.proc / "meminfo").read_text())
        if memory is not None:
            fields = dict(line.split(":", 1) for line in memory.splitlines() if ":" in line)
            for key, source in (("available_bytes", "MemAvailable"), ("free_bytes", "MemFree")):
                row["memory"][key] = self.attempt(errors, "memory." + key, lambda source=source: int(fields[source].split()[0]) * 1024)
        row["host_memory"] = self.host_memory(errors)
        row["kernel"] = self.kernel(errors)
        row["locks"] = self.locks(errors)
        self.emit(row)

    def acquire(self, source):
        self.acquisitions = getattr(self, "acquisitions", {})
        self.acquisitions[source] = self.acquisitions.get(source, 0) + 1
        return {"seq": self.acquisitions[source], "mono_ns": time.monotonic_ns()}

    def host_memory(self, errors):
        result = {}
        meminfo = self.attempt(errors, "host_memory.meminfo", lambda: (self.proc / "meminfo").read_text())
        if meminfo is not None:
            result["acquired"] = self.acquire("host_memory")
        if meminfo is not None:
            fields = dict(line.split(":", 1) for line in meminfo.splitlines() if ":" in line)
            for key, source in (("swap_total_bytes", "SwapTotal"), ("swap_free_bytes", "SwapFree")):
                result[key] = self.attempt(errors, "host_memory." + key, lambda source=source: int(fields[source].split()[0]) * 1024)
        vmstat = self.attempt(errors, "host_memory.vmstat", lambda: dict(line.split() for line in (self.proc / "vmstat").read_text().splitlines()))
        if vmstat is not None:
            for key in ("pswpin", "pswpout"):
                result[key] = self.attempt(errors, "host_memory." + key, lambda key=key: int(vmstat[key]))
        def pressure():
            values = {}
            for line in (self.proc / "pressure" / "memory").read_text().splitlines():
                kind, *pairs = line.split()
                fields = dict(pair.split("=") for pair in pairs)
                values.update({"psi_" + kind + "_avg10": float(fields["avg10"]), "psi_" + kind + "_total_us": int(fields["total"])})
            return values
        result.update(self.attempt(errors, "host_memory.pressure", pressure) or {})
        owners, owned = [], 0
        scan = {"complete": True, "deadline_hit": False, "scanned": 0, "vanished": 0, "unreadable": 0,
                "owners": 0, "omitted_owners": 0, "errors": []}
        deadline = time.monotonic() + SWAP_SCAN_SECONDS
        for path in self.proc.glob("[0-9]*/status"):
            if time.monotonic() > deadline:
                scan.update(complete=False, deadline_hit=True)
                break
            scan["scanned"] += 1
            try:
                fields = dict(line.split(":", 1) for line in path.read_text().splitlines() if ":" in line)
                swap = int(fields.get("VmSwap", "0 kB").split()[0]) * 1024
            except (FileNotFoundError, ProcessLookupError):
                scan["vanished"] += 1
                continue
            except (OSError, ValueError) as exc:
                scan.update(complete=False, unreadable=scan["unreadable"] + 1)
                if len(scan["errors"]) < 5:
                    scan["errors"].append({"pid": path.parent.name, "error": error_text(exc)})
                continue
            if swap:
                scan["owners"] += 1
                owned += swap
                item = (swap, int(path.parent.name), fields.get("Name", "").strip())
                if len(owners) < SWAP_OWNERS_KEPT:
                    heapq.heappush(owners, item)
                elif item > owners[0]:
                    heapq.heapreplace(owners, item)
        scan["omitted_owners"] = scan["owners"] - len(owners)
        result["swap_owners"] = [{"pid": pid, "name": name, "swap_bytes": swap} for swap, pid, name in sorted(owners, reverse=True)]
        result["swap_owned_bytes"] = owned
        result["swap_scan"] = scan
        return result

    def sample_loop(self):
        next_sample = self.started_mono
        while not self.stop.is_set():
            try:
                self.remaining()
                if time.monotonic() < next_sample:
                    self.stop.wait(min(next_sample - time.monotonic(), self.remaining()))
                    continue
                try:
                    self.snapshot()
                except DeadlineReached:
                    break
                except Exception as exc:
                    row = self.stamp("sample")
                    row["errors"] = [{"field": "sampler.snapshot", "error": error_text(exc)}]
                    self.emit(row)
                next_sample += self.args.interval_seconds
                if next_sample < time.monotonic():
                    next_sample += (math.floor((time.monotonic() - next_sample) / self.args.interval_seconds) + 1) * self.args.interval_seconds
            except DeadlineReached:
                break

    def wrapper_lines(self, errors):
        try:
            stat = self.wrapper_log.stat()
            key = (stat.st_dev, stat.st_ino)
            if key != self.wrapper_key or stat.st_size < self.wrapper_offset:
                self.wrapper_offset = 0
                self.wrapper_partial = b""
                self.wrapper_key = key
            with self.wrapper_log.open("rb") as stream:
                stream.seek(self.wrapper_offset)
                chunk = stream.read(1024 * 1024)
                self.wrapper_offset = stream.tell()
            lines = (self.wrapper_partial + chunk).split(b"\n")
            self.wrapper_partial = lines.pop()
            if len(self.wrapper_partial) > 1024 * 1024:
                errors.append({"field": "wrapper.log", "error": "unterminated log line exceeds 1 MiB"})
                self.wrapper_partial = b""
            for line in lines:
                raw = line.decode("utf-8", "replace").rstrip("\r")
                try:
                    receipt = json.loads(raw)
                except ValueError:
                    receipt = None
                if isinstance(receipt, dict) and receipt.get("event"):
                    row = self.lifecycle_row(receipt)
                    key = (row.get("pid"), row.get("start_ticks"))
                    if row.get("event") == "launch":
                        self.managed_launches[key] = row
                    elif row.get("event") == "child_exit":
                        self.managed_launches.pop(key, None)
                    self.emit(row)
                elif re.search(r"starting Studio|stopping Studio", raw, re.I):
                    row = self.stamp("wrapper")
                    row.update(raw=raw, path=str(self.wrapper_log), event="starting" if re.search(r"starting Studio", raw, re.I) else "stopping")
                    self.emit(row)

        except Exception as exc:
            errors.append({"field": "wrapper.log", "error": error_text(exc)})

    @staticmethod
    def lock_signature(locks):
        return tuple((name, lock["held"], lock["error"],
                      tuple((entry["pid"], entry["start_ticks"], entry["is_wrapper"], entry["is_studio"]) for entry in lock["holders"]),
                      tuple((entry["pid"], entry["start_ticks"]) for entry in lock["waiters"]))
                     for name, lock in sorted(locks.items()))

    def monitor_loop(self):
        previous_signature = None
        previous_health = None
        previous_external = None
        previous_errors = None
        pending_release = None
        next_tick = self.started_mono
        health = None
        consumed_health_at = -1.0
        last_external_held = None
        last_unhealthy = None
        previous_tick = None
        previous_readiness = None
        last_not_ready = None
        previous_ready_identity = None
        yield_from_identity = None
        while not self.stop.is_set():
            try:
                self.remaining()
                if time.monotonic() < next_tick:
                    self.stop.wait(min(next_tick - time.monotonic(), self.remaining()))
                    continue
                errors = []
                row = self.stamp("transition")
                self.wrapper_lines(errors)
                locks = self.locks(errors)
                studio = self.studio(errors)
                pid, start_ticks = studio.get("pid"), studio.get("start_ticks")
                readiness = self.readiness(studio)
                ready_signature = (readiness.get("ready"), readiness.get("identity_attested"), readiness.get("camera_generation"), readiness.get("launch_id"))
                signature = (self.lock_signature(locks), pid, start_ticks)
                camera = locks["camera"]
                external = None if camera["held"] is None or any(not holder.get("ownership_resolved", True) for holder in camera["holders"]) else any(not holder["is_wrapper"] and not holder["is_studio"] for holder in camera["holders"])
                row["poll_gap_s"] = None if previous_tick is None else row["elapsed_s"] - previous_tick
                reasons = []
                if previous_signature is None:
                    reasons.append("initial")
                elif signature != previous_signature:
                    reasons.append("locks_or_studio_changed")
                if ready_signature != previous_readiness:
                    reasons.append("camera_readiness_changed")
                if external is True and previous_external is not True:
                    yield_from_identity = previous_ready_identity
                if not readiness.get("ready") or not readiness.get("identity_attested"):
                    last_not_ready = {"epoch": readiness["observed_epoch"], "elapsed_s": readiness["observed_elapsed_s"]}
                if previous_external is True and external is False:
                    pending_release = {"ts": row["ts"], "epoch": row["epoch"], "elapsed_s": row["elapsed_s"]}
                    if yield_from_identity is not None:
                        pending_release.update(previous_launch_id=yield_from_identity[0], previous_generation=yield_from_identity[1])
                    if last_external_held is not None:
                        pending_release.update(last_held_epoch=last_external_held["epoch"],
                                               last_held_elapsed_s=last_external_held["elapsed_s"],
                                               poll_gap_s=row["elapsed_s"] - last_external_held["elapsed_s"])
                    reasons.append("external_camera_released")
                    row["external_release"] = dict(pending_release)
                if pending_release and external is True:
                    reasons.append("recovery_interrupted_by_lock")
                    row["interrupted_release"] = pending_release
                    pending_release = None
                with self.health_lock:
                    recent_health = self.latest_health
                    recent_health_at = self.latest_health_at
                if recent_health is not None and recent_health_at > consumed_health_at:
                    health = recent_health
                    consumed_health_at = recent_health_at
                if signature != previous_signature or health is None or not health["ok"] or pending_release:
                    health = self.health()
                health_signature = (health["ok"], health["status"], health["error"])
                if not health["ok"]:
                    last_unhealthy = {"epoch": health["observed_epoch"], "elapsed_s": health["observed_elapsed_s"]}
                if previous_health is not None and health_signature != previous_health:
                    reasons.append("health_changed")
                if pending_release and row["elapsed_s"] > pending_release["elapsed_s"] + 30 and not pending_release.get("deadline_observed"):
                    pending_release["deadline_observed"] = True
                    reasons.append("recovery_deadline_observed")
                resumed_generation = (not pending_release or not pending_release.get("previous_launch_id")
                                      or readiness.get("launch_id") != pending_release["previous_launch_id"]
                                      or (readiness.get("camera_generation") or 0) > (pending_release.get("previous_generation") or 0))
                if pending_release and health["ok"] and readiness.get("ready") and readiness.get("identity_attested") and resumed_generation:
                    recovered = self.stamp("transition")
                    row["camera_recovery"] = {"ts": recovered["ts"], "epoch": readiness["observed_epoch"], "elapsed_s": readiness["observed_elapsed_s"],
                                               "generation": readiness.get("camera_generation"), "packets": readiness.get("camera_packets")}
                    if last_not_ready is not None:
                        row["camera_recovery"].update(last_not_ready_epoch=last_not_ready["epoch"], last_not_ready_elapsed_s=last_not_ready["elapsed_s"])
                    row["healthy_recovery"] = {"ts": recovered["ts"], "epoch": recovered["epoch"], "elapsed_s": recovered["elapsed_s"]}
                    if last_unhealthy is not None:
                        row["healthy_recovery"].update(last_unhealthy_epoch=last_unhealthy["epoch"],
                                                       last_unhealthy_elapsed_s=last_unhealthy["elapsed_s"])
                    row["external_release"] = pending_release
                    row["recovery_s"] = recovered["elapsed_s"] - pending_release["elapsed_s"]
                    if "last_held_elapsed_s" in pending_release:
                        row["recovery_s_upper"] = recovered["elapsed_s"] - pending_release["last_held_elapsed_s"]
                    reasons.append("camera_recovery")
                    pending_release = None
                if health["error"]:
                    errors.append({"field": "health", "error": health["error"]})
                self.wrapper_lines(errors)
                error_signature = tuple((error["field"], error["error"]) for error in errors)
                if error_signature != previous_errors and previous_errors is not None:
                    reasons.append("monitor_errors_changed")
                if reasons:
                    row.update(reason=reasons, locks=locks, studio=studio, studio_pid=pid, studio_start_ticks=start_ticks,
                               studio_boot_id=self.boot_id, readiness=readiness, health=health, camera_external_held=external,
                               recovery_pending=pending_release, errors=errors)
                    self.emit(row)
                previous_signature, previous_health = signature, health_signature
                previous_external, previous_errors = external, error_signature
                previous_tick = row["elapsed_s"]
                previous_readiness = ready_signature
                if external is False and readiness.get("ready") and readiness.get("identity_attested"):
                    previous_ready_identity = (readiness.get("launch_id"), readiness.get("camera_generation"))
                if external is True:
                    last_external_held = {"epoch": row["epoch"], "elapsed_s": row["elapsed_s"]}
                next_tick += self.args.transition_interval_seconds
                if next_tick < time.monotonic():
                    next_tick += (math.floor((time.monotonic() - next_tick) / self.args.transition_interval_seconds) + 1) * self.args.transition_interval_seconds
            except DeadlineReached:
                break
            except Exception as exc:
                row = self.stamp("transition")
                row.update(reason=["monitor_error"], errors=[{"field": "sampler.monitor", "error": error_text(exc)}])
                self.emit(row)
                self.stop.wait(min(self.args.transition_interval_seconds, max(0, self.deadline - time.monotonic())))

    def run(self):
        done_path = self.output.parent / "sampler.complete.json"
        # A previous run's DONE marker must never describe this active run.
        if done_path.exists():
            done_path.unlink()
        meta = {"type": "sampler_meta", "schema_version": 2, "run_id": self.run_id,
                "sampler_pid": os.getpid(), "pid": os.getpid(), "started_epoch": self.started_epoch,
                "deadline_epoch": self.deadline_epoch, "started_utc": utc(self.started_epoch),
                "deadline_utc": utc(self.deadline_epoch), "start_utc": utc(self.started_epoch),
                "end_utc": utc(self.deadline_epoch), "duration_seconds": self.args.duration_seconds,
                "interval_seconds": self.args.interval_seconds,
                "transition_interval_seconds": self.args.transition_interval_seconds,
                "output": str(self.output), "command": [sys.executable] + sys.argv,
                "wrapper_log": str(self.wrapper_log), "base_url": self.args.base_url,
                "manifest": str(Path(self.args.manifest).resolve()) if self.args.manifest else None,
                "memory_policy": self.manifest.get("memory_policy", {}),
                "provenance": self.manifest.get("provenance", {}), "workload_id": self.args.workload_id,
                "boot_id": self.boot_id, "studio_run_id": self.source_run_id,
                "studio_service_id": self.source_service_id}
        atomic_json(self.output.parent / "sampler.meta.json", meta)
        for baseline in self.baseline_receipts:
            self.emit(baseline)
        worker = threading.Thread(target=self.sample_loop, name="minute-sampler", daemon=True)
        worker.start()
        try:
            self.monitor_loop()
        finally:
            self.stop.set()
            worker.join(timeout=max(2.0, self.args.http_timeout_seconds + 1.0))
            with self.write_lock:
                os.fsync(self.fd)
                os.close(self.fd)
            done = dict(meta, type="sampler_done", finished_epoch=time.time(),
                        elapsed_s=time.monotonic() - self.started_mono, reason=self.stop_reason,
                        rows=dict(self.row_counts), write_errors=self.write_errors,
                        sample_worker_stopped=not worker.is_alive())
            done["finished_utc"] = utc(done["finished_epoch"])
            done["completed"] = self.stop_reason == "deadline" and not worker.is_alive() and not self.write_errors
            atomic_json(done_path, done)
        return 0 if done["completed"] else 1


def arguments():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", required=True)
    parser.add_argument("--duration-seconds", type=float, default=86400)
    parser.add_argument("--interval-seconds", type=float, default=60)
    parser.add_argument("--transition-interval-seconds", type=float, default=1)
    parser.add_argument("--base-url", default="http://127.0.0.1:8070")
    parser.add_argument("--http-timeout-seconds", type=float, default=0.6)
    parser.add_argument("--studio-dir", default=os.environ.get("STUDIO_DIR", "~/.local/share/openevent-studio"))
    parser.add_argument("--wrapper-log")
    parser.add_argument("--run-id")
    parser.add_argument("--manifest", help="frozen predeclared run policy and executable provenance JSON")
    parser.add_argument("--workload-id", help="predeclared workload identity for resource comparison")
    parser.add_argument("--proc-root", default="/proc")
    parser.add_argument("--camera-lock", default="/tmp/genx_camera.lock")
    parser.add_argument("--timing-lock", default="/tmp/pi_timing.lock")
    parser.add_argument("--temperature-path", default="/sys/class/thermal/thermal_zone0/temp")
    args = parser.parse_args()
    for name in ("duration_seconds", "interval_seconds", "transition_interval_seconds", "http_timeout_seconds"):
        if not math.isfinite(getattr(args, name)) or getattr(args, name) <= 0:
            parser.error("--{} must be a finite positive number".format(name.replace("_", "-")))
    return args


def main():
    sampler = Sampler(arguments())

    def interrupted(signum, _frame):
        sampler.stop_reason = "signal_{}".format(signum)
        sampler.stop.set()

    for name in ("SIGTERM", "SIGINT"):
        if hasattr(signal, name):
            signal.signal(getattr(signal, name), interrupted)
    return sampler.run()


if __name__ == "__main__":
    raise SystemExit(main())
