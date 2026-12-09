#!/usr/bin/env python3
"""Deterministic controller tests. Never access a camera, systemd or a Pi.

On Windows, test scratch remains in TEMP for inspection.
The final stderr JSON lists its paths; Linux removes its own test scratch.
"""
import copy
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import textwrap
import time
import unittest
from unittest import mock

import rerun_soak as soak

LEFTOVERS = []


class FrozenFixture(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp(prefix="studio-soak-rerun-")).resolve()
        if os.name == "nt":
            LEFTOVERS.append(str(self.root))
        else:
            self.addCleanup(shutil.rmtree, self.root)
        config = {"show": "ExecStart=/approved/studio_yield.sh\n", "cat": "[Service]\nExecStart=/approved/studio_yield.sh\n"}
        artifacts = {}
        for name in soak.ARTIFACTS:
            path = self.root / name
            path.write_bytes((name + " frozen artifact\n").encode())
            artifacts[name] = {"path": str(path.resolve()), "sha256": soak.sha256(path)}
        approval = {"deployment_approved": True, "source_commit": "a242508",
                    "studio_run_id": "manual", "studio_service_id": "manual",
                    "artifacts": {name: artifacts[name] for name in ("studio", "wrapper", "wrapper_python", "cli", "memcap")}}
        approval_path = self.root / "approved-deployment.json"
        soak.atomic_json(approval_path, approval)
        self.m = {"schema_version": 1, "run_id": "deterministic-fixture", "declared_epoch": 1,
                  "deployment_approved": True, "deployment_receipt": {"path": str(approval_path), "sha256": soak.sha256(approval_path)},
                  "duration_seconds": 86400, "schedule": soak.schedule(), "artifacts": artifacts,
                  "checkpoint_delivery": soak.delivery_policy("http://127.0.0.1:8765/soak/deterministic-fixture", "deterministic-fixture"),
                  "launcher": soak.launcher_policy(self.root, sys.executable, soak.sha256(sys.executable)),
                  "admission": {"same_workload_seconds": 180, "min_process_age_s": 180},
                  "studio_run_id": "manual", "studio_service_id": "manual",
                  "memory_policy": soak.memory_policy(1),
                  "provenance": {"source_commit": "a242508", "executable_sha256": artifacts["cli"]["sha256"],
                                 "studio_sha256": artifacts["studio"]["sha256"]},
                  "service": {"name": "studio", "effective_config": config},
                  "locks": {"owner": "/tmp/pi_soak_owner.lock", "camera": "/tmp/genx_camera.lock", "timing": "/tmp/pi_timing.lock", "wait_s": 5400},
                  "observer": {"interval_s": 60, "transition_interval_s": 1, "base_url": "http://127.0.0.1:8070"},
                  "workload": {"id": soak.WORKLOAD, "scene": "live camera, normal unchanged scene",
                               "request_path": "/api/v1/state", "request_interval_s": 10, "websocket_clients": 0,
                               "browser_clients": 0, "unscheduled_jobs_allowed": False},
                  "lifecycle_log": str(self.root / "lifecycle.jsonl")}
        self.manifest_path = self.root / "manifest.json"
        soak.atomic_json(self.manifest_path, self.m)

    def controller(self):
        return soak.Controller(self.manifest_path)

    def holder(self, pid=100, ancestors=None, waiting=False):
        return {"lock": "camera", "pid": pid, "ancestors": ancestors or [],
                "waiting": waiting, "process": {"pid": pid, "start_ticks": 123}}

    def scenario(self):
        return {"effective_config": self.m["service"]["effective_config"],
                "snapshots": [{"service_pid": 100, "locks": [self.holder()]}],
                "primary_started_s": 7206, "primary_ended_s": 10808}

    def subprocess_scenario(self, scenario):
        scenario_path = self.root / "scenario.json"
        soak.atomic_json(scenario_path, scenario)
        return subprocess.run([sys.executable, "-B", str(Path(soak.__file__).resolve()), "dry-run",
                               "--manifest", str(self.manifest_path), "--scenario", str(scenario_path)],
                              text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=20)

    def test_default_schedule_and_policy_are_frozen(self):
        soak.validate_manifest(self.m, now=2)
        self.assertEqual([entry["at_s"] for entry in self.m["schedule"]], [7200, 36000, 54000, 72000])
        self.assertEqual(self.m["memory_policy"]["rss_budget_bytes"], 536870912)
        self.assertEqual(self.m["memory_policy"]["rss_base_bytes"], 280870912)
        self.assertEqual(self.m["memory_policy"]["leak_rule"],
                         "retained_growth_net_of_measured_resident_capacity_within_first_quiet_hour_aa_band")
        self.assertEqual(self.m["memory_policy"]["band_floor_bytes"], 2_000_000)
        self.assertEqual((self.m["memory_policy"]["calibration_seconds"], self.m["memory_policy"]["min_aa_pairs"]), (3600, 5))
        self.assertEqual(self.m["memory_policy"]["acceptance"], "observed_memory_stability")
        self.assertEqual(self.m["memory_policy"]["require"], ["studio_memory", "studio_smaps", "acquisition", "memory_lock",
                                                             "input_history", "host_pressure", "host_swap", "swap_traffic",
                                                             "swap_owners"])
        self.assertEqual(self.m["memory_policy"]["record_when_present"], ["capacity_meters"])

    def test_refuse_marker_blocks_the_next_soak(self):
        with tempfile.TemporaryDirectory() as scratch:
            marker, dirty = Path(scratch) / "changing_scene.REFUSE", Path(scratch) / "changing_scene.DIRTY"
            soak.refuse_if_marked(marker, dirty)
            marker.write_text("bias_diff_on not restored\n")
            with self.assertRaisesRegex(soak.Incomplete, "REFUSE.*bias_diff_on not restored"):
                soak.refuse_if_marked(marker, dirty)

    def test_dirty_marker_left_by_a_killed_diagnostic_blocks_the_next_soak(self):
        with tempfile.TemporaryDirectory() as scratch:
            marker, dirty = Path(scratch) / "changing_scene.REFUSE", Path(scratch) / "changing_scene.DIRTY"
            dirty.write_text("pid 77 started mutating at 2026-10-28T16:00:00Z; saved bias_diff_on=10\n")
            with self.assertRaisesRegex(soak.Incomplete, r"DIRTY.*never confirmed.*saved bias_diff_on=10"):
                soak.refuse_if_marked(marker, dirty)
            marker.write_text("biases not restored\n")
            with self.assertRaisesRegex(soak.Incomplete, "REFUSE.*DIRTY"):
                soak.refuse_if_marked(marker, dirty)

    def test_default_capture_envelope_fits_supervisor_admission_budget(self):
        capture = soak.schedule()[0]
        # Exercise the actual default first: the original7200s capture reaches
        # this assertion with a7320s exclusive envelope and fails before mocks.
        self.assertLess(capture["latest_end_s"] - capture["at_s"], 5400)
        soak.validate_schedule(soak.schedule())
        legacy = copy.deepcopy(soak.schedule())
        legacy[0].update(duration_s=7200, latest_end_s=14520)
        with self.assertRaisesRegex(soak.Incomplete, "supervisor admission"):
            soak.validate_schedule(legacy)

    def test_schedule_budget_includes_pilot_and_exclusive_overhead(self):
        for duration, envelope in ((5399, 5399), (5300, 5400), (7200, 7320)):
            changed = copy.deepcopy(soak.schedule())
            changed[0].update(duration_s=duration, latest_end_s=7200 + envelope)
            with self.subTest(duration=duration, envelope=envelope), self.assertRaises(soak.Incomplete):
                soak.validate_schedule(changed)

    def test_malformed_schedule_fails_before_launch(self):
        for mutation in (None, [], [{"id": "cli"}], [{**self.m["schedule"][0], "duration_s": 60}, *self.m["schedule"][1:]]):
            with self.subTest(mutation=mutation):
                changed = copy.deepcopy(self.m)
                changed["schedule"] = mutation
                with self.assertRaises(soak.Incomplete):
                    soak.validate_manifest(changed)

    def test_missing_expected_product_hash_fails(self):
        del self.m["artifacts"]["studio"]["sha256"]
        with self.assertRaises(soak.Incomplete):
            soak.validate_manifest(self.m)

    def test_no_approval_or_future_declaration_fails(self):
        for field, value in (("deployment_approved", False), ("declared_epoch", 1000)):
            changed = copy.deepcopy(self.m)
            changed[field] = value
            with self.assertRaises(soak.Incomplete):
                soak.validate_manifest(changed, now=2)

    def test_memory_threshold_cannot_be_loosened(self):
        self.m["memory_policy"]["band_floor_bytes"] = 20_000_000
        with self.assertRaises(soak.Incomplete):
            soak.validate_manifest(self.m)

    def test_initial_process_age_is_kernel_attested(self):
        self.assertEqual(soak.process_age_seconds(10000, 280, 100), 180)
        with self.assertRaises(soak.Incomplete):
            soak.process_age_seconds(30000, 280, 100)
        self.m["admission"]["min_process_age_s"] = 0
        with self.assertRaises(soak.Incomplete):
            soak.validate_manifest(self.m)

    def test_workload_cannot_add_browser_or_unscheduled_jobs(self):
        for key in ("browser_clients", "unscheduled_jobs_allowed"):
            changed = copy.deepcopy(self.m)
            changed["workload"][key] = 1
            with self.assertRaises(soak.Incomplete):
                soak.validate_manifest(changed)

    def test_actual_artifact_mutation_fails_attestation(self):
        controller = self.controller()
        Path(self.m["artifacts"]["studio"]["path"]).write_text("old deployed binary")
        with self.assertRaisesRegex(soak.Incomplete, "artifact mutation"):
            controller.attest(self.m["service"]["effective_config"])

    def test_manifest_mutation_after_start_fails(self):
        controller = self.controller()
        self.manifest_path.write_text(self.manifest_path.read_text() + "\n")
        with self.assertRaisesRegex(soak.Incomplete, "manifest mutated"):
            controller.attest(self.m["service"]["effective_config"])

    def test_effective_service_configuration_mutation_fails(self):
        with self.assertRaisesRegex(soak.Incomplete, "configuration changed"):
            self.controller().attest({"show": "old wrapper", "cat": "old service"})

    def test_approval_mutation_fails(self):
        Path(self.m["deployment_receipt"]["path"]).write_text("{}")
        with self.assertRaisesRegex(soak.Incomplete, "receipt changed"):
            self.controller().attest(self.m["service"]["effective_config"])

    def test_service_holder_and_descendant_are_authorized(self):
        soak.authorized_snapshot({"service_pid": 100, "locks": [self.holder(), self.holder(101, [100])]}, None)

    def test_only_active_frozen_worker_is_authorized(self):
        snapshot = {"service_pid": 100, "locks": [self.holder(200), self.holder(201, [200])]}
        soak.authorized_snapshot(snapshot, active_worker=200)
        with self.assertRaises(soak.Incomplete):
            soak.authorized_snapshot(snapshot, active_worker=None)

    def test_unexpected_holder_invalidates_exposure(self):
        controller = self.controller()
        with self.assertRaisesRegex(soak.Incomplete, "unexpected camera holder"):
            controller.inspect({"service_pid": 100, "locks": [self.holder(999)]})

    def test_unexpected_waiter_invalidates_before_acquisition(self):
        with self.assertRaisesRegex(soak.Incomplete, "unexpected camera waiter"):
            soak.authorized_snapshot({"service_pid": 100, "locks": [self.holder(999, waiting=True)]})

    def test_unknown_holder_fails_closed(self):
        row = self.holder(-1)
        row["process"] = None
        with self.assertRaises(soak.Incomplete):
            soak.authorized_snapshot({"service_pid": 100, "locks": [row]})

    def test_existing_build_without_locks_is_rejected_at_admission(self):
        row = {"pid": 900, "start_ticks": 2, "uid": 1000, "exe": "/usr/bin/cargo", "cmdline": "cargo build -j3"}
        self.assertEqual(soak.unscheduled_processes([row], 1000, set()), [row])
        other_user = {**row, "uid": 0}
        self.assertEqual(soak.unscheduled_processes([other_user], 1000, set()), [other_user])

    def test_existing_arbitrary_python_user_job_is_rejected(self):
        row = {"pid": 900, "start_ticks": 2, "uid": 1000, "exe": "/usr/bin/python3", "cmdline": "python3 arbitrary_work.py"}
        self.assertEqual(soak.unscheduled_processes([row], 1000, set()), [row])
        self.assertEqual(soak.unscheduled_processes([row], 1000, {900}), [])

    def test_only_existing_system_daemon_identity_is_allowed(self):
        row = {"pid": 900, "start_ticks": 2, "uid": 1000, "exe": "/usr/bin/pipewire", "cmdline": "pipewire"}
        self.assertEqual(soak.unscheduled_processes([row], 1000, set()), [])
        self.assertEqual(soak.unscheduled_processes([row], 1000, set(), {(900, 2)}), [])
        self.assertEqual(soak.unscheduled_processes([row], 1000, set(), {(900, 1)}), [row])

    def test_wrapper_replacement_requires_review(self):
        controller = self.controller()
        controller.inspect({"service_pid": 100, "locks": []})
        with self.assertRaisesRegex(soak.Incomplete, "wrapper PID changed"):
            controller.inspect({"service_pid": 101, "locks": []})

    def wrapper(self, pid, argv=None):
        argv = argv or ["python3", "/opt/openevent-studio/studio_yield.py", "--port", "8070"]
        return {"pid": pid, "ppid": 1, "start_ticks": pid, "uid": 1000, "exe": "/usr/bin/python3.11",
                "argv": argv, "cmdline": " ".join(argv)}

    def studio(self, pid, ppid):
        argv = ["/opt/openevent-studio/event-vision-sdk-studio", "--port", "8070"]
        return {"pid": pid, "ppid": ppid, "start_ticks": pid, "uid": 1000, "exe": argv[0],
                "argv": argv, "cmdline": " ".join(argv)}

    def restart_fixture(self, new_wrapper):
        rows = {100: self.wrapper(100), 101: new_wrapper}
        invocation = "0123456789abcdef0123456789abcdef"
        patches = [mock.patch.object(soak, "process", lambda pid: rows.get(pid)),
                   mock.patch.object(soak, "service_config", lambda: self.m["service"]["effective_config"]),
                   mock.patch.object(soak, "command_output", lambda argv: invocation + "\n")]
        for item in patches:
            item.start()
            self.addCleanup(item.stop)
        return invocation

    def test_planted_service_restart_and_exiting_studio_pass(self):
        controller = self.controller()
        invocation = self.restart_fixture(self.wrapper(101))
        controller.inspect({"service_pid": 100, "locks": [self.holder(100)]})
        controller.inspect({"service_pid": 101, "locks": [self.holder(101)]})
        self.assertEqual((controller.service_pid, controller.service_id), (101, invocation))
        rows = [json.loads(line) for line in (self.root / "rerun.events.jsonl").read_text().splitlines()]
        self.assertEqual([row["type"] for row in rows], ["service_rebind"])
        incident = [self.wrapper(2106818), self.studio(2184309, 2106818)]
        gone = lambda pid, ancestor: False
        authorized = soak.authorized_inventory(incident, 2120290, 2106818, set(), descendant=gone)
        self.assertEqual(soak.unscheduled_processes(incident, 1000, authorized), [])
        after = [self.wrapper(101), self.studio(555, 101), self.studio(444, 100)]
        authorized = soak.authorized_inventory(after, 300, controller.service_roots | {controller.service_pid}, set(), descendant=gone)
        self.assertEqual(soak.unscheduled_processes(after, 1000, authorized), [])

    def test_planted_foreign_process_still_stops_the_run(self):
        controller = self.controller()
        self.restart_fixture(self.wrapper(101, ["python3", "/opt/other/studio_yield.py", "--port", "8070"]))
        controller.inspect({"service_pid": 100, "locks": []})
        with self.assertRaisesRegex(soak.Incomplete, "not the frozen Studio service: wrapper executable"):
            controller.inspect({"service_pid": 101, "locks": []})
        shell = {**self.wrapper(650, ["bash"]), "exe": "/usr/bin/bash"}
        rows = [self.wrapper(100), shell, self.studio(651, 650),
                {"pid": 900, "ppid": 650, "start_ticks": 9, "uid": 1000, "exe": "/usr/bin/cargo",
                 "argv": ["cargo", "build"], "cmdline": "cargo build"}]
        authorized = soak.authorized_inventory(rows, 300, {100}, set(), descendant=lambda pid, ancestor: False)
        self.assertEqual([row["pid"] for row in soak.unscheduled_processes(rows, 1000, authorized)], [650, 651, 900])

    @unittest.skipUnless(sys.platform.startswith("linux"), "real /proc exit race")
    def test_real_studio_exiting_between_inventory_and_ancestry_is_the_service(self):
        child = subprocess.Popen(["bash", "-c", "exec -a event-vision-sdk-studio sleep 30"])
        self.addCleanup(lambda: child.poll() is None and child.kill())
        deadline = time.monotonic() + 5
        while (soak.process(child.pid) or {}).get("cmdline", "").split(" ")[:1] != ["event-vision-sdk-studio"]:
            self.assertLess(time.monotonic(), deadline)
            time.sleep(0.01)
        rows = [soak.process(os.getpid()), soak.process(child.pid)]
        child.kill()
        child.wait()
        self.assertIsNone(soak.process(child.pid))
        authorized = soak.authorized_inventory(rows, -1, os.getpid(), set())
        self.assertEqual(soak.unscheduled_processes(rows, os.getuid(), authorized), [])
        live_walk = {row["pid"] for row in rows if soak.descendants_of(row["pid"], os.getpid())}
        self.assertEqual([row["pid"] for row in soak.unscheduled_processes(rows, os.getuid(), live_walk)], [child.pid])

    def test_primary_full_duration_fits_declared_overhead(self):
        soak.primary_window(self.m, 7206, 10808)
        soak.primary_window(self.m, 7320, 10920)

    def test_primary_out_of_window_is_incomplete(self):
        for start, end in ((7199, 10800), (7321, None), (7206, 10921), (7206, 7200)):
            with self.subTest(start=start, end=end), self.assertRaises(soak.Incomplete):
                soak.primary_window(self.m, start, end)

    def test_per_process_clock_recovery_uses_new_observed_event_progress(self):
        old = {"launch_id": "old", "camera_generation": 1, "camera_packets": 90000,
               "camera_events": 100000, "last_packet_mono_us": 3_600_000_000,
               "camera_last_event_mono_us": 3_600_000_000}
        first = {"launch_id": "new", "camera_generation": 1, "camera_packets": 10,
                 "camera_events": 20, "last_packet_mono_us": 500000, "camera_last_event_mono_us": 500000}
        next_row = {**first, "camera_packets": 11, "camera_events": 22,
                    "last_packet_mono_us": 750000, "camera_last_event_mono_us": 750000}
        self.assertTrue(soak.recovery_observation(first, next_row, old))
        self.assertFalse(soak.recovery_observation(None, next_row, old))
        self.assertFalse(soak.recovery_observation(first, first, old))
        self.assertFalse(soak.recovery_observation(first, next_row, next_row))
        self.assertFalse(soak.recovery_observation(first, {**next_row, "camera_events": 20}, old))

    def test_unlock_bounds_keep_literal_30s_deadline(self):
        release = {"camera_unlock_before_monotonic_s": 1000, "camera_unlock_after_monotonic_s": 1000.01}
        self.assertEqual(soak.recovery_bounds(release, 1029.9)["verdict"], "pass")
        self.assertEqual(soak.recovery_bounds(release, 1030.005)["verdict"], "unverified")
        self.assertEqual(soak.recovery_bounds(release, 1031)["verdict"], "unverified")
        self.assertEqual(soak.recovery_bounds(release, 1040, 1030.02)["verdict"], "fail")
        self.assertEqual(soak.recovery_bounds(release, 1040, 1030.005)["verdict"], "unverified")

    @unittest.skipUnless(sys.platform.startswith("linux"), "Linux inherited OFD integration")
    def test_actual_inherited_ofds_release_timing_then_camera_with_bounds(self):
        import fcntl
        m = copy.deepcopy(self.m)
        handles = []
        try:
            for name in ("camera", "timing"):
                path = self.root / (name + ".lock")
                m["locks"][name] = str(path)
                handle = path.open("a+")
                handles.append(handle)
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            release = soak.explicit_unlock(self.root, m, "cli", soak.Receipt(self.root, m["run_id"]))
            self.assertEqual([row["lock"] for row in release["locks"]], ["timing", "camera"])
            self.assertLessEqual(release["camera_unlock_before_monotonic_s"], release["camera_unlock_after_monotonic_s"])
            for name in ("camera", "timing"):
                with Path(m["locks"][name]).open("a+") as probe:
                    fcntl.flock(probe, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    fcntl.flock(probe, fcntl.LOCK_UN)
        finally:
            for handle in handles:
                handle.close()

    def ready_response(self, **changes):
        return {"ready": True, "pid": 101, "start_ticks": 123, "launch_id": "new",
                "run_id": "manual", "service_id": "manual",
                "exe_sha256": self.m["artifacts"]["studio"]["sha256"], "camera_generation": 1,
                "camera_packets": 10, "camera_events": 20, "last_packet_mono_us": 100000,
                "camera_last_event_mono_us": 100000, "mono_us": 110000, "source_state": "streaming", **changes}

    def read_ready(self, row):
        controller = self.controller()
        controller.service_pid = 100
        with mock.patch.object(soak.urllib.request, "urlopen", return_value=io.BytesIO(json.dumps(row).encode())), \
             mock.patch.object(soak, "process", return_value={"pid": 101, "start_ticks": 123}), \
             mock.patch.object(soak, "sha256", return_value=self.m["artifacts"]["studio"]["sha256"]), \
             mock.patch.object(soak, "descendants_of", return_value=True):
            return controller.ready()

    def test_authoritative_readiness_accepts_fresh_events(self):
        self.assertTrue(self.read_ready(self.ready_response())["ready"])

    def test_wrong_source_run_identity_is_rejected(self):
        with self.assertRaisesRegex(soak.Incomplete, "source run/service identity"):
            self.read_ready(self.ready_response(run_id="different-deployment"))

    def test_authoritative_not_ready_supplies_lower_bound_but_http_error_does_not(self):
        controller = self.controller()
        controller.service_pid = 100
        response = self.ready_response(ready=False, camera_events=0)
        error = soak.urllib.error.HTTPError("http://local/readyz", 503, "starting", None, io.BytesIO(json.dumps(response).encode()))
        with mock.patch.object(soak.urllib.request, "urlopen", side_effect=error), \
             mock.patch.object(soak, "process", return_value={"pid": 101, "start_ticks": 123}), \
             mock.patch.object(soak, "sha256", return_value=self.m["artifacts"]["studio"]["sha256"]), \
             mock.patch.object(soak, "descendants_of", return_value=True):
            self.assertIsNone(controller.ready())
        self.assertTrue(controller.last_probe["explicit_not_ready"])
        with mock.patch.object(soak.urllib.request, "urlopen", side_effect=soak.urllib.error.URLError("connection unavailable")):
            self.assertIsNone(controller.ready())
        self.assertFalse(controller.last_probe["explicit_not_ready"])

    def admission_clock(self, change_generation=False, live=None):
        controller = self.controller()
        live = live or {"source_available": True, "clean_except_declared": True, "state": "unknown",
                        "source_ledger": {"records": [{"cause": "DeclaredStartupGap", "frames": 1}], "anomalies": []}}
        body = json.dumps({"meters": {"ledger": {"live_accounting": live}}}).encode()
        clock = {"now": 1000.0}

        def sleeping(seconds):
            clock["now"] += seconds

        def ready():
            microseconds = int((clock["now"] - 800) * 1e6)
            return self.ready_response(start_ticks=80000, mono_us=microseconds,
                                       camera_packets=int(clock["now"]), camera_events=int(clock["now"] * 2),
                                       last_packet_mono_us=microseconds, camera_last_event_mono_us=microseconds,
                                       camera_generation=2 if change_generation and clock["now"] >= 1060 else 1)

        with mock.patch.object(controller, "ready", side_effect=ready), mock.patch.object(controller, "tick") as tick, \
             mock.patch.object(soak.time, "monotonic", side_effect=lambda: clock["now"]), \
             mock.patch.object(soak.time, "sleep", side_effect=sleeping), \
             mock.patch.object(soak.Path, "read_text", side_effect=lambda: str(clock["now"]) + " 0"), \
             mock.patch.object(soak.os, "sysconf", return_value=100, create=True),              mock.patch.object(soak.urllib.request, "urlopen", side_effect=lambda *a, **k: io.BytesIO(body)):
            result = controller.admission()
        return result, clock, tick.call_count

    def test_admission_runs_actual180s_logic_on_virtual_clock(self):
        (_, age), clock, ticks = self.admission_clock()
        self.assertEqual(clock["now"], 1180)
        self.assertEqual(age, 380)
        self.assertEqual(ticks, 180)

    def test_admission_rejects_generation_change_on_virtual_clock(self):
        with self.assertRaisesRegex(soak.Incomplete, "unchanged generation"):
            self.admission_clock(change_generation=True)

    def test_admission_refuses_studio_ledger_lossy_before_the_window(self):
        lossy = {"source_available": True, "clean_except_declared": False, "state": "lossy",
                 "source_ledger": {"records": [{"cause": "CoverageGap", "frames": 4}, {"cause": "FrameGap", "frames": 15},
                                               {"cause": "DeclaredStartupGap", "frames": 1}],
                                   "anomalies": [{"name": "sensor_time_jumps", "count": 4}]}}
        with self.assertRaisesRegex(soak.Incomplete, "before the window"):
            self.admission_clock(live=lossy)
        with self.assertRaisesRegex(soak.Incomplete, "before the window"):
            self.admission_clock(live={**lossy, "state": "unknown"})
        with self.assertRaisesRegex(soak.Incomplete, "before the window"):
            self.admission_clock(live={"source_available": False, "clean_except_declared": True, "state": "unknown"})

    def test_health_or_packets_without_events_is_not_readiness(self):
        with self.assertRaises(soak.Incomplete):
            self.read_ready(self.ready_response(camera_events=0))
        with self.assertRaises(soak.Incomplete):
            self.read_ready(self.ready_response(camera_last_event_mono_us=1, mono_us=2_100_002))
        row = self.ready_response()
        del row["camera_events"]
        with self.assertRaises(soak.Incomplete):
            self.read_ready(row)

    def test_disk_floor_and_pilot_margin(self):
        projected = soak.disk_projection(1_000_000, soak.RESERVE + soak.HEADROOM + 3_600_004_096)
        self.assertTrue(projected["admitted"])
        self.assertEqual(projected["projected_raw_bytes"], 3_600_004_096)
        self.assertFalse(soak.disk_projection(1_000_000, soak.RESERVE + soak.HEADROOM + 3_600_004_095)["admitted"])
        self.assertFalse(soak.disk_projection(float("nan"), 10**15)["admitted"])

    @unittest.skipIf(sys.platform == "win32", "the frozen manifest holds POSIX paths and inode checks that Windows does not satisfy")
    def test_freeze_refuses_a_disk_that_cannot_admit_the_hour2_capture(self):
        self.assertFalse(soak.disk_projection(11229104 / 5.029 * 1.5, 29_459_435_520)["admitted"])
        for name in ("sample_soak.py", "analyze_soak.py", "rerun_soak.py"):
            (self.root / name).write_text(name + " frozen\n")
        args = mock.Mock(approval_receipt=str(self.root / "approved-deployment.json"), run_id="disk-fixture",
                         output=str(self.root / "frozen.json"), trim_receipt=str(self.root / "trim.txt"),
                         checkpoint_url="http://127.0.0.1:8765/soak/disk-fixture")
        with mock.patch.object(soak, "trim_receipt", return_value={"mount": "/", "trimmed_bytes": 0}), \
                mock.patch.object(soak, "service_config", return_value=self.m["service"]["effective_config"]), \
                mock.patch("sys.stdout", io.StringIO()):
            with mock.patch.object(soak.shutil, "disk_usage", return_value=mock.Mock(free=29_459_435_520)):
                with self.assertRaisesRegex(soak.Incomplete, "disk admission"):
                    soak.freeze(args)
            self.assertFalse(Path(args.output).exists())
            with mock.patch.object(soak.shutil, "disk_usage", return_value=mock.Mock(free=41_500_000_000)):
                soak.freeze(args)
        plan = soak.read_json(args.output)["capture_disk_plan"]
        self.assertTrue(plan["admitted"])
        self.assertGreaterEqual(plan["projected_bytes_per_second"], 11229104 / 5.029 * 1.5)

    def test_report_parser_keeps_first_primary_totals_and_terminal_ledger(self):
        report = soak.parse_report('frames=10 events=42 clean_except_declared=true ledger={"scope":"source record"}\nframes=1 events=2')
        self.assertEqual(report["events"], 42)
        self.assertTrue(report["clean_except_declared"])
        self.assertEqual(report["ledger"], {"scope": "source record"})

    def test_actual_dry_run_executable_passes_valid_scenario(self):
        result = self.subprocess_scenario(self.scenario())
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(soak.read_json(self.root / "rerun.dry-run.json")["status"], "complete_pending_analysis")

    def test_actual_dry_run_executable_rejects_external_job(self):
        scenario = self.scenario()
        scenario["snapshots"][0]["locks"].append(self.holder(999))
        result = self.subprocess_scenario(scenario)
        self.assertEqual(result.returncode, 2, result.stderr)
        receipt = soak.read_json(self.root / "rerun.dry-run.json")
        self.assertEqual(receipt["status"], "incomplete")
        rows = [json.loads(line) for line in (self.root / "rerun.events.jsonl").read_text().splitlines()]
        self.assertFalse(rows[-1]["product_failure"])

    def test_actual_dry_run_executable_rejects_late_capture(self):
        scenario = self.scenario()
        scenario["primary_started_s"] = 7321
        result = self.subprocess_scenario(scenario)
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertIn("full 3600", soak.read_json(self.root / "rerun.dry-run.json")["reason"])

    @unittest.skipIf(sys.platform == "win32", "the frozen manifest holds POSIX paths and inode checks that Windows does not satisfy")
    def test_cleanup_requires_own_inode_and_summary(self):
        cap = self.root / "capture"
        cap.mkdir()
        raw = cap / "capture.raw"
        raw.write_bytes(b"owned raw")
        stat = raw.stat()
        soak.atomic_json(cap / "capture.summary.json", {"run_id": self.m["run_id"], "ended_epoch": 2})
        soak.atomic_json(cap / "raw.owner.json", {"run_id": self.m["run_id"], "path": str(raw), "dev": stat.st_dev, "inode": stat.st_ino + 1})
        soak.atomic_json(self.root / "rerun.complete.json", {"status": "incomplete"})
        with self.assertRaisesRegex(soak.Incomplete, "inode changed"):
            soak.cleanup_raw(type("Args", (), {"manifest": str(self.manifest_path)})())
        self.assertTrue(raw.exists())

    @unittest.skipIf(sys.platform == "win32", "the frozen manifest holds POSIX paths and inode checks that Windows does not satisfy")
    def test_cleanup_follows_the_raw_the_cli_published(self):
        cap = self.root / "capture"
        cap.mkdir()
        raw = cap / "capture.raw"
        raw.write_bytes(b"")
        placeholder = raw.stat()
        soak.atomic_json(cap / "raw.owner.json", {"run_id": self.m["run_id"], "path": str(raw), "dev": placeholder.st_dev, "inode": placeholder.st_ino})
        part = cap / ".capture.raw.1.0.part"
        part.write_bytes(b"published raw")
        os.replace(part, raw)
        self.assertNotEqual(raw.stat().st_ino, placeholder.st_ino)
        soak.record_published_raw(cap, raw, self.m["run_id"])
        soak.atomic_json(cap / "capture.summary.json", {"run_id": self.m["run_id"], "ended_epoch": 2})
        soak.atomic_json(self.root / "rerun.complete.json", {"status": "incomplete"})
        soak.cleanup_raw(type("Args", (), {"manifest": str(self.manifest_path)})())
        self.assertFalse(raw.exists(), "RAW_CLEANUP_MUST_FOLLOW_THE_PUBLISHED_RAW")
        self.assertEqual(soak.read_json(cap / "raw.cleanup.json")["deleted_bytes"], len(b"published raw"))

    @unittest.skipIf(sys.platform == "win32", "the frozen manifest holds POSIX paths and inode checks that Windows does not satisfy")
    def test_cleanup_refuses_a_published_raw_that_changed_size(self):
        cap = self.root / "capture"
        cap.mkdir()
        raw = cap / "capture.raw"
        raw.write_bytes(b"published raw")
        stat = raw.stat()
        soak.atomic_json(cap / "raw.owner.json", {"run_id": self.m["run_id"], "path": str(raw), "dev": stat.st_dev, "inode": stat.st_ino + 1})
        soak.record_published_raw(cap, raw, self.m["run_id"])
        with raw.open("ab") as out:
            out.write(b" grown")
        soak.atomic_json(cap / "capture.summary.json", {"run_id": self.m["run_id"], "ended_epoch": 2})
        soak.atomic_json(self.root / "rerun.complete.json", {"status": "incomplete"})
        with self.assertRaisesRegex(soak.Incomplete, "inode changed"):
            soak.cleanup_raw(type("Args", (), {"manifest": str(self.manifest_path)})())
        self.assertTrue(raw.exists())

    def test_lifecycle_receipts_preserve_source_identity_and_offset(self):
        path = Path(self.m["lifecycle_log"])
        path.write_text('{"type":"old"}\n')
        controller = self.controller()
        controller.lifecycle()
        with path.open("a") as out:
            out.write('{"type":"stop_intent","run_id":"manual","reason":"camera_yield"}\n')
        controller.lifecycle()
        controller.lifecycle()
        rows = [json.loads(line) for line in (self.root / "rerun.events.jsonl").read_text().splitlines()]
        events = [row for row in rows if row["type"] == "lifecycle"]
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["source_run_id"], "manual")
        self.assertEqual(events[0]["run_id"], self.m["run_id"])

    def test_lifecycle_truncation_invalidates_exposure(self):
        path = Path(self.m["lifecycle_log"])
        path.write_text('{"type":"old"}\n')
        controller = self.controller()
        controller.lifecycle()
        path.write_text("")
        with self.assertRaisesRegex(soak.Incomplete, "truncated"):
            controller.lifecycle()

    def test_cleanup_is_never_triggered_by_capture_summary(self):
        # A summary alone leaves the raw in place. Cleanup is a separate explicit action.
        cap = self.root / "capture"
        cap.mkdir()
        raw = cap / "capture.raw"
        raw.write_bytes(b"retained")
        soak.atomic_json(cap / "capture.summary.json", {"run_id": self.m["run_id"], "ended_epoch": 2})
        self.assertTrue(raw.exists())

    def launcher_fixture(self):
        policy = soak.launcher_policy(self.root, sys.executable, soak.sha256(sys.executable))
        manifest = copy.deepcopy(self.m)
        manifest["launcher"] = policy
        manifest["artifacts"]["memcap"] = manifest["artifacts"].get("memcap", manifest["artifacts"]["cli"])
        manifest["artifacts"]["controller"]["path"] = str(Path(soak.__file__).resolve())
        parent = {"pid": 200, "ppid": 150, "start_ticks": 2000, "exe": str(Path(sys.executable).resolve()),
                  "argv": soak.memcap_command(manifest, self.manifest_path)}
        launcher = {"pid": 150, "ppid": 1, "start_ticks": 1500, "exe": str(Path(sys.executable).resolve()),
                    "argv": [policy["python_executable"], "-B", manifest["artifacts"]["controller"]["path"],
                             "launch", "--manifest", str(self.manifest_path)]}
        current = {"pid": 300, "ppid": 200, "start_ticks": 3000}
        receipt = {"run_id": manifest["run_id"], "manifest_sha256": soak.sha256(self.manifest_path),
                   "launcher_identity": copy.deepcopy(launcher), "memcap_identity": copy.deepcopy(parent)}
        return manifest, current, parent, launcher, receipt

    @unittest.skipIf(sys.platform == "win32", "the frozen manifest holds POSIX paths and inode checks that Windows does not satisfy")
    def test_launcher_exact_two_ancestors_are_attested(self):
        manifest, current, parent, launcher, receipt = self.launcher_fixture()
        allowed = soak.validate_launcher_chain(manifest, self.manifest_path, current, parent, launcher, receipt)
        self.assertEqual(allowed, {150, 200})
        self.assertNotIn(current["pid"], allowed)

    def test_launcher_rejects_name_lookalike_and_wrong_arguments(self):
        for mutation in ("parent-script", "max-gb", "launcher-action", "reused-pid"):
            with self.subTest(mutation=mutation):
                manifest, current, parent, launcher, receipt = self.launcher_fixture()
                if mutation == "parent-script":
                    parent["argv"][2] = str(self.root / "other_memcap.py")
                elif mutation == "max-gb":
                    parent["argv"][parent["argv"].index("--max-gb") + 1] = "14"
                elif mutation == "launcher-action":
                    launcher["argv"][3] = "arbitrary-job"
                else:
                    parent["start_ticks"] += 1
                with self.assertRaises(soak.Incomplete):
                    soak.validate_launcher_chain(manifest, self.manifest_path, current, parent, launcher, receipt)

    def test_launcher_resource_guards_are_exact(self):
        policy = soak.launcher_policy(self.root, sys.executable, soak.sha256(sys.executable))
        correct = {"rlimit_as_bytes": [4194304 * 1024, 4194304 * 1024], "nice": 19,
                   "io_class": 3, "cpu_affinity": [0, 1, 2]}
        soak.validate_resource_snapshot(policy, correct)
        for key, wrong in (("rlimit_as_bytes", [-1, -1]), ("nice", 0), ("io_class", 2), ("cpu_affinity", [0, 1, 2, 3])):
            with self.subTest(key=key), self.assertRaises(soak.Incomplete):
                soak.validate_resource_snapshot(policy, {**correct, key: wrong})

    def test_frozen_launcher_policy_cannot_be_loosened(self):
        for key, value in (("max_gb", 14), ("cpu_affinity", list(range(8, 32)))):
            changed = copy.deepcopy(self.m)
            changed["launcher"][key] = value
            with self.subTest(key=key), self.assertRaises(soak.Incomplete):
                soak.validate_manifest(changed)

    @unittest.skipUnless(os.name == "posix", "POSIX mount paths and device numbers")
    def test_capture_filesystem_requires_fresh_kernel_backed_trim(self):
        receipt, stat = self.root / "trim.txt", self.root / "stat"
        receipt.write_text("%s: 4 KiB (4096 bytes) trimmed\n" % self.root)

        def discarded(sectors):
            stat.write_text(" ".join(["0"] * 13 + [str(sectors)] + ["0"] * 3) + "\n")

        discarded(8)
        self.assertEqual(soak.trim_receipt(receipt, self.root, stat_path=stat)["trimmed_bytes"], 4096)
        with self.assertRaisesRegex(soak.Incomplete, "old"):
            soak.trim_receipt(receipt, self.root, now=time.time() + soak.TRIM_MAX_AGE_SECONDS + 60, stat_path=stat)
        discarded(7)
        with self.assertRaisesRegex(soak.Incomplete, "discard counter"):
            soak.trim_receipt(receipt, self.root, stat_path=stat)
        discarded(8)
        other = "/proc" if Path("/proc").is_dir() else "/dev"
        receipt.write_text(other + ": 4 KiB (4096 bytes) trimmed\n")
        with self.assertRaisesRegex(soak.Incomplete, "not the capture filesystem"):
            soak.trim_receipt(receipt, self.root, stat_path=stat)
        receipt.write_text("fstrim: /: the discard operation is not supported\n")
        with self.assertRaisesRegex(soak.Incomplete, "not fstrim"):
            soak.trim_receipt(receipt, self.root, stat_path=stat)

    def test_delivery_is_judged_by_what_stays_undelivered(self):
        verdict = self.root / "rerun.checkpoint.7200.json"
        verdict.write_text("{}")
        controller = soak.Controller.__new__(soak.Controller)
        controller.root, controller.m = self.root, copy.deepcopy(self.m)
        controller.m["checkpoint_delivery"]["retry_interval_s"] = 0
        controller.delivery_queue = []
        calls = []

        class Ack:
            def __init__(self, request):
                self.body = json.loads(request.data)
            def __enter__(self):
                return self
            def __exit__(self, *exc):
                return False
            def read(self, n):
                return json.dumps({k: self.body[k] for k in ("run_id", "name", "sha256", "bytes")}).encode()
            def geturl(self):
                return controller.m["checkpoint_delivery"]["url"]

        def flaky(request, timeout):
            calls.append(request)
            if len(calls) == 1:
                raise OSError("receiver asleep")
            return Ack(request)

        original = soak.post_verdict
        soak.post_verdict = flaky
        try:
            controller.deliver(verdict)
            controller.retry_deliveries()
        finally:
            soak.post_verdict = original
        self.assertEqual(len(calls), 2)
        self.assertFalse(getattr(controller, "delivery_incomplete", False), "a verdict delivered on retry voided the soak")
        self.assertEqual(controller.undelivered(), [])

        def down(request, timeout):
            raise OSError("receiver gone")

        lost = self.root / "rerun.checkpoint.14400.json"
        lost.write_text("{}")
        soak.post_verdict = down
        try:
            controller.deliver(lost)
            controller.flush_deliveries()
        finally:
            soak.post_verdict = original
        self.assertEqual(controller.undelivered(), [str(lost)])

    @unittest.skipUnless(os.name == "posix", "POSIX mount paths and device numbers")
    def test_trim_without_kernel_counter_is_incomplete_and_rechecked_before_capture(self):
        receipt, stat = self.root / "trim.txt", self.root / "stat"
        receipt.write_text("%s: 4 KiB (4096 bytes) trimmed\n" % self.root)
        with self.assertRaisesRegex(soak.Incomplete, "discard counter unreadable"):
            soak.trim_receipt(receipt, self.root, stat_path=self.root / "no-such-stat")
        stat.write_text(" ".join(["0"] * 13 + ["8"] + ["0"] * 3) + "\n")
        fresh = (sys.executable, "-c", "import sys; print('%s: 4 KiB (4096 bytes) trimmed' % sys.argv[1])")
        self.assertEqual(soak.pre_capture_trim(self.root, self.root / "pre.txt", fresh, stat)["trimmed_bytes"], 4096)
        refused = (sys.executable, "-c", "import sys; sys.exit('sudo: a password is required')")
        with self.assertRaisesRegex(soak.Incomplete, "pre-capture trim failed"):
            soak.pre_capture_trim(self.root, self.root / "pre.txt", refused, stat)
        source = Path(soak.__file__).read_text()
        self.assertLess(source.index("pre_capture_trim(root, cap / \"trim.txt\")"), source.index("descriptor = os.open(raw,"))

    def test_frozen_memcap_script_mutation_is_rejected(self):
        Path(self.m["artifacts"]["memcap"]["path"]).write_text("different supervisor")
        with self.assertRaisesRegex(soak.Incomplete, "artifact mutation.*memcap"):
            soak.verify_files(self.m)

    @unittest.skipIf(sys.platform == "win32", "the frozen manifest holds POSIX paths and inode checks that Windows does not satisfy")
    def test_launcher_exemption_does_not_admit_sibling_jobs(self):
        manifest, current, parent, launcher, receipt = self.launcher_fixture()
        allowed = soak.validate_launcher_chain(manifest, self.manifest_path, current, parent, launcher, receipt)
        sibling = {"pid": 201, "ppid": 200, "start_ticks": 2100, "uid": 1000,
                   "exe": "/usr/bin/python3", "cmdline": "python3 capture_other.py"}
        own_capture = {**sibling, "pid": 301, "ppid": 300}
        ancestry = {201: {201, 200, 150}, 301: {301, 300, 200, 150}}
        authorized = soak.authorized_inventory([sibling, own_capture], 300, 100, allowed,
                                               descendant=lambda pid, ancestor: ancestor in ancestry.get(pid, ()))
        self.assertIn(301, authorized)
        self.assertNotIn(201, authorized)
        self.assertEqual(soak.unscheduled_processes([sibling, own_capture], 1000, authorized), [sibling])
        command = soak.memcap_command(manifest, self.manifest_path)
        self.assertEqual(command[command.index("--") + 1:],
                         [manifest["launcher"]["python_executable"], "-B", manifest["artifacts"]["controller"]["path"],
                          "run", "--manifest", str(self.manifest_path)])

    def test_launcher_final_receipt_requires_actual_capture_subtree_root(self):
        receipt = {"memcap_pid": 200, "child_pid": 300, "child_returncode": 0,
                   "status": "exited", "limit_gib": 2, "survivors": [], "signals_sent": [],
                   "first_trigger": None, "breach_observed": False, "unobservable_pids": [],
                   "kill_errors": [], "over_ceiling_unenforced": False}
        self.assertTrue(soak.launcher_completion(receipt, 200, 300, 0)["completed"])
        for changed in ({"child_pid": 301}, {"memcap_pid": 201}, {"limit_gib": 14},
                        {"breach_observed": True}, {"survivors": [401]}, {"child_returncode": 2}):
            self.assertFalse(soak.launcher_completion({**receipt, **changed}, 200, 300, 0)["completed"])

    @unittest.skipUnless(sys.platform.startswith("linux") and os.environ.get("SOAK_TEST_MEMCAP_INTEGRATION") == "1",
                         "opt-in real Linux memcap resource/ancestry probe")
    def test_real_memcap_host_fixture_attests_caps_and_owned_child_tree(self):
        # Actual kernel resource/ancestry helpers and actual memcap, using the
        # box's authorized8-31 affinity. The production manifest still rejects
        # this host-only fixture policy and always requires Pi0-2.
        memcap_source = Path(os.environ.get("SOAK_TEST_MEMCAP", str(Path.home() / "tools" / "memcap.py")))
        if not memcap_source.is_file():
            self.skipTest("approved memcap tool unavailable")
        host_cpus = list(range(8, 32))
        if not set(host_cpus).issubset(os.sched_getaffinity(0)):
            self.skipTest("box's authorized CPU8-31 set is unavailable")
        (self.root / "rerun_soak.py").write_bytes(Path(soak.__file__).read_bytes())
        controller_path = self.root / "host_fixture.py"
        controller_path.write_text(textwrap.dedent('''
            import json, os, pathlib, subprocess, sys, time
            import rerun_soak as s
            path = pathlib.Path(sys.argv[-1]).resolve()
            m = s.read_json(path)
            root = path.parent
            if sys.argv[1] == 'launch':
                resources = s.apply_own_resources(m['launcher'])
                receipt = {'run_id': m['run_id'], 'manifest_sha256': s.sha256(path),
                           'launcher_identity': s.process(os.getpid()), 'resources': resources,
                           'memcap_identity': None}
                s.atomic_json(root / 'rerun.launcher.json', receipt)
                child = subprocess.Popen(s.memcap_command(m, path))
                receipt['memcap_identity'] = s.process(child.pid)
                s.atomic_json(root / 'rerun.launcher.json', receipt)
                rc = child.wait()
                cap = next(s.read_json(item) for item in pathlib.Path(m['launcher']['memcap_output']).glob('*.json')
                           if s.read_json(item).get('memcap_pid') == child.pid)
                attested = s.read_json(root / 'rerun.launcher.attestation.json')
                result = s.launcher_completion(cap, child.pid, attested['controller_identity']['pid'], rc)
                result['memcap_receipt'] = cap
                s.atomic_json(root / 'rerun.launcher.complete.json', result)
                sys.exit(0 if result['completed'] else 2)
            controller = s.Controller.__new__(s.Controller)
            controller.root, controller.path, controller.m = root, path, m
            controller.manifest_sha = s.sha256(path)
            controller.receipt = s.Receipt(root, m['run_id'])
            controller.launcher_pids, controller.launcher_context = set(), None
            controller.attest_launcher(full=True)
            child = subprocess.Popen([sys.executable, '-B', '-c', 'import time; b=bytearray(4194304); time.sleep(2)'])
            s.atomic_json(root / 'fixture.capture-child.json', s.process(child.pid))
            sys.exit(child.wait(timeout=10))
        '''))
        memcap_path = self.root / "memcap.py"
        memcap_path.write_bytes(memcap_source.read_bytes())
        self.m["artifacts"]["controller"] = {"path": str(controller_path), "sha256": soak.sha256(controller_path)}
        self.m["artifacts"]["memcap"] = {"path": str(memcap_path), "sha256": soak.sha256(memcap_path)}
        self.m["launcher"]["cpu_affinity"] = host_cpus
        with self.assertRaises(soak.Incomplete):
            soak.validate_manifest(self.m)
        soak.atomic_json(self.manifest_path, self.m)
        result = subprocess.run([sys.executable, "-B", str(controller_path), "launch", "--manifest", str(self.manifest_path)],
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=940)
        self.assertEqual(result.returncode, 0, result.stdout)
        attestation = soak.read_json(self.root / "rerun.launcher.attestation.json")
        self.assertEqual(len(attestation["authorized_ancestor_pids"]), 2)
        for resource_row in attestation["resources"].values():
            soak.validate_resource_snapshot(self.m["launcher"], resource_row)
        done = soak.read_json(self.root / "rerun.launcher.complete.json")
        self.assertTrue(done["completed"])
        self.assertEqual(done["memcap_receipt"]["limit_gib"], 2)
        self.assertEqual(done["memcap_receipt"]["child_pid"], attestation["controller_identity"]["pid"])
        self.assertEqual(done["memcap_receipt"]["child_returncode"], 0)
        capture_child = soak.read_json(self.root / "fixture.capture-child.json")
        self.assertEqual(capture_child["ppid"], done["memcap_receipt"]["child_pid"])
        self.assertFalse((self.root / "rerun.meta.json").exists())
        self.assertFalse((self.root / "soak.jsonl").exists())
        if os.environ.get("SOAK_TEST_PROOF_DIR"):
            proof = Path(os.environ["SOAK_TEST_PROOF_DIR"])
            proof.mkdir(parents=True, exist_ok=True)
            for name in ("rerun.launcher.json", "rerun.launcher.attestation.json", "rerun.launcher.complete.json", "fixture.capture-child.json"):
                shutil.copyfile(self.root / name, proof / name)


if __name__ == "__main__":
    suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    print(json.dumps({"windows_temp_leftovers": LEFTOVERS, "test_count": result.testsRun}), file=sys.stderr)
    sys.exit(0 if result.wasSuccessful() else 1)
