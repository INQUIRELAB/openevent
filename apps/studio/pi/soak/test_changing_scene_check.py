#!/usr/bin/env python3
import argparse
import importlib.util
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--tools", type=Path, default=Path(__file__).resolve().parent)
options, remaining = parser.parse_known_args()
TOOLS = options.tools
START, AGE0 = 1_800_000_000.0, 4000.0
WARM, BASELINE, LOW, HIGH, TAIL = 600, 660, 180, 120, 600
TARGETS = ((600_000, 5), (1_600_000, 5))
WRAPPER, STUDIO = 100, 9


def held_by_wrapper():
    return {"ancestry": {"service_pid": WRAPPER, "studio_pid": STUDIO, "studio_parent": WRAPPER,
                         "wrapper_cmdline_ok": True, "ok": True},
            "locks": {k: {"holders": [WRAPPER], "waiters": [], "held_by_service_wrapper": True} for k in ("camera", "timing")}}


def build(folder, leak_per_peak=0.0, writer_drop=True, locks=held_by_wrapper, ledger=True, lost_at=None, targets=TARGETS,
          restarted=True, high_in_baseline=False, ran_at=None, calibrated=None, drop_counter=None):
    folder.mkdir(parents=True, exist_ok=True)
    samples, writes, phases = [], [], []
    t, peaks, seq, written = START, 0, 0, 0
    age0 = 30.0 if restarted else AGE0
    cycles = [rate for rate, n in targets for _ in range(n)]
    baseline = [("baseline", 300), ("high_0", HIGH), ("baseline", BASELINE)] if high_in_baseline else [("baseline", BASELINE)]
    schedule = [("warmup", WARM)] + baseline + [p for c in range(1, len(cycles) + 1) for p in ((f"low_{c}", LOW), (f"high_{c}", HIGH))] + [("tail", TAIL)]
    for phase, seconds in schedule:
        high = phase.startswith("high")
        target = cycles[int(phase[5:]) - 1] if high and phase != "high_0" else 1_000_000
        target = (ran_at or {}).get(target, target)
        phases.append(f"{t:.3f} {phase}")
        if high:
            peaks += 1
            stall = (t + 30, t + 60)
            phases += [f"{stall[0]:.3f} stall_start dd", f"{stall[0] + 29:.3f} stall_bytes 125829120", f"{stall[1]:.3f} stall_end"]
            for s in range(int(seconds)):
                now = t + s
                written += 2_000_000 if (writer_drop and stall[0] <= now <= stall[1]) else 8_000_000
                writes.append({"epoch": now, "phase": phase, "write_bytes": written, "writer": {}, "errors": []})
        for s in range(0, int(seconds), 10):
            now, seq = t + s, seq + 1
            retained = 90 + leak_per_peak * peaks
            ring = 60 + (40 if high else 0)
            rss = int((retained + ring) * 1e6)
            rate = target if high else 200_000
            meters = {"ring": {"bytes": ring * 1_000_000, "max_bytes": 256_000_000, "max_s": 30},
                      "memory": {"capacities": [{"name": "ring", "region": "[anon:ring]", "cap_bytes": 256_000_000,
                                                 "allocated_bytes": ring * 1_000_000, "overflow_policy": "evict_oldest",
                                                 "overflows": 0}]}}
            if ledger:
                lost = 1 if lost_at is not None and now >= START + lost_at else 0
                meters["ledger"] = {"live_accounting": {"clean_except_declared": True}, "events_lost": lost, "rec_unwritten": 0,
                                    "source_lost": 0, "lost_frames": 0, "starved": 0, "oversize": 0}
                meters["ledger"].pop(drop_counter, None)
            samples.append({"type": "sample", "epoch": now, "phase": phase, "readyz": {"source_state": "streaming", "pid": STUDIO},
                            "studio": {"pid": STUDIO, "start_ticks": 1, "boot_id": "b", "proc_age_s": age0 + now - START,
                                       "proc_age_attested": True, "age_source": "proc_uptime_start_ticks",
                                       "proc_uptime_s": age0 + now - START + 0.01, "clock_ticks_per_s": 100,
                                       "rss_bytes": rss, "hwm_bytes": rss, "swap_bytes": 0, "locked_bytes": rss,
                                       "threads": 8, "fds": 20, "ctxt_switches": 100 * seq,
                                       "acquired": {"seq": seq, "mono_ns": int(now * 1e9)},
                                       "smaps": {"complete": True, "mappings": 40, "lockable_mappings": 38,
                                                 "unlocked_resident_bytes": 0, "unlocked": [],
                                                 "regions": {"[anon:ring]": {"rss_bytes": ring * 1_000_000, "swap_bytes": 0, "mappings": 1}}}},
                            "state": {"memory_lock": {"locked": True}, "history": {"step_ms": 1000, "ev_s": [rate] * 60},
                                      "meters": meters},
                            "host_memory": {"psi_some_total_us": 0, "psi_full_total_us": 0, "swap_total_bytes": 1, "swap_free_bytes": 1,
                                            "pswpin": 0, "pswpout": 0, "swap_owners": [], "swap_owned_bytes": 0,
                                            "acquired": {"seq": seq, "mono_ns": int(now * 1e9) + 1000},
                                            "swap_scan": {"complete": True, "deadline_hit": False, "scanned": 90, "vanished": 0,
                                                          "unreadable": 0, "owners": 0, "omitted_owners": 0, "errors": []}},
                            "locks": locks(), "errors": []})
        t += seconds
    (folder / "samples.jsonl").write_text("".join(json.dumps(r) + "\n" for r in samples))
    (folder / "writer.jsonl").write_text("".join(json.dumps(r) + "\n" for r in writes))
    (folder / "phases.log").write_text("\n".join(phases) + "\n")
    (folder / "schedule.json").write_text(json.dumps({"calibration_end_epoch": START - 60, "warmup_end_epoch": START + WARM,
                                                      "cycles": [{"cycle": c, "target": r, "calibrated_rate": (calibrated or {}).get(r, r)}
                                                                 for c, r in enumerate(cycles, 1)]}))
    return folder


def check(folder, *extra):
    result = subprocess.run([sys.executable, "-B", str(TOOLS / "changing_scene.py"), "check", "--samples", str(folder / "samples.jsonl"),
                             "--writer", str(folder / "writer.jsonl"), "--schedule", str(folder / "schedule.json"),
                             "--phases", str(folder / "phases.log"), *extra], capture_output=True, text=True)
    return result.returncode, result.stdout + result.stderr


class Check(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp(prefix="changing-scene-check-"))

    def tearDown(self):
        shutil.rmtree(self.root, ignore_errors=True)

    def verdict(self, *extra, **case):
        code, text = check(build(self.root / "case", **case), *extra)
        return code, text, text.splitlines()[0] if text else ""

    def test_flat_memory_with_the_wrapper_holding_both_locks_passes(self):
        code, text, head = self.verdict()
        self.assertEqual((code, head), (0, "Changing-scene diagnostic: PASS (acceptance: observed memory stability)"), text)

    def test_two_mb_kept_per_peak_fails(self):
        code, text, _ = self.verdict(leak_per_peak=2.0)
        self.assertEqual(code, 1, text)
        self.assertIn("retained memory grew", text)

    def test_stall_that_never_reaches_studio_is_incomplete(self):
        self.assertEqual(self.verdict(writer_drop=False)[0], 2)

    def test_empty_lock_record_is_incomplete(self):
        code, text, _ = self.verdict(locks=dict)
        self.assertEqual(code, 2, text)
        self.assertIn("locks", text)

    def test_one_named_lock_missing_is_incomplete(self):
        def camera_only():
            value = held_by_wrapper()
            value["locks"].pop("timing")
            return value
        self.assertEqual(self.verdict(locks=camera_only)[0], 2)

    def test_lock_holder_outside_the_attested_wrapper_is_incomplete(self):
        def foreign():
            value = held_by_wrapper()
            value["locks"]["camera"].update(holders=[555], held_by_service_wrapper=False)
            return value
        self.assertEqual(self.verdict(locks=foreign)[0], 2)

    def test_missing_loss_accounting_is_incomplete(self):
        code, text, _ = self.verdict(ledger=False)
        self.assertEqual(code, 2, text)
        self.assertIn("ledger", text)

    def test_lost_events_fail(self):
        code, text, _ = self.verdict(lost_at=1500)
        self.assertEqual(code, 1, text)
        self.assertIn("events_lost", text)

    def test_each_target_repeated_enough_passes(self):
        code, text, head = self.verdict()
        self.assertEqual((code, head), (0, "Changing-scene diagnostic: PASS (acceptance: observed memory stability)"), text)

    def test_four_repeats_of_a_target_is_incomplete(self):
        code, text, _ = self.verdict(targets=((600_000, 5), (1_600_000, 4)))
        self.assertEqual(code, 2, text)
        self.assertIn("target 1600000 ev/s: 4 peaks", text)

    def test_studio_not_restarted_after_the_bias_probes_is_incomplete(self):
        code, text, _ = self.verdict(restarted=False)
        self.assertEqual(code, 2, text)
        self.assertIn("not restarted after the bias calibration", text)

    def test_a_high_before_the_band_is_calibrated_is_incomplete(self):
        code, text, _ = self.verdict(high_in_baseline=True)
        self.assertEqual(code, 2, text)
        self.assertIn("before the quiet baseline finished", text)

    def test_both_targets_run_at_the_lower_rate_is_incomplete(self):
        code, text, _ = self.verdict(ran_at={1_600_000: 600_000})
        self.assertEqual(code, 2, text)
        self.assertIn("not within 15% of its scheduled target 1600000", text)

    def test_a_calibration_below_its_target_is_incomplete(self):
        code, text, _ = self.verdict(calibrated={1_600_000: 1_200_000})
        self.assertEqual(code, 2, text)
        self.assertIn("calibration reached 1200000 ev/s, below its target 1600000", text)

    def test_a_loss_counter_missing_from_every_sample_is_incomplete(self):
        code, text, _ = self.verdict(drop_counter="rec_unwritten")
        self.assertEqual(code, 2, text)
        self.assertIn("lack ledger counter rec_unwritten", text)

    def test_bounded_allocation_needs_a_declared_inventory(self):
        code, text, head = self.verdict("--acceptance", "bounded_allocation", "--capacity-inventory")
        self.assertNotIn("acceptance: bounded allocation", head, text)
        self.assertNotEqual(code, 0, text)
        code, text, head = self.verdict("--acceptance", "bounded_allocation", "--capacity-inventory", "ring")
        self.assertEqual((code, head), (0, "Changing-scene diagnostic: PASS (acceptance: bounded allocation)"), text)


def load_tool():
    spec = importlib.util.spec_from_file_location("changing_scene_tool", TOOLS / "changing_scene.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class LockOwnership(unittest.TestCase):
    def proc(self, holders, studio_parent=WRAPPER, wrapper_cmd=b"python3\0/opt/openevent-studio/studio_yield.py\0--port\0008070\0"):
        root = Path(tempfile.mkdtemp(prefix="changing-scene-proc-"))
        self.addCleanup(shutil.rmtree, root, True)
        for pid, ppid in ((WRAPPER, 1), (STUDIO, studio_parent)):
            (root / str(pid)).mkdir()
            (root / str(pid) / "status").write_text(f"Name:\tx\nPPid:\t{ppid}\n")
        (root / str(WRAPPER) / "cmdline").write_bytes(wrapper_cmd)
        lines = [f"{n + 1}: FLOCK  ADVISORY  WRITE {pid} b3:02:{inode} 0 EOF" for n, (pid, inode) in enumerate(holders)]
        (root / "locks").write_text("\n".join(lines) + "\n")
        return root

    def holders(self, proc):
        tool = load_tool()
        identity = {"/tmp/genx_camera.lock": (0xb3, 2, 30948), "/tmp/pi_timing.lock": (0xb3, 2, 30960)}
        return tool.lock_holders(proc, STUDIO, WRAPPER, identity=identity.__getitem__)

    def test_the_attested_wrapper_holding_both_locks_is_accepted(self):
        result = self.holders(self.proc([(WRAPPER, 30948), (WRAPPER, 30960)]))
        self.assertTrue(load_tool().locks_ok(result), result)

    def test_a_holder_other_than_the_wrapper_is_rejected(self):
        self.assertFalse(load_tool().locks_ok(self.holders(self.proc([(WRAPPER, 30948), (777, 30960)]))))

    def test_studio_not_parented_by_the_wrapper_is_rejected(self):
        self.assertFalse(load_tool().locks_ok(self.holders(self.proc([(WRAPPER, 30948), (WRAPPER, 30960)], studio_parent=1))))

    def test_a_wrapper_that_is_not_studio_yield_is_rejected(self):
        proc = self.proc([(WRAPPER, 30948), (WRAPPER, 30960)], wrapper_cmd=b"python3\0/tmp/other.py\0")
        self.assertFalse(load_tool().locks_ok(self.holders(proc)))

    def test_a_missing_lock_is_rejected(self):
        self.assertFalse(load_tool().locks_ok(self.holders(self.proc([(WRAPPER, 30948)]))))


if __name__ == "__main__":
    unittest.main(argv=[sys.argv[0]] + remaining)
