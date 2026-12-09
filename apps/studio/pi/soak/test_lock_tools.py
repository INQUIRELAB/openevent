#!/usr/bin/env python3
import hashlib
import json
import os
import resource
import shutil
import signal
import subprocess
import sys
import tempfile
import textwrap
import time
import unittest
from pathlib import Path

TOOLS = Path(os.environ.get('LOCK_TOOLS', Path(__file__).resolve().parent))
GIB = 2**30

FAKE_STUDIO = textwrap.dedent('''
    import os, sys, time
    from pathlib import Path
    proc, mode = Path(os.environ['FAKE_PROC']), os.environ['FAKE_MODE']
    me = proc / str(os.getpid())
    me.mkdir(parents=True, exist_ok=True)
    (proc / 'fake_pid').write_text(str(os.getpid()))
    t0, gib = time.time(), 2**30
    while True:
        age = time.time() - t0
        vmlck = 3 * gib if mode == 'vmlck_over' and age > 1.5 else gib // 2
        lines = ['Name:\\tfake', 'VmRSS:\\t%d kB' % (gib // 1024), 'Cpus_allowed_list:\\t' + os.environ.get('FAKE_CPUS', '0')]
        if not (mode == 'vmlck_missing' and age > 1.5):
            lines.append('VmLck:\\t%d kB' % (vmlck // 1024))
        (me / 'status.tmp').write_text('\\n'.join(lines) + '\\n'); (me / 'status.tmp').replace(me / 'status')
        (me / 'stat').write_text('%d (fake) S %s\\n' % (os.getpid(), ' '.join(['0'] * 20)))
        (me / 'smaps').write_text('')
        if mode == 'floor' and age > 1.5:
            (proc / 'meminfo').write_text('MemAvailable:   %d kB\\n' % (256 * 1024))
        time.sleep(0.2)
''')


def alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    try:
        return Path('/proc/%d/stat' % pid).read_text().rsplit(') ', 1)[1].split()[0] != 'Z'
    except OSError:
        return False


class RunLock(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix='run_lock_'))
        self.proc = self.tmp / 'proc'
        self.proc.mkdir()
        self.meminfo(16 * GIB)
        self.studio = self.tmp / 'studio'
        self.studio.write_text('#!%s\n%s' % (sys.executable, FAKE_STUDIO))
        self.studio.chmod(0o755)
        self.rec = self.tmp / 'rec.raw'
        self.rec.write_bytes(b'x' * 4096)
        self.cpus = ','.join(str(c) for c in sorted(os.sched_getaffinity(0)))

    def tearDown(self):
        pid = self.proc / 'fake_pid'
        if pid.exists() and alive(int(pid.read_text())):
            os.kill(int(pid.read_text()), signal.SIGKILL)
        shutil.rmtree(self.tmp, ignore_errors=True)

    def meminfo(self, avail):
        (self.proc / 'meminfo').write_text('MemTotal: 1 kB\n' + ('MemAvailable:   %d kB\n' % (avail // 1024) if avail is not None else ''))

    def run_lock(self, mode, seconds=4, cpus=None, extra=(), wait=True):
        env = dict(os.environ, FAKE_PROC=str(self.proc), FAKE_MODE=mode, FAKE_CPUS=self.cpus)
        cmd = [sys.executable, str(TOOLS / 'run_lock.py'), '--binary', str(self.studio), '--recording', str(self.rec),
               '--out', str(self.tmp / 'out'), '--seconds', str(seconds), '--port', '1', '--cpus', cpus or self.cpus,
               '--proc', str(self.proc), '--max-vmlck-mb', '2048', '--min-avail-mb', '3072', '--floor-avail-mb', '1024',
               '--grace-s', '5'] + list(extra)
        p = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        if not wait:
            return p
        out = p.communicate(timeout=60)[0]
        return p.returncode, out

    def child_pid(self):
        return int((self.proc / 'fake_pid').read_text())

    def test_cpus_outside_the_allowed_set_are_refused(self):
        code, out = self.run_lock('normal', cpus=str(max(os.sched_getaffinity(0)) + 4096))
        self.assertEqual(code, 3, out)
        self.assertIn('not among the allowed CPUs', out)
        self.assertFalse((self.proc / 'fake_pid').exists())

    def test_start_gate_refuses_low_memavailable(self):
        self.meminfo(2 * GIB)
        code, out = self.run_lock('normal')
        self.assertEqual(code, 3, out)
        self.assertIn('start gate', out)
        self.assertFalse((self.proc / 'fake_pid').exists())

    def test_start_gate_refuses_missing_memavailable(self):
        self.meminfo(None)
        code, out = self.run_lock('normal')
        self.assertEqual(code, 3, out)
        self.assertIn('MemAvailable reading missing', out)
        self.assertFalse((self.proc / 'fake_pid').exists())

    def test_vmlck_over_the_stop_ends_the_run_and_kills_studio(self):
        code, out = self.run_lock('vmlck_over', seconds=20)
        self.assertEqual(code, 4, out)
        self.assertIn('VmLck', json.loads((self.tmp / 'out' / 'verdict.json').read_text())['reason'])
        self.assertFalse(alive(self.child_pid()))

    def test_missing_vmlck_reading_ends_the_run(self):
        code, out = self.run_lock('vmlck_missing', seconds=20)
        self.assertEqual(code, 4, out)
        self.assertIn('VmLck reading missing', out)
        self.assertFalse(alive(self.child_pid()))

    def test_memavailable_below_the_floor_ends_the_run(self):
        code, out = self.run_lock('floor', seconds=20)
        self.assertEqual(code, 4, out)
        self.assertIn('fell below', out)
        self.assertFalse(alive(self.child_pid()))

    def test_runner_signal_kills_studio(self):
        p = self.run_lock('normal', seconds=30, wait=False)
        for _ in range(100):
            if (self.proc / 'fake_pid').exists():
                break
            time.sleep(0.1)
        time.sleep(1)
        p.send_signal(signal.SIGTERM)
        out = p.communicate(timeout=30)[0]
        self.assertEqual(p.returncode, 4, out)
        self.assertFalse(alive(self.child_pid()))

    def test_normal_run_completes(self):
        code, out = self.run_lock('normal', seconds=4)
        self.assertEqual(code, 0, out)
        rows = (self.tmp / 'out' / 'samples.jsonl').read_text().splitlines()
        self.assertGreaterEqual(len(rows), 3)
        verdict = json.loads((self.tmp / 'out' / 'verdict.json').read_text())
        self.assertEqual(verdict['studio_cpus_allowed_list'], self.cpus)
        self.assertFalse(alive(self.child_pid()))


class Preflight(unittest.TestCase):
    def test_memlock_hard_limit_below_the_stop_is_refused(self):
        with tempfile.TemporaryDirectory() as d:
            cpus = ','.join(str(c) for c in os.sched_getaffinity(0))
            p = subprocess.run([sys.executable, str(TOOLS / 'lock_preflight.py'), '--cpus', cpus, '--out', d, '--min-avail-mb', '0',
                                '--max-vmlck-mb', '2048', '--need-disk-mb', '0'], capture_output=True, text=True, timeout=60,
                               preexec_fn=lambda: resource.setrlimit(resource.RLIMIT_MEMLOCK, (64 * 1024, 64 * 1024)))
            self.assertEqual(p.returncode, 3, p.stdout + p.stderr)
            self.assertIn('ulimit -l hard limit', p.stderr)
            facts = json.loads(Path(d, 'preflight.json').read_text())
            for key in ('page_size', 'kernel', 'ulimit_l_soft_bytes', 'allowed_cpus', 'anon_vma_names'):
                self.assertIn(key, facts)

    def test_preflight_passes_on_this_host(self):
        with tempfile.TemporaryDirectory() as d:
            cpus = ','.join(str(c) for c in os.sched_getaffinity(0))
            p = subprocess.run([sys.executable, str(TOOLS / 'lock_preflight.py'), '--cpus', cpus, '--out', d, '--min-avail-mb', '0',
                                '--max-vmlck-mb', '0', '--need-disk-mb', '0'], capture_output=True, text=True, timeout=60)
            self.assertEqual(p.returncode, 0, p.stdout + p.stderr)


class Analyze(unittest.TestCase):
    def make_run(self, root, name, t0, late_rows):
        run = root / name
        run.mkdir(parents=True)
        with open(run / 'samples.jsonl', 'w') as f:
            for i in range(110):
                f.write(json.dumps({'epoch': t0 + i, 'minflt': 10 * i, 'majflt': 0, 'cpu_s': 0.1 * i, 'rss': GIB, 'vmlck': GIB,
                                    'regions': {}, 'ev_s': 0 if i < 2 else (2.34e6 if 22 <= i < 82 else 2.6e5),
                                    'memory_lock': {'locked': True},
                                    'ledger': {k: 0 for k in ('events_lost', 'source_lost', 'lost_frames', 'starved', 'oversize', 'rec_unwritten')}}) + '\n')
        with open(run / 'studio.stderr', 'w') as f:
            f.write(json.dumps({'event': 'binary_launch', 'exe_sha256': 'ab'}) + '\n')
            for i, buckets in late_rows:
                n = sum(buckets)
                f.write(json.dumps({'t': 'studio_perf', 'unix_ms': int((t0 + i) * 1000),
                                    'timings': {'replay_release_late': {'n': n, 'sum_us': 0, 'max_us': 9000, 'p50_le_us': 256,
                                                                        'p95_le_us': 256, 'p99_le_us': 256, 'buckets': buckets}}}) + '\n')

    def test_windows_come_from_the_phase_file_and_the_p99_is_pooled(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            quiet = [0, 0, 0, 0, 100, 0, 0, 0, 0, 0, 0, 0]
            late = [0, 0, 0, 0, 90, 0, 10, 0, 0, 0, 0, 0]
            rows = [(i, late if i == 30 else quiet) for i in range(110)]
            self.make_run(root / 'runs', 'lock_C_1', 1000.0, rows)
            self.make_run(root / 'runs', 'lock_F_2', 5000.0, rows)
            phases = root / 'phases.json'
            phases.write_text(json.dumps([{'phase': 'L0', 'start_s': 0, 'seconds': 20, 'events_per_s': 2.6e5},
                                          {'phase': 'H', 'start_s': 20, 'seconds': 60, 'events_per_s': 2.34e6},
                                          {'phase': 'L1', 'start_s': 80, 'seconds': 20, 'events_per_s': 2.6e5}]))
            p = subprocess.run([sys.executable, str(TOOLS / 'analyze_lock.py'), str(root / 'runs'), str(phases), str(root / 'per.jsonl'),
                                str(root / 'sum.json')], capture_output=True, text=True, timeout=60)
            self.assertEqual(p.returncode, 0, p.stderr)
            s = json.loads((root / 'sum.json').read_text())
            self.assertEqual(s['windows_s'], {'L0_0.26Mev_s': [5, 15], 'H_2.34Mev_s': [25, 75], 'L1_0.26Mev_s': [85, 95]})
            h = s['H_2.34Mev_s:release_late_pooled:C']
            self.assertEqual(h['n'], 5100)
            self.assertEqual(h['above_256us'], 10)
            self.assertEqual(h['p99_le_us'], 256)
            self.assertEqual(s['H_2.34Mev_s:release_late_median_of_per_second_p99_bounds_us']['C']['median'], 256)
            w = [r for r in map(json.loads, (root / 'per.jsonl').read_text().splitlines()) if r['window'] == 'H_2.34Mev_s'][0]
            self.assertEqual(w['samples'], 51)

    def test_pooled_p99_differs_from_the_median_of_per_second_bounds(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            quiet = [0, 0, 0, 0, 100, 0, 0, 0, 0, 0, 0, 0]
            late = [0, 0, 0, 0, 0, 0, 100, 0, 0, 0, 0, 0]
            rows = [(i, late if 30 <= i < 32 else quiet) for i in range(110)]
            self.make_run(root / 'runs', 'lock_C_1', 1000.0, rows)
            phases = root / 'phases.json'
            phases.write_text(json.dumps([{'phase': 'L0', 'start_s': 0, 'seconds': 20, 'events_per_s': 2.6e5},
                                          {'phase': 'H', 'start_s': 20, 'seconds': 60, 'events_per_s': 2.34e6},
                                          {'phase': 'L1', 'start_s': 80, 'seconds': 20, 'events_per_s': 2.6e5}]))
            p = subprocess.run([sys.executable, str(TOOLS / 'analyze_lock.py'), str(root / 'runs'), str(phases), str(root / 'per.jsonl'),
                                str(root / 'sum.json')], capture_output=True, text=True, timeout=60)
            self.assertEqual(p.returncode, 0, p.stderr)
            s = json.loads((root / 'sum.json').read_text())
            self.assertEqual(s['H_2.34Mev_s:release_late_pooled:C']['p99_le_us'], 4000)
            self.assertEqual(s['H_2.34Mev_s:release_late_pooled:C']['above_256us'], 200)


SYSTEMCTL_STUB = """#!/bin/bash
F=$(dirname "$0")
case "$1" in
  restart)
    [ -s "$F/pid" ] && kill -9 "$(cat "$F/pid")" 2>/dev/null
    echo restart >> "$F/restarts"
    setsid "$F/bin/event-vision-sdk-studio" 3600 > /dev/null 2>&1 < /dev/null &
    echo $! > "$F/pid"; printf '{"pid":%s}' $! > "$F/ready.json" ;;
  show) echo "/bin/bash /opt/openevent-studio/studio_yield.sh --port 8070" ;;
esac
"""


class PiStep(unittest.TestCase):
    def setUp(self):
        self.f = Path(tempfile.mkdtemp(prefix='pi_step_'))
        (self.f / 'bin').mkdir()
        self.bin = self.f / 'bin' / 'event-vision-sdk-studio'
        shutil.copy('/bin/sleep', self.bin)
        self.new = self.f / 'new-studio'
        self.new.write_bytes(Path('/bin/sleep').read_bytes() + b'new build')
        self.new.chmod(0o755)
        (self.f / 'systemctl').write_text(SYSTEMCTL_STUB)
        (self.f / 'systemctl').chmod(0o755)
        self.mem(4096)
        subprocess.run([str(self.f / 'systemctl'), 'restart', 'studio.service'], check=True)
        self.prior = self.sha(self.bin)

    def tearDown(self):
        if (self.f / 'pid').exists():
            subprocess.run(['kill', '-9', (self.f / 'pid').read_text().strip()], stderr=subprocess.DEVNULL)
        shutil.rmtree(self.f, ignore_errors=True)

    def sha(self, path):
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()

    def mem(self, mb):
        (self.f / 'meminfo').write_text('MemAvailable:   %d kB\n' % (mb * 1024))

    def step(self, timeout_s, floor_mb, *cmd, wait=True):
        env = dict(os.environ, SYSTEMCTL=str(self.f / 'systemctl'), STUDIO_READY_CMD='cat %s' % (self.f / 'ready.json'),
                   READY_S='10', MEMINFO=str(self.f / 'meminfo'))
        p = subprocess.Popen(['bash', str(TOOLS / 'pi_step.sh'), str(self.f / 'state'), str(timeout_s), str(floor_mb), str(self.new), '--']
                             + list(cmd), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        if not wait:
            return p
        out = p.communicate(timeout=120)[0]
        return p.returncode, out

    def assert_restored(self, out):
        self.assertEqual(self.sha(self.bin), self.prior, out)
        pid = int((self.f / 'pid').read_text())
        self.assertEqual(self.sha('/proc/%d/exe' % pid), self.prior, out)
        self.assertEqual(json.loads((self.f / 'state' / 'restore.json').read_text())['restored'], True, out)

    def test_a_failing_step_puts_the_prior_binary_back(self):
        code, out = self.step(30, 64, 'bash', '-c', 'test "$(sha256sum %s | cut -c1-64)" = "%s" && exit 7' % (self.bin, self.sha(self.new)))
        self.assertEqual(code, 7, out)
        self.assert_restored(out)

    def test_a_step_past_its_time_is_stopped(self):
        t = time.time()
        code, out = self.step(2, 64, 'sleep', '60')
        self.assertLess(time.time() - t, 20, out)
        self.assertEqual(code, 124, out)
        self.assert_restored(out)

    def test_memavailable_below_the_floor_stops_the_step(self):
        t = time.time()
        p = self.step(60, 64, 'sleep', '60', wait=False)
        time.sleep(2)
        self.mem(16)
        out = p.communicate(timeout=60)[0]
        self.assertLess(time.time() - t, 25, out)
        self.assertNotEqual(p.returncode, 0, out)
        self.assertIn('fell below', out)
        self.assert_restored(out)

    def test_a_passing_step_also_ends_on_the_prior_binary(self):
        code, out = self.step(30, 64, 'true')
        self.assertEqual(code, 0, out)
        self.assert_restored(out)


if __name__ == '__main__':
    unittest.main()
