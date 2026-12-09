#!/usr/bin/env python3
"""Real Controller.run plus the real analyzer; only clock and host I/O are faked.

Fixtures deliberately remain under TMPDIR, including on Windows.
"""
import copy
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import unittest
from unittest import mock

import analyze_soak as analyzer
import checkpoint_receiver as receiver
import rerun_soak as soak
import test_rerun_soak as _rerun

LEFTOVERS = []


def sample(t, loss=0, age=None, rss=100_000_000):
    return {'type': 'sample', 'epoch': 1000+t, 'elapsed_s': t, 'run_id': 'deterministic-fixture',
            'workload_id': soak.WORKLOAD,
            'studio': {'pid': 7, 'start_ticks': 700, 'boot_id': 'boot',
                       'proc_age_s': t+4000 if age is None else age,
                       'proc_age_attested': True, 'age_source': 'proc_uptime_start_ticks',
                       'proc_uptime_s': (t+4000 if age is None else age)+7,
                       'clock_ticks_per_s': 100, 'rss_bytes': rss, 'hwm_bytes': rss, 'swap_bytes': 0, 'locked_bytes': rss,
                       'ctxt_switches': 1000 + t, 'acquired': {'seq': t + 1, 'mono_ns': (1000 + t) * 1_000_000_000},
                       'smaps': {'complete': True, 'mappings': 40, 'lockable_mappings': 38, 'unlocked_resident_bytes': 0,
                                 'unlocked': [], 'regions': {'[anon:ring]': {'rss_bytes': 60_000_000, 'swap_bytes': 0, 'mappings': 1}}},
                       'fds': 12, 'threads': 8},
            'camera_external_held': False, 'health': {'ok': True},
            'state_identity_attested': True,
            'host_memory': {'psi_some_total_us': 0, 'psi_full_total_us': 0, 'swap_total_bytes': 536_854_528,
                            'swap_free_bytes': 536_854_528, 'pswpin': 0, 'pswpout': 0, 'swap_owners': [], 'swap_owned_bytes': 0,
                            'acquired': {'seq': t + 1, 'mono_ns': (1000 + t) * 1_000_000_000 + 1000},
                            'swap_scan': {'complete': True, 'deadline_hit': False, 'scanned': 90, 'vanished': 0, 'unreadable': 0,
                                          'owners': 0, 'omitted_owners': 0, 'errors': []}},
            'state': {'history': {'step_ms': 1000, 'ev_s': [3] * 60}, 'memory_lock': {'locked': True, 'error': None},
                      'meters': {'stats': {'ev_s': 3}, 'ring': {'bytes': 60_000_000, 'max_bytes': 256_000_000},
                                 'memory': {'capacities': [{'name': 'ring', 'region': '[anon:ring]', 'cap_bytes': 256_000_000,
                                                            'allocated_bytes': 60_000_000,
                                                            'overflow_policy': 'evict_oldest', 'overflows': 0}]}, 'ledger': {
                'events_lost_hi': 0, 'live_unverified_generations': 0, 'live_lossy_generations': 0,
                'live_history': [], 'live_accounting': {
                    'state': 'clean', 'source_available': True, 'source_clean': True,
                    'record_clean': True, 'coverage_valid': True, 'terminal': True,
                    'clean_except_declared': True, 'health': {'branches': []},
                    'generation': 1, 'source_acquisition': 1, 'started_mono_us': 0,
                    'observed_mono_us': int((t+1)*1e6), 'source_scope': 'sdk_capture',
                    'source_ledger': {'records': [], 'anomalies': [], 'overlaps': []}}}}},
            'sensor': {'ok': True}, 'service': {'MainPID': 7, 'NRestarts': 0},
            'counters': {'meters.ledger.source_lost': loss}}


class Checkpoints(unittest.TestCase):
    controller = _rerun.FrozenFixture.controller
    def setUp(self):
        # Retain all owned fixtures; never use automatic TEMP cleanup.
        with mock.patch.object(self, 'addCleanup'):
            _rerun.FrozenFixture.setUp(self)
        LEFTOVERS.append(str(self.root))
        self.m['checkpoint_delivery'] = {'url': 'http://127.0.0.1:8765/soak/deterministic-fixture',
                                        'run_id': self.m['run_id'], 'timeout_s': 2,
                                        'retry_interval_s': 60, 'max_attempts': 3}
        for name in ('controller', 'analyzer'):
            p = Path(soak.__file__ if name == 'controller' else analyzer.__file__).resolve()
            self.m['artifacts'][name] = {'path': str(p), 'sha256': soak.sha256(p)}
        self.m['launcher'] = soak.launcher_policy(Path(soak.__file__).resolve().parent,
                                                  sys.executable, soak.sha256(sys.executable))
        self.m['provenance'].update(studio_sha256=self.m['artifacts']['studio']['sha256'])
        soak.atomic_json(self.manifest_path, self.m)

    def evidence(self, stop=86400, fail_at=None, short=False, growth=0):
        rows = [{'type': 'lifecycle', 'epoch': 1000, 'elapsed_s': 0, 'run_id': self.m['run_id'],
                 'source_run_id': 'manual', 'source_service_id': 'manual', 'service_id': 'manual',
                 'event': 'launch', 'pid': 7, 'start_ticks': 700, 'boot_id': 'boot', 'launch_id': 'live',
                 'exe_sha256':self.m['artifacts']['studio']['sha256']}]
        for t in range(0, stop+1, 60):
            r = sample(t, int(fail_at is not None and t >= fail_at), age=(t+1 if short else None))
            if fail_at is not None and t >= fail_at:
                r['studio']['rss_bytes'] = 600_000_000
            if growth:
                r['studio']['rss_bytes'] = r['studio']['hwm_bytes'] = 100_000_000 + int(growth*1e6*t/3600)
            rows.append(r)
        transition = copy.deepcopy(rows[1]); transition['type'] = 'transition'; rows.insert(2, transition)
        meta = {'run_id': self.m['run_id'], 'started_epoch': 1000, 'duration_seconds': 86400,
                'interval_seconds': 60, 'memory_policy': self.m['memory_policy'],
                'workload_id': soak.WORKLOAD, 'provenance': self.m['provenance'],
                'studio_run_id': 'manual', 'studio_service_id': 'manual'}
        capture = {'run_id': self.m['run_id'], 'exit_code': 0, 'frames': 1, 'events': 1, 'lost': 0,
                   'clean_except_declared': True, 'ledger': {'records': []}, 'ledger_sidecar_exists': True,
                   'status': 'completed', 'started_epoch': 8200, 'ended_epoch': 11800,
                   'provenance': self.m['provenance'],
                   'ledger_coverage': {'complete': True, 'run_id': self.m['run_id'],
                                       'started_epoch': 8200, 'ended_epoch': 11800}}
        return rows, meta, capture

    def run_clock(self, fail_at=None, missing=False, growth=0, delivery='ok', tamper=None):
        import fcntl
        clock = [1000.0]
        jobs = []
        rows, meta, capture = self.evidence(fail_at=fail_at, growth=growth)
        self.spawned = []
        self.m['locks']['owner'] = str(self.root/'owner.lock')
        # Production validation remains strict; the fixture redirects only the
        # kernel reservation path after constructing a validated controller.
        self.m['locks']['owner'] = '/tmp/pi_soak_owner.lock'
        c = self.controller()
        self.m['locks']['owner'] = str(self.root/'owner.lock')
        c.m['locks']['owner'] = self.m['locks']['owner']
        if tamper == 'analyzer':
            c.m['artifacts']['analyzer']['sha256'] = '0'*64

        def publish():
            elapsed = clock[0]-1000
            selected = [r for r in rows if r.get('elapsed_s', 0) <= elapsed]
            (self.root/'soak.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in selected))
            if elapsed >= 10800 and not missing:
                (self.root/'capture').mkdir(exist_ok=True)
                soak.atomic_json(self.root/'capture/capture.summary.json', capture)
            if elapsed >= 86400:
                soak.atomic_json(self.root/'sampler.complete.json', {'run_id': self.m['run_id'],
                    'completed': True, 'elapsed_s': 86400, 'started_epoch': 1000, 'ended_epoch': 87400})

        class Observer:
            pid = 99999991
            returncode = None
            def __init__(observer, *args, **kw):
                self.spawned.append(args[0] if args else kw.get('args'))
                soak.atomic_json(self.root/'sampler.meta.json', meta); publish()
            def poll(observer):
                if clock[0] >= 87400: observer.returncode = 0
                return observer.returncode
            def wait(observer, timeout=None): observer.returncode = 0; return 0
            def terminate(observer): observer.returncode = -15
            def kill(observer): observer.returncode = -9

        def sleep(seconds):
            clock[0] += min(600, seconds*600)
            publish()

        def job(entry):
            c.wait_to(entry['at_s']); jobs.append(entry['id'])

        def response(request, timeout=None):
            self_url = request.full_url if not isinstance(request, str) else request
            class Response:
                def __enter__(self): return self
                def __exit__(self, *args): pass
                def geturl(self): return self_url
                def read(self, size):
                    if isinstance(request, str): return b'{}'
                    data = json.loads(request.data)
                    return json.dumps({k:data[k] for k in ('run_id','name','sha256','bytes')}).encode()
            return Response()

        def post(request, timeout=None):
            if delivery == 'down':
                raise OSError('receiver unreachable')
            return response(request, timeout)

        identity = lambda pid: {'pid': pid, 'start_ticks': 123, 'boot_id': 'boot'}
        with mock.patch.object(soak.time, 'time', side_effect=lambda: clock[0]), \
             mock.patch.object(soak.time, 'monotonic', side_effect=lambda: clock[0]), \
             mock.patch.object(soak.time, 'sleep', side_effect=sleep), \
             mock.patch.object(soak.subprocess, 'Popen', Observer), \
             mock.patch.object(soak, 'process', side_effect=identity), \
             mock.patch.object(soak, 'verify_files'), \
             mock.patch.object(c, 'attest_launcher'), mock.patch.object(c, 'attest'), \
             mock.patch.object(c, 'snapshot', return_value={'service_pid':7, 'locks':[]}), \
             mock.patch.object(c, 'lifecycle'), mock.patch.object(c, 'audit_processes'), \
             mock.patch.object(c, 'admission', return_value=({'pid':7}, 4000)), \
             mock.patch.object(c, 'ready', return_value={'pid':7}), \
             mock.patch.object(c, 'scheduled_job', side_effect=job), \
             mock.patch.object(soak.subprocess, 'run', side_effect=lambda *a, **k: self.spawned.append(a[0] if a else k.get('args'))), \
             mock.patch.object(soak.subprocess, 'check_output', side_effect=lambda *a, **k: self.spawned.append(a[0] if a else k.get('args')) or b''), \
             mock.patch.object(soak.urllib.request, 'urlopen', side_effect=response), \
             mock.patch.object(soak, 'post_verdict', side_effect=post):
            result = c.run()
        terminal = soak.read_json(self.root/'rerun.complete.json')
        files = sorted(self.root.glob('rerun.checkpoint.*.json'))
        checkpoints = [soak.read_json(p) for p in files]
        print('CHECKPOINT_READBACK='+json.dumps([{'boundary':p['boundary_s'], 'verdict':p['verdict'],
              'infrastructure':p.get('infrastructure_reasons'),
              'rules':p.get('analysis',{}).get('promises')} for p in checkpoints]))
        with (self.root/'owner.lock').open('a+') as owner:
            fcntl.flock(owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return result, terminal, checkpoints, jobs, clock[0]-1000

    @unittest.skipIf(sys.platform == "win32", "the clock harness imports fcntl, which exists on POSIX only")
    def test_fail6_stops_real_run_before_later_worker(self):
        result, terminal, points, jobs, elapsed = self.run_clock(fail_at=21600)
        self.assertLessEqual(elapsed, 21600, 'CHECKPOINT_FIRST_FAIL_STOPS: real Controller.run passed6h')
        self.assertEqual(jobs, ['cli'], 'CHECKPOINT_FIRST_FAIL_STOPS: later worker launched')
        self.assertEqual([p['verdict'] for p in points], ['FAIL'])
        self.assertEqual(terminal['status'], 'failed_checkpoint')
        self.assertEqual(result, 2)

    @unittest.skipIf(sys.platform == "win32", "the clock harness imports fcntl, which exists on POSIX only")
    def test_pass6_fail12(self):
        result, terminal, points, jobs, elapsed = self.run_clock(fail_at=43200)
        self.assertEqual([p['verdict'] for p in points], ['PASS','FAIL'], 'CHECKPOINT_PREFIX_RULES_REQUIRED')
        self.assertLessEqual(elapsed, 43200)
        self.assertEqual(jobs, ['cli','yield10'])
        self.assertFalse(points[0]['full_24h_acceptance'])
        self.assertEqual(result, 2)

    @unittest.skipIf(sys.platform == "win32", "the clock harness imports fcntl, which exists on POSIX only")
    def test_all_pass_reaches24_and_proves_cleanup(self):
        result, terminal, points, jobs, elapsed = self.run_clock()
        self.assertEqual([p['boundary_s'] for p in points], [21600,43200,64800,86400], 'CHECKPOINT_SCHEDULE_REQUIRED')
        self.assertEqual([p['verdict'] for p in points], ['PASS']*4, 'CHECKPOINT_ALL_RULES_REQUIRED')
        self.assertEqual(jobs, ['cli','yield10','yield15','yield20'])
        self.assertTrue(points[-1]['full_24h_acceptance'])
        self.assertTrue(terminal['cleanup']['reservation_released'], 'CHECKPOINT_TERMINAL_AFTER_RELEASE')
        self.assertFalse(terminal['cleanup']['owned_children_alive'])
        self.assertEqual(result, 0)

    @unittest.skipIf(sys.platform == "win32", "the clock harness imports fcntl, which exists on POSIX only")
    def test_studio_service_never_touched_on_failure(self):
        self.run_clock(fail_at=21600)
        verbs = {'stop', 'restart', 'kill', 'start', 'reload', 'edit', 'disable', 'enable', 'mask', 'set-property', 'daemon-reload'}
        touched = [a for a in self.spawned if isinstance(a, (list, tuple)) and 'systemctl' in map(str, a) and verbs & set(map(str, a))]
        self.assertEqual(touched, [], 'CHECKPOINT_STUDIO_UNTOUCHED: stop path changed the studio service')

    @unittest.skipIf(sys.platform == "win32", "the clock harness imports fcntl, which exists on POSIX only")
    def test_steady_growth_fails_at_6h(self):
        result, terminal, points, jobs, elapsed = self.run_clock(growth=3)
        self.assertEqual([p['verdict'] for p in points], ['FAIL'], 'CHECKPOINT_THRESHOLD_UNCHANGED')
        self.assertTrue(any(f.startswith('incarnation 1 retained memory grew') for f in points[0]['analysis']['promises'][0]['failures']))
        self.assertEqual(terminal['product_failures'][0]['boundary_s'], 21600)
        self.assertEqual(terminal['product_failures'][0]['failed_rules'][0]['promise'], 'Bounded memory')

    @unittest.skipIf(sys.platform == "win32", "the clock harness imports fcntl, which exists on POSIX only")
    def test_unfinished_checkpoint_is_not_a_stop(self):
        result, terminal, points, jobs, elapsed = self.run_clock(missing=True)
        self.assertEqual(len(points), 4, 'CHECKPOINT_INCOMPLETE_NOT_STOP')
        self.assertTrue(all(p['verdict'] == 'INCOMPLETE' for p in points))
        self.assertEqual(terminal['status'], 'incomplete')
        self.assertEqual(result, 2)

    @unittest.skipIf(sys.platform == "win32", "the clock harness imports fcntl, which exists on POSIX only")
    def test_delivery_outage_never_stops_or_hides_a_pass(self):
        result, terminal, points, jobs, elapsed = self.run_clock(delivery='down')
        self.assertEqual([p['verdict'] for p in points], ['PASS']*4, 'CHECKPOINT_DELIVERY_IS_INFRASTRUCTURE')
        self.assertTrue(terminal['delivery_incomplete'])
        self.assertEqual(terminal['status'], 'incomplete')
        self.assertEqual(terminal['product_failures'], [])
        self.assertTrue(list(self.root.glob('rerun.delivery.rerun.checkpoint.21600.json.*.json')))

    @unittest.skipIf(sys.platform == "win32", "the clock harness imports fcntl, which exists on POSIX only")
    def test_failure_stops_even_when_delivery_is_down(self):
        result, terminal, points, jobs, elapsed = self.run_clock(fail_at=21600, delivery='down')
        self.assertEqual(terminal['status'], 'failed_checkpoint', 'CHECKPOINT_FAIL_STOPS_WITHOUT_DELIVERY')
        self.assertLessEqual(elapsed, 21600 + 1200)
        self.assertEqual(result, 2)

    @unittest.skipIf(sys.platform == "win32", "the clock harness imports fcntl, which exists on POSIX only")
    def test_changed_analyzer_makes_checkpoint_incomplete(self):
        result, terminal, points, jobs, elapsed = self.run_clock(tamper='analyzer')
        self.assertEqual([p['verdict'] for p in points], ['INCOMPLETE']*4, 'CHECKPOINT_ANALYZER_PINNED')
        self.assertIn('analyzer artifact changed', points[0]['infrastructure_reasons'][0])
        self.assertEqual(terminal['status'], 'incomplete')

    def test_prefix_ignores_data_after_boundary(self):
        rows, meta, capture = self.evidence(fail_at=30000)
        raw = ''.join(json.dumps(r)+'\n' for r in rows).encode()
        out = analyzer.analyze_prefix(raw, meta, None, capture, boundary_s=21600, observed_elapsed_s=21600)
        self.assertEqual(out['verdict'], 'PASS', 'CHECKPOINT_PREFIX_ONLY')
        self.assertGreater(out['records']['deferred_after_boundary'], 0)
        self.assertFalse(out['full_24h_acceptance'])
        self.assertIn('Full 24h exposure', [p['rule'] for p in out['not_yet_evaluable']], 'CHECKPOINT_NOT_YET_EVALUABLE_MARKED')
        with self.assertRaises(ValueError, msg='CHECKPOINT_BOUNDARY_UNOBSERVED'):
            analyzer.analyze_prefix(raw, meta, None, capture, boundary_s=21600, observed_elapsed_s=21599)
        with self.assertRaises(ValueError, msg='CHECKPOINT_BOUNDARY_SCHEDULE'):
            analyzer.analyze_prefix(raw, meta, None, capture, boundary_s=3600, observed_elapsed_s=21600)

    def test_verdict_files_are_immutable(self):
        path = self.root / 'verdict.json'
        soak.immutable_json(path, {'verdict': 'PASS'})
        with self.assertRaises(FileExistsError, msg='CHECKPOINT_VERDICT_IMMUTABLE'):
            soak.immutable_json(path, {'verdict': 'FAIL'})
        self.assertEqual(json.loads(path.read_text()), {'verdict': 'PASS'})

    def test_stable_input_defers_unfinished_record(self):
        path = self.root / 'tail.jsonl'
        path.write_bytes(b'{"a":1}\n{"b":')
        used, seal = soak.stable_input(path, jsonl=True)
        self.assertEqual(used, b'{"a":1}\n', 'CHECKPOINT_PARTIAL_TAIL_DEFERRED')
        self.assertEqual(seal['deferred_tail_bytes'], 5)
        self.assertEqual(seal['bytes'], 13)

    def test_receiver_url_is_exact(self):
        good = 'http://10.0.0.5:8765/soak/r1'
        self.assertEqual(soak.delivery_policy(good, 'r1')['url'], good)
        for bad in ('ftp://h/soak/r1', 'http://h/soak/other', 'http://h/soak/r1?x=1', 'http://h/soak/r1#f',
                    'http://u:p@h/soak/r1', 'http://h/soak/r1/', 'http:///soak/r1', 'http://h:0/soak/r1'):
            with self.assertRaises(soak.Incomplete, msg='CHECKPOINT_RECEIVER_URL_EXACT ' + bad):
                soak.delivery_policy(bad, 'r1')

    def serve(self, run_id, out_dir):
        server = receiver.make_server('127.0.0.1', 0, run_id, out_dir)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.shutdown)
        return server

    def test_real_delivery_reaches_receiver_and_redirect_is_refused(self):
        import http.server
        inbox = self.root / 'inbox'
        server = self.serve('deterministic-fixture', inbox)
        url = 'http://127.0.0.1:%d/soak/deterministic-fixture' % server.server_address[1]
        c = self.controller()
        c.m['checkpoint_delivery'] = soak.delivery_policy(url, c.m['run_id'])
        path = self.root / 'rerun.checkpoint.21600.json'
        soak.immutable_json(path, {'verdict': 'PASS'})
        proxy_hits = []

        class Proxy(http.server.BaseHTTPRequestHandler):
            def do_POST(h):
                proxy_hits.append(1)
                h.send_response(502)
                h.end_headers()

            def log_message(h, *a):
                pass
        proxy = http.server.ThreadingHTTPServer(('127.0.0.1', 0), Proxy)
        threading.Thread(target=proxy.serve_forever, daemon=True).start()
        self.addCleanup(proxy.shutdown)
        proxy_url = 'http://127.0.0.1:%d' % proxy.server_address[1]
        with mock.patch.dict(os.environ, {'http_proxy': proxy_url, 'HTTP_PROXY': proxy_url, 'no_proxy': '', 'NO_PROXY': ''}):
            c.deliver(path)
        self.assertEqual(proxy_hits, [], 'CHECKPOINT_PROXY_IGNORED')
        self.assertFalse(c.undelivered(), 'CHECKPOINT_REAL_DELIVERY')
        self.assertEqual((inbox / path.name).read_bytes(), path.read_bytes())
        # A second receiver that a redirect points at must never be contacted.
        hits = []

        class Sink(http.server.BaseHTTPRequestHandler):
            def do_POST(h):
                hits.append(1)
                h.send_response(200)
                h.end_headers()

            def log_message(h, *a):
                pass
        sink = http.server.ThreadingHTTPServer(('127.0.0.1', 0), Sink)
        threading.Thread(target=sink.serve_forever, daemon=True).start()
        self.addCleanup(sink.shutdown)

        class Redirect(http.server.BaseHTTPRequestHandler):
            def do_POST(h):
                h.send_response(307)
                h.send_header('Location', 'http://127.0.0.1:%d/soak/deterministic-fixture' % sink.server_address[1])
                h.send_header('Content-Length', '0')
                h.end_headers()

            def log_message(h, *a):
                pass
        hop = http.server.ThreadingHTTPServer(('127.0.0.1', 0), Redirect)
        threading.Thread(target=hop.serve_forever, daemon=True).start()
        self.addCleanup(hop.shutdown)
        c2 = self.controller()
        c2.m['checkpoint_delivery'] = soak.delivery_policy(
            'http://127.0.0.1:%d/soak/deterministic-fixture' % hop.server_address[1], c2.m['run_id'])
        path2 = self.root / 'rerun.checkpoint.43200.json'
        soak.immutable_json(path2, {'verdict': 'PASS'})
        c2.deliver(path2)
        self.assertTrue(c2.undelivered(), 'CHECKPOINT_REDIRECT_REFUSED')
        self.assertEqual(hits, [], 'CHECKPOINT_REDIRECT_REFUSED: verdict reached the redirect target')

    def test_receiver_refuses_changed_bytes_and_bad_hash(self):
        import urllib.error
        import urllib.request
        inbox = self.root / 'inbox2'
        server = self.serve('r1', inbox)

        def post(body):
            req = urllib.request.Request('http://127.0.0.1:%d/soak/r1' % server.server_address[1],
                                         data=json.dumps(body).encode(), method='POST')
            try:
                with urllib.request.urlopen(req, timeout=5) as r:
                    return r.status
            except urllib.error.HTTPError as e:
                return e.code

        def body(content, **kw):
            raw = content.encode()
            b = {'run_id': 'r1', 'name': 'rerun.checkpoint.21600.json', 'sha256': hashlib.sha256(raw).hexdigest(),
                 'bytes': len(raw), 'content': content}
            b.update(kw)
            return b
        self.assertEqual(post(body('A')), 200)
        self.assertEqual(post(body('A')), 200, 'CHECKPOINT_RECEIVER_IDEMPOTENT')
        self.assertEqual(post(body('B')), 409, 'CHECKPOINT_RECEIVER_ONCE')
        self.assertEqual(post(body('C', sha256='0'*64)), 400, 'CHECKPOINT_RECEIVER_HASH')
        self.assertEqual(post(body('C', name='../evil.json')), 400, 'CHECKPOINT_RECEIVER_NAME')
        self.assertEqual((inbox / 'rerun.checkpoint.21600.json').read_text(), 'A')


if __name__ == '__main__':
    try: unittest.main(verbosity=2)
    finally: print('CHECKPOINT_TEMP_LEFTOVERS='+json.dumps(LEFTOVERS))
