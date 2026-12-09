#!/usr/bin/env python3
"""Deterministic instrument regressions. Run with python -B; no camera access.

--original-dir runs the identical tests against the preserved input scripts.
Windows scratch is retained and listed; Linux uses its test-owned TMPDIR.
"""
import argparse
from contextlib import contextmanager
import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock

parser = argparse.ArgumentParser()
parser.add_argument('--original-dir', type=Path)
options, remaining = parser.parse_known_args()
root = options.original_dir or Path(__file__).parent

def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result

A = module('instrument_analyzer', root / 'analyze_soak.py')
S = module('instrument_sampler', root / 'sample_soak.py')
POLICY = {'rss_budget_bytes': 512_000_000, 'declared_epoch': 0,
          'minimum_steady_span_s': 3600, 'workloads': ['fixed'], 'predeclared': True}
TEMP_LEFTOVERS = []

@contextmanager
def scratch_directory():
    if os.name == 'nt':
        path = tempfile.mkdtemp(prefix='soak-instrument-')
        TEMP_LEFTOVERS.append(path)
        print('TEMP_LEFTOVER: ' + path)
        yield path
    else:
        with tempfile.TemporaryDirectory(prefix='soak-instrument-', dir=os.environ.get('TMPDIR')) as path:
            yield path

RING_POLICY = dict(POLICY, rss_budget_bytes=536_870_912, rss_base_bytes=280_870_912)

def row(t, pid=1, age=0, rss=100, threads=16, held=False, health=True, kind='sample', ring=0, ring_cap=256):
    return {'type': kind, '_time': t, '_line': int(t * 10 + 1), 'epoch': t,
            'elapsed_s': t, 'run_id': 'run', 'workload_id': 'fixed',
            'studio': {'pid': pid, 'start_ticks': pid * 100 if pid else None, 'proc_age_s': age,
                       'proc_age_attested': True, 'age_source': 'proc_uptime_start_ticks', 'boot_id': 'boot',
                       'clock_ticks_per_s': 100, 'proc_uptime_s': age + (pid or 0),
                       'rss_bytes': rss * 1_000_000, 'hwm_bytes': rss * 1_000_000,
                       'fds': 12, 'threads': threads},
            'camera_external_held': held, 'health': {'ok': health},
            'state': {'history': {'step_ms': 1000, 'ev_s': [3] * 60},
                      'meters': {'stats': {'ev_s': 3, 'packets': int(t)},
                                'ledger': {'events_lost_hi': None},
                                'ring': {'bytes': int(ring * 1_000_000), 'max_bytes': int(ring_cap * 1_000_000)}}},
            'sensor': {}, 'service': {'MainPID': 7, 'NRestarts': 0}, 'counters': {}}

def resources(rows, policy=POLICY):
    # The base API lacks policy; avoid a setup-only TypeError in red tests.
    import inspect
    args = [rows, [], 0]
    if 'policy' in inspect.signature(A.resource_analysis).parameters:
        args.append(policy)
    return A.resource_analysis(*args)

def loss(rows, capture=None):
    import inspect
    args = [rows, [], capture, Path('capture.json') if capture else None, None]
    if 'meta' in inspect.signature(A.loss_analysis).parameters:
        args.append({'run_id': 'run', 'started_epoch': 0,
                     'provenance': {'executable_sha256': 'a' * 64, 'source_commit': 'commit'}})
    return A.loss_analysis(*args)

def yield_rows():
    before = row(1, held=True, health=False, kind='transition')
    release = row(10, health=False, kind='transition')
    release['external_release'] = {'epoch': 10, 'elapsed_s': 10, 'last_held_epoch': 9, 'last_held_elapsed_s': 9}
    return [before, release]

def claims(rows, policy=None, capture=None):
    y, episodes = A.yield_analysis(rows)
    memory = resources(rows, policy or POLICY)
    if policy is not None and 'memory_policy' in memory:
        memory['memory_policy'] = policy
        memory['rss_budget_bytes'] = policy.get('rss_budget_bytes')
    result = {'completeness': {'complete': True}, 'resources': memory,
              'restarts': A.restart_analysis(rows, rows, episodes), 'yields': y,
              'loss': loss(rows, capture), 'diagnostics': A.diagnostics(rows, rows, episodes)}
    return {p['promise']: p for p in A.promises(result)}

def lifecycle(t, event, pid=1, **extra):
    return dict(type='lifecycle', _time=t, _line=int(t*10), monotonic_s=t,
                event=event, pid=pid, start_ticks=pid*100, launch_id='launch'+str(pid),
                boot_id='boot', exe_sha256='a'*64, run_id='run', service_id='studio', **extra)

def ready_row(t=20, pid=2):
    result = row(t, pid=pid, kind='transition')
    result['readiness'] = {'ready': True, 'identity_attested': True, 'pid': pid,
                           'start_ticks': pid*100, 'boot_id': 'boot', 'launch_id': 'launch'+str(pid),
                           'camera_generation': 1, 'camera_packets': 1, 'camera_events': 1,
                           'mono_us': 1_000_000, 'last_packet_mono_us': 900_000,
                           'camera_last_event_mono_us': 900_000,
                           'freshness_ms': 2000, 'source_state': 'streaming'}
    return result

class InstrumentRegression(unittest.TestCase):
    def test_actual_live_meter_has_priority(self):
        eps, _ = S.Sampler.event_metrics({'ev_s': 0, 'meters': {'live': {}, 'stats': {'ev_s': 53889}}})
        self.assertEqual(eps, 53889)

    def test_capacity_is_not_loss(self):
        self.assertNotEqual(A.counter_kind('meters.storage.lossless_ev_s'), 'data_loss')

    def test_display_decoder_is_not_record_loss(self):
        self.assertNotEqual(A.counter_kind('meters.ledger.decoder.before_base'), 'data_loss')

    def test_late_bounded_initialization_is_not_steady_leak(self):
        data = resources([row(8000, age=1, rss=7, threads=10), row(8060, age=61, rss=147), row(8120, age=121, rss=148)])
        self.assertEqual(data['incarnations'][0]['post_hour_samples'], 0)

    def test_thread_initialization_excluded(self):
        data = resources([row(8000, age=1, threads=10), row(12000, age=4001), row(15600, age=7601)])
        self.assertEqual(data['incarnations'][0]['threads_net_drift'], 0)

    def test_api_age_is_not_proc_attestation(self):
        rows = [row(8000, age=8000), row(12000, age=12000)]
        for r in rows:
            r['studio'].pop('proc_age_attested')
            r['state']['mono_us'] = r['_time'] * 1e6
        self.assertEqual(resources(rows)['post_hour_samples'], 0)

    def test_continuing_leak_threshold_preserved(self):
        data = resources([row(8000, age=4000, rss=100), row(11600, age=7600, rss=102)])
        self.assertGreaterEqual(data['incarnations'][0]['rss_slope_mb_per_hour'], 1)

    def test_real_leak_still_fails_promise(self):
        result = claims(self.steady(lambda h: 90 + 2 * h))
        self.assertEqual(result['Bounded memory']['verdict'], 'FAIL')

    def test_absolute_budget_still_fails(self):
        result = claims([row(8000, age=4000, rss=600), row(11600, age=7600, rss=600)])
        self.assertEqual(result['Bounded memory']['verdict'], 'FAIL')
        self.assertIn('absolute RSS budget exceeded', result['Bounded memory']['failures'])

    def test_short_lived_process_never_passes(self):
        result = claims([row(8000, age=1), row(8060, age=61)])
        self.assertNotEqual(result['Bounded memory']['verdict'], 'PASS')
        self.assertTrue(any('insufficient' in x for x in result['Bounded memory']['unverified_reasons']))

    def test_sufficient_attested_stable_memory_can_pass(self):
        result = claims(self.steady(lambda h: 90))
        self.assertEqual(result['Bounded memory']['verdict'], 'PASS')

    def test_retrospective_budget_cannot_pass(self):
        policy = dict(POLICY, predeclared=False)
        result = claims([row(8000, age=4000), row(11600, age=7600)], policy)
        self.assertNotEqual(result['Bounded memory']['verdict'], 'PASS')

    def test_aliases_count_once(self):
        rows = [row(1), row(2)]
        for r, n in zip(rows, (0, 10)):
            r['counters'] = {'meters.ledger.before_base': n, 'meters.ledger.decoder.before_base': n}
        counters = loss(rows)['counters']
        self.assertEqual(len(counters), 1)
        self.assertEqual(sum(x['positive_delta'] for x in counters.values()), 10)

    def test_real_source_loss_still_classified(self):
        self.assertEqual(A.counter_kind('meters.ledger.source_lost'), 'data_loss')
        rows = [row(1), row(2)]
        for r, n in zip(rows, (0, 10)):
            r['counters'] = {'meters.ledger.source_lost': n}
        self.assertEqual(loss(rows)['counters']['meters.ledger.source_lost']['unattributed_positive_delta'], 10)
        self.assertEqual(claims(rows)['No loss outside declared records']['verdict'], 'FAIL')

    def test_out_of_window_capture_rejected(self):
        capture = {'exit_code': 0, 'frames': 1, 'events': 1, 'lost': 0,
                   'clean_except_declared': True, 'ledger': {'records': []},
                   'status': 'completed', 'started_epoch': 20, 'ended_epoch': 30}
        reasons = loss([row(100), row(200)], capture)['capture_unverified_reasons']
        self.assertTrue(any('overlap' in x for x in reasons), reasons)

    def test_capture_requires_matching_run_and_provenance(self):
        capture = {'exit_code': 0, 'frames': 1, 'events': 1, 'lost': 0,
                   'clean_except_declared': True, 'ledger': {'records': []},
                   'status': 'completed', 'started_epoch': 110, 'ended_epoch': 190,
                   'run_id': 'other'}
        reasons = loss([row(100), row(200)], capture)['capture_unverified_reasons']
        self.assertTrue(any('run' in x for x in reasons), reasons)
        self.assertTrue(any('provenance' in x for x in reasons), reasons)

    def test_http_alone_does_not_recover_camera(self):
        rows = yield_rows() + [row(20, pid=2, kind='transition')]
        result, _ = A.yield_analysis(rows)
        self.assertEqual(result['resumed_yields'], 0)

    def test_fresh_camera_generation_can_recover(self):
        result, _ = A.yield_analysis(yield_rows() + [ready_row()])
        self.assertEqual(result['resumed_yields'], 1)
        self.assertEqual(result['episodes'][0]['verdict'], 'PASS')

    def test_stale_packets_and_zero_events_cannot_recover(self):
        for field, value in [('last_packet_mono_us', -10_000_000), ('camera_events', 0),
                             ('camera_last_event_mono_us', -10_000_000), ('start_ticks', 0), ('ready', False)]:
            r = ready_row()
            r['readiness'][field] = value
            result, _ = A.yield_analysis(yield_rows() + [r])
            self.assertEqual(result['resumed_yields'], 0, field)

    def test_real_deadline_miss_still_fails(self):
        result, _ = A.yield_analysis(yield_rows() + [row(41, health=False, kind='transition'), ready_row(42)])
        self.assertEqual(result['episodes'][0]['verdict'], 'FAIL')

    def test_wall_clock_step_does_not_replace_monotonic_bounds(self):
        late = row(111, health=False, kind='transition')
        late['elapsed_s'] = 11
        ready = ready_row(112)
        ready['elapsed_s'] = 12
        ready['camera_recovery'] = {'epoch':112, 'elapsed_s':12}
        result, _ = A.yield_analysis(yield_rows() + [late, ready])
        attempt = result['episodes'][0].get('attempts', [result['episodes'][0]])[0]
        self.assertEqual(attempt['recovery_lower_bound_s'], 1)
        self.assertEqual(attempt['recovery_upper_bound_s'], 3)
        self.assertEqual(result['episodes'][0]['verdict'], 'PASS')

    def test_old_generation_cannot_satisfy_resume(self):
        initial = ready_row(0, pid=1)
        result, _ = A.yield_analysis([initial] + yield_rows() + [ready_row(20, pid=1)])
        self.assertEqual(result['resumed_yields'], 0)

    def test_later_outage_cannot_rewrite_first_http_recovery(self):
        result, _ = A.yield_analysis(yield_rows() + [row(20, pid=2, kind='transition'),
                                                   row(100, pid=2, health=False, kind='transition')])
        self.assertNotEqual(result['episodes'][0]['verdict'], 'FAIL')

    def test_richer_receipt_survives_earlier_full_sample(self):
        sample = row(41, pid=2)
        receipt = row(41.1, pid=2, kind='transition')
        receipt['external_release'] = {'epoch': 10, 'elapsed_s': 10, 'last_held_epoch': 9}
        receipt['healthy_recovery'] = {'epoch': 41.1, 'elapsed_s': 41.1,
                                       'last_unhealthy_epoch': 40.5, 'last_unhealthy_elapsed_s': 40.5}
        result, _ = A.yield_analysis(yield_rows() + [sample, receipt])
        self.assertEqual(result['episodes'][0]['verdict'], 'FAIL')

    def test_interrupted_release_is_retained(self):
        rows = yield_rows() + [row(15, held=True, health=False, kind='transition'),
                               row(20, health=False, kind='transition'), row(60, health=False, kind='transition')]
        result, _ = A.yield_analysis(rows)
        attempts = [a for e in result['episodes'] for a in e.get('attempts', [])]
        self.assertEqual(len(attempts), 2)
        self.assertEqual(attempts[0]['status'], 'interrupted')
        self.assertEqual(result['episodes'][-1]['verdict'], 'FAIL')

    def test_lock_alone_does_not_excuse_replacement(self):
        rows = yield_rows() + [row(15, pid=2, kind='transition')]
        y, episodes = A.yield_analysis(rows)
        result = A.restart_analysis(rows, [r for r in rows if r['type'] == 'sample'], episodes)
        self.assertEqual(result['expected_studio_pid_changes'], 0)
        self.assertEqual(result['unexpected_studio_pid_changes'], 1)

    def test_matching_lifecycle_receipts_allow_expected_replacement(self):
        rows = [lifecycle(0, 'launch'), row(1), lifecycle(2, 'stop_intent', reason='camera_yield'),
                lifecycle(3, 'child_exit', reason='declared', stop_reason='camera_yield', status=0),
                lifecycle(4, 'ownership_release'), lifecycle(5, 'launch', pid=2), row(6, pid=2)]
        result = A.restart_analysis(rows, [r for r in rows if r['type']=='sample'], [])
        self.assertEqual(result['expected_studio_pid_changes'], 1)
        for missing in ('launch', 'stop_intent', 'child_exit', 'ownership_release'):
            subset = [r for r in rows if r.get('event') != missing]
            result = A.restart_analysis(subset, [r for r in subset if r['type']=='sample'], [])
            self.assertEqual(result['expected_studio_pid_changes'], 0, missing)

    def test_undeclared_child_death_fails_without_replacement(self):
        rows = [lifecycle(0, 'launch'), lifecycle(10, 'child_exit', reason='unexpected', signal=9)]
        result = A.restart_analysis(rows, [], [])
        self.assertTrue(result.get('unexplained_child_exits'))

    def test_sampler_records_swap_owners_and_memory_pressure(self):
        with scratch_directory() as scratch:
            proc = Path(scratch)
            for pid, name, swap in ((11, 'studio', 0), (12, 'python3', 300), (13, 'Xwayland', 4000)):
                (proc / str(pid)).mkdir()
                (proc / str(pid) / 'status').write_text(f'Name:\t{name}\nVmSwap:\t{swap} kB\n')
            (proc / 'meminfo').write_text('SwapTotal: 524272 kB\nSwapFree: 0 kB\n')
            (proc / 'vmstat').write_text('pswpin 7\npswpout 9\n')
            (proc / 'pressure').mkdir()
            (proc / 'pressure' / 'memory').write_text('some avg10=0.50 avg60=0.10 avg300=0.00 total=1200\n'
                                                      'full avg10=0.00 avg60=0.00 avg300=0.00 total=300\n')
            sampler = S.Sampler.__new__(S.Sampler)
            sampler.proc = proc
            errors = []
            result = sampler.host_memory(errors)
            self.assertEqual(errors, [])
            self.assertEqual(result['swap_total_bytes'] - result['swap_free_bytes'], 524272 * 1024)
            self.assertEqual((result['pswpin'], result['pswpout'], result['psi_full_total_us']), (7, 9, 300))
            self.assertEqual([x['name'] for x in result['swap_owners']], ['Xwayland', 'python3'])
            self.assertEqual(result['swap_owned_bytes'], 4300 * 1024)
            self.assertEqual((result['swap_scan']['complete'], result['swap_scan']['scanned'], result['swap_scan']['omitted_owners']),
                             (True, 3, 0))

    def swap_proc(self, scratch, owners):
        proc = Path(scratch)
        for pid, swap in owners:
            (proc / str(pid)).mkdir()
            (proc / str(pid) / 'status').write_text(f'Name:\tp{pid}\nVmSwap:\t{swap} kB\n')
        sampler = S.Sampler.__new__(S.Sampler)
        sampler.proc = proc
        return sampler

    def test_sampler_keeps_the_largest_swap_owners_and_counts_the_rest(self):
        with scratch_directory() as scratch:
            sampler = self.swap_proc(scratch, [(100 + n, (n + 1) * 10) for n in range(15)])
            result = sampler.host_memory([])
            self.assertEqual([x['pid'] for x in result['swap_owners']], list(range(114, 104, -1)))
            self.assertEqual((result['swap_scan']['owners'], result['swap_scan']['omitted_owners']), (15, 5))
            self.assertEqual(result['swap_owned_bytes'], sum((n + 1) * 10 for n in range(15)) * 1024)
            self.assertTrue(result['swap_scan']['complete'])

    def test_sampler_reports_an_incomplete_swap_scan(self):
        with scratch_directory() as scratch:
            sampler = self.swap_proc(scratch, [(101, 10), (102, 20)])
            (Path(scratch) / '103' / 'status').mkdir(parents=True)
            scan = sampler.host_memory([])['swap_scan']
            self.assertEqual((scan['complete'], scan['unreadable'], len(scan['errors'])), (False, 1, 1))
            original = S.SWAP_SCAN_SECONDS
            S.SWAP_SCAN_SECONDS = -1
            try:
                scan = sampler.host_memory([])['swap_scan']
            finally:
                S.SWAP_SCAN_SECONDS = original
            self.assertEqual((scan['complete'], scan['deadline_hit'], scan['scanned']), (False, True, 0))

    def test_sampler_reads_lock_coverage_and_capacity_regions_from_smaps(self):
        smaps = ('aaaa0000-aaab0000 rw-p 00000000 00:00 0                          [anon:ring]\n'
                 'Rss:                4096 kB\nSwap:                  0 kB\nVmFlags: rd wr mr mw me lo ac \n'
                 'ffff0000-ffff1000 r-xp 00000000 b3:02 123                        /usr/lib/libc.so.6\n'
                 'Rss:                 100 kB\nSwap:                  0 kB\nVmFlags: rd ex mr mw me lo \n'
                 'ffff2000-ffff3000 r--p 00000000 00:00 0                          [vvar]\n'
                 'Rss:                   4 kB\nSwap:                  0 kB\nVmFlags: rd mr pf io de dd \n'
                 'ffff4000-ffff8000 rw-p 00000000 00:00 0 \n'
                 'Rss:                   8 kB\nSwap:                  0 kB\nVmFlags: rd wr mr mw me ac \n')
        result = S.parse_smaps(smaps)
        self.assertEqual((result['complete'], result['mappings'], result['lockable_mappings']), (True, 4, 3))
        self.assertEqual(result['unlocked_resident_bytes'], 8 * 1024)
        self.assertEqual(result['regions'], {'[anon:ring]': {'rss_bytes': 4096 * 1024, 'swap_bytes': 0, 'mappings': 1}})
        self.assertFalse(S.parse_smaps(smaps.replace('VmFlags: rd wr mr mw me ac \n', ''))['complete'])

    def test_sampler_attests_each_memory_reading(self):
        with scratch_directory() as scratch:
            proc = Path(scratch)
            base = proc / '1'
            (base / 'fd').mkdir(parents=True)
            fields = ['0'] * 20
            fields[19] = '5000'
            (base / 'stat').write_text('1 (event-vision-sdk-studio) ' + ' '.join(fields))
            (base / 'status').write_text('VmRSS: 100 kB\nVmHWM: 120 kB\nVmSwap: 0 kB\nVmLck: 100 kB\nThreads: 16\nPPid: 7\n'
                                         'voluntary_ctxt_switches: 40\nnonvoluntary_ctxt_switches: 2\n')
            (base / 'smaps').write_text('aaaa0000-aaab0000 rw-p 00000000 00:00 0 [anon:ring]\nRss: 4 kB\nSwap: 0 kB\nVmFlags: rd wr lo \n')
            (base / 'exe').write_bytes(b'fixture-executable')
            (base / 'cgroup').write_text('0::/studio.service\n')
            (proc / 'uptime').write_text('4000 3000\n')
            (proc / 'meminfo').write_text('SwapTotal: 0 kB\nSwapFree: 0 kB\n')
            (proc / 'vmstat').write_text('pswpin 0\npswpout 0\n')
            sampler = S.Sampler.__new__(S.Sampler)
            sampler.proc, sampler.boot_id, sampler.identity_cache = proc, 'boot', {}
            sampler.studio_pid = lambda errors: 1
            errors = []
            with mock.patch.object(S.os, 'sysconf', create=True, return_value=100):
                first, second = sampler.studio(errors), sampler.studio(errors)
            host = sampler.host_memory(errors)
            self.assertEqual(first['ctxt_switches'], 42)
            self.assertEqual(first['smaps']['regions']['[anon:ring]']['rss_bytes'], 4096)
            self.assertEqual((first['acquired']['seq'], second['acquired']['seq']), (1, 2))
            if time.get_clock_info('monotonic').resolution < 1e-3:
                self.assertGreater(second['acquired']['mono_ns'], first['acquired']['mono_ns'])
            else:
                self.assertGreaterEqual(second['acquired']['mono_ns'], first['acquired']['mono_ns'])
            self.assertEqual(host['acquired']['seq'], 1)

    def test_sampler_reads_attested_proc_age(self):
        with scratch_directory() as scratch:
            proc = Path(scratch)
            base = proc / '1'
            (base / 'fd').mkdir(parents=True)
            fields = ['0']*20
            fields[19] = '5000'
            (base/'stat').write_text('1 (event-vision-sdk-studio) ' + ' '.join(fields))
            (base/'status').write_text('VmRSS: 100 kB\nVmHWM: 120 kB\nVmSwap: 0 kB\nVmLck: 0 kB\nThreads: 16\nPPid: 7\n'
                                       'voluntary_ctxt_switches: 9\nnonvoluntary_ctxt_switches: 1\n')
            (base/'smaps').write_text('aaaa0000-aaab0000 rw-p 00000000 00:00 0 [heap]\nRss: 4 kB\nSwap: 0 kB\nVmFlags: rd wr \n')
            (base/'exe').write_bytes(b'fixture-executable')
            (base/'cmdline').write_bytes(b'/fixture/event-vision-sdk-studio\0')
            (base/'cgroup').write_text('0::/studio.service\n')
            (proc/'uptime').write_text('4000 3000\n')
            sampler = S.Sampler.__new__(S.Sampler)
            sampler.proc, sampler.boot_id, sampler.identity_cache = proc, 'boot', {}
            sampler.studio_pid = lambda errors: 1
            errors = []
            with mock.patch.object(S.os, 'sysconf', create=True, return_value=100):
                result = sampler.studio(errors)
            self.assertEqual(result.get('proc_age_s'), 3950)
            self.assertTrue(result.get('proc_age_attested'))
            self.assertEqual(errors, [])
            sampler.manifest = {'provenance': {'studio_sha256': result['exe_sha256']}}
            sampler.run_id, sampler.started_mono, sampler.managed_launches = 'run', 0, {}
            payload = ready_row(pid=1)['readiness']
            payload.update(start_ticks=5000, run_id='run', service_id='studio',
                           exe_sha256=result['exe_sha256'], launch_id=result['launch_id'])
            sampler.http = lambda *args, **kwargs: (200, copy.deepcopy(payload))
            self.assertFalse(sampler.readiness(result)['identity_attested'], 'unmanaged fallback process earned proof')
            sampler.managed_launches[(1, 5000)] = dict(payload)
            self.assertTrue(sampler.readiness(result)['ready'])
            payload['camera_events'] = 0
            self.assertFalse(sampler.readiness(result)['ready'])
            payload['camera_events'] = 1
            sampler.source_run_id, sampler.source_service_id = 'manual', 'manual'
            sampler.baseline_receipts = []
            sampler.args = type('Args', (), {'workload_id':'fixed'})()
            sampler.wrapper_log = proc / 'studio_lifecycle.jsonl'
            sampler.wrapper_key, sampler.wrapper_offset = None, 0
            event = dict(event='launch', unix_s=1, monotonic_s=1, pid=1, start_ticks=5000,
                         launch_id=result['launch_id'], boot_id='boot', exe_sha256=result['exe_sha256'],
                         run_id='manual', service_id='manual', wrapper_pid=7, parent_pid=7)
            sampler.wrapper_log.write_bytes(('junk\n'+json.dumps(event)+'\n').encode())
            (proc/'7').mkdir()
            (proc/'7'/'cmdline').write_bytes(b'python3\0/opt/studio_yield.py\0')
            sampler.is_studio = lambda pid: pid == 1
            sampler.managed_launches = {}
            if not hasattr(sampler, 'seed_lifecycle_baseline'):
                self.fail('initial lifecycle baseline is not attested')
            with mock.patch.object(S.os, 'sysconf', create=True, return_value=100):
                sampler.seed_lifecycle_baseline()
            self.assertEqual(len(sampler.baseline_receipts), 1)
            baseline = sampler.baseline_receipts[0]
            self.assertEqual(baseline['run_id'], 'run')
            self.assertEqual(baseline['source_run_id'], 'manual')
            self.assertEqual(baseline['baseline_receipt']['original'], event)
            self.assertEqual(baseline['baseline_receipt']['offset'], len('junk\n'))
            self.assertEqual(baseline['baseline_receipt']['scanned_bytes_sha256'], hashlib.sha256(sampler.wrapper_log.read_bytes()).hexdigest())
            boot_path = proc/'sys/kernel/random'
            boot_path.mkdir(parents=True)
            (boot_path/'boot_id').write_text('boot\n')
            manifest = proc/'manifest.json'
            manifest.write_text(json.dumps({'run_id':'run', 'studio_run_id':'manual', 'studio_service_id':'manual',
                                             'provenance':{'studio_sha256':result['exe_sha256']}}))
            args = type('Args', (), dict(output=str(proc/'observer.jsonl'), studio_dir=str(proc),
                                         wrapper_log=str(sampler.wrapper_log), proc_root=str(proc),
                                         duration_seconds=1, run_id='run', manifest=str(manifest), workload_id='fixed'))()
            with mock.patch.object(S.os, 'sysconf', create=True, return_value=100):
                created = S.Sampler(args)
            try:
                self.assertEqual(len(created.baseline_receipts), 1, 'startup skipped actual launch baseline')
            finally:
                os.close(created.fd)
            payload.update(run_id='manual', service_id='manual')
            self.assertTrue(sampler.readiness(result)['ready'])
            payload['run_id'] = 'foreign'
            self.assertFalse(sampler.readiness(result)['ready'])

    def test_valid_capture_can_count_only_its_covered_interval(self):
        capture = {'exit_code': 0, 'frames': 1, 'events': 1, 'lost': 0,
                   'clean_except_declared': True, 'ledger': {'records': []}, 'ledger_sidecar_exists': True,
                   'status': 'completed', 'started_epoch': 110, 'ended_epoch': 190, 'run_id': 'run',
                   'provenance': {'executable_sha256': 'a'*64, 'source_commit': 'commit'},
                   'ledger_coverage': {'complete': True, 'run_id': 'run', 'started_epoch': 110, 'ended_epoch': 190}}
        result = loss([row(100), row(200)], capture)
        self.assertEqual(result['capture_unverified_reasons'], [])
        self.assertTrue(result['capture'].get('accepted_for_window'))
        self.assertEqual(result['unknown_loss_upper_bound_samples'], 2)
        capture.update(status='failed', exit_code=1, clean_except_declared=False)
        promise = claims([row(100), row(200)], capture=capture)['No loss outside declared records']
        self.assertEqual(promise['verdict'], 'FAIL', 'matching failed capture was reduced to unknown')

    def test_scoped_sdk_proof_resolves_declared_only_unknown_upper_bound(self):
        r = row(100)
        r['state_identity_attested'] = True
        ledger = {'events_lost_hi': None, 'live_unverified_generations': 0, 'live_lossy_generations': 0,
                  'live_accounting': {'source_available': True, 'record_clean': True, 'coverage_valid': True,
                                      'clean_except_declared': True, 'generation': 1, 'source_acquisition': 5,
                                      'started_mono_us': 0, 'observed_mono_us': 100, 'finish_error': None,
                                      'source_scope': 'sdk_capture', 'source_ledger': {'records': [], 'anomalies': [], 'overlaps': []}}}
        r['state']['meters']['ledger'] = ledger
        if hasattr(A, 'authoritative_source_proof'):
            self.assertTrue(A.authoritative_source_proof(ledger, r))
        self.assertEqual(loss([r])['unknown_loss_upper_bound_samples'], 0)
        for flag in ('source_available', 'record_clean', 'coverage_valid', 'clean_except_declared'):
            ledger['live_accounting'][flag] = False
            self.assertEqual(loss([r])['unknown_loss_upper_bound_samples'], 1, flag)
            ledger['live_accounting'][flag] = True

    def test_terminal_receipt_is_bound_to_frozen_launch_identity(self):
        if not hasattr(A, 'loss_evidence_rows'):
            self.fail('terminal accounting is not ingested')
        r = row(100)
        receipt = lifecycle(110, 'terminal_accounting', accounting={'terminal': True})
        meta = {'run_id':'run', 'provenance':{'studio_sha256':'a'*64}}
        rows, count = A.loss_evidence_rows([r], [lifecycle(0, 'launch'), receipt], meta)
        self.assertEqual(count, 1)
        self.assertTrue(rows[-1]['state']['meters']['ledger']['live_accounting']['terminal'])
        receipt['run_id'] = 'foreign-run'
        _, count = A.loss_evidence_rows([r], [lifecycle(0, 'launch'), receipt], meta)
        self.assertEqual(count, 0)

    def test_terminal_record_failure_after_last_sample_fails(self):
        if not hasattr(A, 'loss_evidence_rows'):
            self.fail('terminal accounting is not ingested')
        baseline = row(100)
        baseline['state_identity_attested'] = True
        live = {'terminal':False, 'state':'clean', 'source_available':True, 'source_scope':'sdk_capture',
                'source_ledger':{'records':[], 'anomalies':[], 'overlaps':[]}, 'source_acquisition':1,
                'source_clean':True, 'clean_except_declared':True, 'record_clean':True, 'coverage_valid':True,
                'generation':1, 'started_mono_us':1, 'observed_mono_us':100, 'events_lost':0, 'events_lost_hi':0}
        baseline['state']['meters']['ledger'] = {'state':'clean', 'live_accounting':live,
                                               'live_unverified_generations':0, 'live_lossy_generations':0}
        baseline['counters'] = {'meters.ledger.rec_unwritten':0, 'meters.ledger.source_lost':0}
        terminal = copy.deepcopy(live)
        terminal.update(terminal=True, state='lossy', record_clean=False, events_lost_hi=None,
                        health={'branches':[{'name':'record', 'written':10, 'unwritten':7, 'failed':'disk write failed'}],
                                'lanes':[{'name':'record', 'lost':0}]})
        receipt = lifecycle(110, 'terminal_accounting', accounting=terminal)
        meta = {'run_id':'run', 'provenance':{'studio_sha256':'a'*64}}
        loss_result = A.loss_analysis([baseline], [], None, None, None, meta, [lifecycle(0,'launch'), receipt])
        result = {'completeness':{'complete':True}, 'resources':resources([baseline]),
                  'restarts':A.restart_analysis([baseline],[baseline],[]), 'yields':A.yield_analysis([baseline])[0],
                  'loss':loss_result, 'diagnostics':A.diagnostics([baseline],[baseline],[])}
        promise = {p['promise']:p for p in A.promises(result)}['No loss outside declared records']
        self.assertEqual(promise['verdict'], 'FAIL', promise)

    def test_jsonl_parser_rejects_nan_and_malformed_rows(self):
        with scratch_directory() as scratch:
            path = Path(scratch) / 'bad.jsonl'
            path.write_text('{"type":"sample","epoch":NaN}\nnot json\n[]\n')
            rows, errors = A.read_rows(path)
            self.assertEqual(rows, [])
            self.assertEqual(len(errors), 3)

    def test_cli_runs_full_synthetic_window_without_accepting_missing_proofs(self):
        with scratch_directory() as scratch:
            folder = Path(scratch)
            records = [row(t, age=4000+t) for t in range(0, 86401, 60)]
            for r in records:
                r['sensor'] = {'source': 'genx320'}
            source, meta, done, output = [folder / x for x in ('soak.jsonl', 'meta.json', 'done.json', 'analysis.json')]
            source.write_text(''.join(json.dumps(r)+'\n' for r in records))
            meta.write_text(json.dumps({'run_id':'run', 'started_epoch':0, 'duration_seconds':86400,
                                       'interval_seconds':60, 'memory_policy':POLICY}))
            done.write_text(json.dumps({'run_id':'run', 'completed':True, 'elapsed_s':86400,
                                       'finished_epoch':86400, 'rows':{'sample':1441}}))
            command = [sys.executable, '-B', str(root/'analyze_soak.py'), str(source),
                       '--meta', str(meta), '--done', str(done), '--output-json', str(output)]
            result = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, check=False)
            self.assertEqual(result.returncode, 0, result.stdout)
            analysis = json.loads(output.read_text())
            self.assertEqual(analysis['records']['samples'], 1441)
            self.assertEqual(analysis['parse_errors'], [])
            promises = {x['promise']:x for x in analysis['promises']}
            self.assertEqual(promises['Bounded memory']['verdict'], 'PASS')
            self.assertNotEqual(promises['No loss outside declared records']['verdict'], 'PASS')
            self.assertNotEqual(promises['No unexpected restarts']['verdict'], 'PASS')

    def test_diagnostics_use_real_eps(self):
        r = row(100)
        r['event_rate_eps'] = 0
        result = A.diagnostics([r], [r], [])
        self.assertEqual(result['zero_eps_gap_count'], 0)

    def test_overdue_outage_is_not_external_ownership(self):
        rows = yield_rows() + [row(60, pid=None, health=False)]
        _, episodes = A.yield_analysis(rows)
        result = A.diagnostics([rows[-1]], rows, episodes)['health']
        self.assertEqual(result.get('failed_overdue_recovery', 0), 1)
        self.assertEqual(result['failed_during_declared_yield'], 0)

    def test_yield_then_resumed_studio_needs_no_terminal_from_the_running_incarnation(self):
        rows, lifecycle_rows, meta, capture = soak_shaped_run()
        verdict = soak_loss_promise(rows, lifecycle_rows, meta, capture)
        self.assertEqual(verdict['loss']['terminal_accounting_unverified_incarnations'], 0, verdict['loss'])
        self.assertEqual(verdict['promise']['verdict'], 'PASS', verdict['promise'])
        without_receipt = [r for r in lifecycle_rows if r['event'] != 'terminal_accounting']
        self.assertEqual(soak_loss_promise(rows, without_receipt, meta, capture)['loss']['terminal_accounting_unverified_incarnations'], 1)
        exited = lifecycle_rows + [lifecycle(rows[-1]['_time'] + 1, 'child_exit', pid=2)]
        self.assertEqual(soak_loss_promise(rows, exited, meta, capture)['loss']['terminal_accounting_unverified_incarnations'], 1)
        vanished = rows + [row(rows[-1]['_time'] + 60, pid=None)]
        self.assertEqual(soak_loss_promise(vanished, lifecycle_rows, meta, capture)['loss']['terminal_accounting_unverified_incarnations'], 1)

    def test_pidless_sample_or_resumed_process_cannot_hide_loss(self):
        gap = [row(0, age=5000), row(60, age=5060), row(120, pid=None), row(180, age=5180)]
        gap[-1]['counters'] = {'meters.ledger.source_lost': 50}
        for r in gap[:2]:
            r['counters'] = {'meters.ledger.source_lost': 0}
        self.assertEqual(claims(gap)['No loss outside declared records']['verdict'], 'FAIL')
        rows, _, _, _ = soak_shaped_run()
        resumed = next(r for r in rows if pid_of_row(r) == 2)
        resumed['counters'] = {'meters.ledger.source_lost': 50}
        resumed['state']['meters']['ledger'] = {'events_lost_hi': None}
        self.assertEqual(claims(rows)['No loss outside declared records']['verdict'], 'FAIL')
        preexisting = [row(0, age=5000), row(60, age=5060)]
        for r in preexisting:
            r['counters'] = {'meters.ledger.source_lost': 50}
        self.assertEqual(claims(preexisting)['No loss outside declared records']['verdict'], 'UNVERIFIED')

    def test_short_incarnation_slope_is_unknown_not_failed(self):
        short = [row(10000 + a, age=a, rss=100 + 0.02 * (a - 3610) / 40) for a in (3610, 3630, 3650)]
        promise = claims(short, policy=POLICY)['Bounded memory']
        self.assertFalse(any('slope' in f for f in promise['failures']), promise)
        self.assertEqual(promise['verdict'], 'UNVERIFIED', promise)
        steady = [row(10000 + a, age=a, rss=100 + 2 * (a - 3610) / 3600) for a in range(3610, 11000, 60)]
        self.assertEqual(claims(steady, policy=POLICY)['Bounded memory']['verdict'], 'FAIL')

    def steady(self, rss, ring=lambda h: 60, ring_cap=256):
        return [row(10000 + a, age=a, rss=rss((a - 3610) / 3600) + ring((a - 3610) / 3600),
                    ring=ring((a - 3610) / 3600), ring_cap=ring_cap) for a in range(3610, 11000, 60)]

    def test_rss_that_tracks_a_growing_ring_passes_only_when_the_ring_is_measured_resident(self):
        rows = self.steady(lambda h: 90, ring=lambda h: 60 + 2 * h)
        self.assertGreaterEqual(resources(rows)['incarnations'][0]['rss_slope_mb_per_hour'], 1.9)
        self.assertEqual(claims(rows, policy=POLICY)['Bounded memory']['verdict'], 'FAIL')
        for r in rows:
            ring = r['state']['meters']['ring']['bytes']
            r['state']['meters']['memory'] = {'capacities': [{'name': 'ring', 'region': '[anon:ring]', 'cap_bytes': 256_000_000,
                                                              'allocated_bytes': ring, 'overflow_policy': 'evict_oldest',
                                                              'overflows': 0}]}
            r['studio']['smaps'] = {'complete': True, 'regions': {'[anon:ring]': {'rss_bytes': ring}}}
        self.assertEqual(claims(rows, policy=dict(POLICY, capacity_inventory=['ring']))['Bounded memory']['verdict'], 'PASS')

    def test_real_leak_over_a_flat_ring_fails(self):
        promise = claims(self.steady(lambda h: 90 + 2 * h), policy=POLICY)['Bounded memory']
        self.assertEqual(promise['verdict'], 'FAIL', promise)
        self.assertTrue(any(f.startswith('incarnation 1 retained memory grew') for f in promise['failures']), promise)

    def test_sample_without_ring_bytes_is_incomplete(self):
        rows = self.steady(lambda h: 90)
        del rows[3]['state']['meters']['ring']['bytes']
        promise = claims(rows, policy=POLICY)['Bounded memory']
        self.assertEqual(promise['verdict'], 'INCOMPLETE', promise)

    def test_absolute_budget_is_ring_cap_plus_declared_base(self):
        self.assertEqual(claims(self.steady(lambda h: 290, ring=lambda h: 10), policy=RING_POLICY)['Bounded memory']['verdict'], 'PASS')
        small = claims(self.steady(lambda h: 290, ring=lambda h: 10, ring_cap=16), policy=RING_POLICY)['Bounded memory']
        self.assertEqual(small['verdict'], 'FAIL', small)
        self.assertIn('RSS exceeded the reported ring cap plus the declared base', small['failures'])
        wide = claims(self.steady(lambda h: 90, ring_cap=1024), policy=RING_POLICY)['Bounded memory']
        self.assertIn('reported ring cap leaves less than the declared base under the budget', wide['failures'])
        rows = self.steady(lambda h: 90)
        del rows[2]['state']['meters']['ring']['max_bytes']
        self.assertEqual(claims(rows, policy=RING_POLICY)['Bounded memory']['verdict'], 'INCOMPLETE')

    def test_offline_checkpoint_command_reanalyzes_harvested_files(self):
        with scratch_directory() as scratch:
            folder = Path(scratch)
            records = []
            for t in range(0, 86401, 60):
                r = row(t, age=4000 + t)
                r['sensor'] = {'source': 'genx320'}
                records.append(r)
            (folder / 'soak.jsonl').write_text(''.join(json.dumps({k: v for k, v in r.items() if not k.startswith('_')}) + '\n' for r in records))
            (folder / 'sampler.meta.json').write_text(json.dumps({'run_id': 'run', 'started_epoch': 0, 'duration_seconds': 86400,
                                                                  'interval_seconds': 60, 'memory_policy': POLICY}))
            (folder / 'sampler.complete.json').write_text(json.dumps({'run_id': 'run', 'completed': True, 'elapsed_s': 86400,
                                                                  'finished_epoch': 86400, 'rows': {'sample': 1441}}))
            command = [sys.executable, '-B', str(root / 'analyze_soak.py'), str(folder / 'soak.jsonl'),
                       '--checkpoint-boundary', '86400', '--output-json', str(folder / 'final.json')]
            result = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, check=False)
            self.assertEqual(result.returncode, 0, result.stdout)
            analysis = json.loads((folder / 'final.json').read_text())
            self.assertEqual(analysis['boundary_s'], 86400)
            self.assertFalse(analysis['full_24h_acceptance'])
            self.assertIn('Checkpoint 86400 s:', result.stdout)

def pid_of_row(r):
    return r.get('studio', {}).get('pid')

def clean_live(t, terminal=False):
    return {'terminal': terminal, 'state': 'clean', 'source_available': True, 'source_scope': 'sdk_capture',
            'source_ledger': {'records': [], 'anomalies': [], 'overlaps': []}, 'source_acquisition': 1,
            'source_clean': True, 'clean_except_declared': True, 'record_clean': True, 'coverage_valid': True,
            'generation': 1, 'started_mono_us': 1, 'observed_mono_us': int(t * 1e6) + 1, 'events_lost': 0,
            'events_lost_hi': 0, 'health': {'branches': [{'name': 'record', 'written': 10, 'unwritten': 0, 'failed': None}]}}

def soak_sample(t, pid, launched):
    r = row(t, pid=pid, age=t - launched)
    r['state_identity_attested'] = True
    r['sensor'] = {'source': 'genx320'}
    r['state']['meters']['ledger'] = {'state': 'clean', 'live_accounting': clean_live(t), 'live_history': [],
                                      'live_unverified_generations': 0, 'live_lossy_generations': 0}
    r['counters'] = {'meters.ledger.source_lost': 0}
    return r

def soak_shaped_run():
    rows = [soak_sample(t, 1, -4000) for t in range(0, 7201, 60)]
    rows += [row(t, pid=None, held=True, health=False) for t in range(7260, 10800, 60)]
    release = row(10800, pid=None, health=False, kind='transition')
    release['external_release'] = {'epoch': 10800, 'elapsed_s': 10800, 'last_held_epoch': 10740, 'last_held_elapsed_s': 10740}
    rows.append(release)
    rows += [soak_sample(t, 2, 10801) for t in range(10860, 21601, 60)]
    lifecycle_rows = [lifecycle(-4000, 'launch'), lifecycle(7201, 'stop_intent', reason='camera_yield'),
                      lifecycle(7202, 'terminal_accounting', accounting=clean_live(7202, terminal=True)),
                      lifecycle(7203, 'child_exit', reason='declared'), lifecycle(10801, 'launch', pid=2)]
    meta = {'run_id': 'run', 'started_epoch': 0,
            'provenance': {'executable_sha256': 'a' * 64, 'source_commit': 'commit', 'studio_sha256': 'a' * 64}}
    capture = {'exit_code': 0, 'frames': 1, 'events': 1, 'lost': 0, 'clean_except_declared': True,
               'ledger': {'records': []}, 'ledger_sidecar_exists': True, 'status': 'completed',
               'started_epoch': 7300, 'ended_epoch': 10700, 'run_id': 'run',
               'provenance': {'executable_sha256': 'a' * 64, 'source_commit': 'commit'},
               'ledger_coverage': {'complete': True, 'run_id': 'run', 'started_epoch': 7300, 'ended_epoch': 10700}}
    return rows, lifecycle_rows, meta, capture

def soak_loss_promise(rows, lifecycle_rows, meta, capture):
    timeline = sorted(rows + lifecycle_rows, key=lambda r: (r['_time'], r['_line']))
    samples = [r for r in timeline if r['type'] == 'sample']
    y, episodes = A.yield_analysis(timeline)
    result = {'completeness': {'complete': True}, 'resources': resources(samples),
              'restarts': A.restart_analysis(timeline, samples, episodes), 'yields': y,
              'loss': A.loss_analysis(samples, episodes, capture, Path('capture.json'), None, meta, timeline),
              'diagnostics': A.diagnostics(samples, timeline, episodes)}
    promise = {p['promise']: p for p in A.promises(result)}['No loss outside declared records']
    return {'promise': promise, 'loss': result['loss']}

if __name__ == '__main__':
    try:
        unittest.main(argv=[__file__] + remaining, verbosity=2)
    finally:
        if os.name == 'nt':
            target = Path(__file__).parent / 'instrument.temp-leftovers.json'
            existing = json.loads(target.read_text()) if target.exists() else []
            target.write_text(json.dumps(existing + TEMP_LEFTOVERS, indent=2) + '\n')
