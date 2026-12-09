#!/usr/bin/env python3
import argparse
import json
import os
import resource
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lock_preflight import REFUSED, cpu_list, mem_available, parse_cpus, preflight

STOPPED, CHILD_ENDED = 4, 5
STARTUP_LOCK_RATIO = 2.25
RING, SLOT = '[anon:event-vision-sdk-studio-ring]', '[anon:event-vision-sdk-session-slots]'
LOSS = ('events_lost', 'source_lost', 'lost_frames', 'starved', 'oversize', 'rec_unwritten')


class Stop(Exception):
    pass


def kb(text, key):
    for line in text.splitlines():
        if line.startswith(key + ':'):
            return int(line.split()[1]) * 1024
    return None


def regions(path):
    found, name = {}, None
    for line in Path(path).read_text().splitlines():
        parts = line.split()
        if parts and '-' in parts[0] and len(parts) >= 5 and not parts[0].endswith(':'):
            name = parts[5] if len(parts) > 5 else ''
            if name in (RING, SLOT):
                found.setdefault(name, {'rss': 0, 'locked': 0, 'mappings': 0})['mappings'] += 1
        elif name in (RING, SLOT) and parts[0] in ('Rss:', 'Locked:'):
            found[name]['rss' if parts[0] == 'Rss:' else 'locked'] += int(parts[1]) * 1024
    return found


def stop_child(child, grace):
    if child is None or child.poll() is not None:
        return
    try:
        os.killpg(child.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        child.wait(grace)
    except subprocess.TimeoutExpired:
        os.killpg(child.pid, signal.SIGKILL)
        child.wait()


def on_signal(signum, _frame):
    raise Stop('runner received signal %d' % signum)


def main():
    ap = argparse.ArgumentParser(description='Run one locked replay of Studio under start, lock and memory gates, sampling at 1 s.')
    ap.add_argument('--binary', required=True)
    ap.add_argument('--recording', required=True)
    ap.add_argument('--out', required=True, type=Path)
    ap.add_argument('--seconds', required=True, type=float)
    ap.add_argument('--port', required=True, type=int)
    ap.add_argument('--cpus', required=True, help='CPU list, e.g. 2-3 or 36-43; must lie inside the allowed CPUs')
    ap.add_argument('--min-avail-mb', type=float, help='start gate: MemAvailable needed before Studio starts (default: the VmLck stop plus the floor)')
    ap.add_argument('--floor-avail-mb', type=float, default=1024, help='stop the run if MemAvailable falls below this')
    ap.add_argument('--max-vmlck-mb', type=float, help='stop the run if Studio VmLck passes this (default: %.2f x the recording size)' % STARTUP_LOCK_RATIO)
    ap.add_argument('--grace-s', type=float, default=30)
    ap.add_argument('--proc', default='/proc')
    ap.add_argument('--env', action='append', default=[], metavar='K=V')
    a = ap.parse_args()
    cpus = parse_cpus(a.cpus)
    size = Path(a.recording).stat().st_size if Path(a.recording).is_file() else 0
    floor_avail = a.floor_avail_mb * 2**20
    max_vmlck = a.max_vmlck_mb * 2**20 if a.max_vmlck_mb is not None else STARTUP_LOCK_RATIO * size
    min_avail = a.min_avail_mb * 2**20 if a.min_avail_mb is not None else max_vmlck + floor_avail
    facts = preflight(cpus, 0, max_vmlck, a.out, a.recording, a.proc)
    if facts['refusals']:
        print('refused: ' + '; '.join(facts['refusals']), file=sys.stderr)
        raise SystemExit(REFUSED)
    (a.out / 'data').mkdir(exist_ok=True)
    env = dict(os.environ, STUDIO_EXP_REPLAY_PACKET_US='4000', STUDIO_PERF='1', STUDIO_EXP_LOCK_REPLAY='1',
               **dict(kv.split('=', 1) for kv in a.env))
    soft, hard = facts['ulimit_l_soft_bytes'], facts['ulimit_l_hard_bytes']

    def child_setup():
        os.sched_setaffinity(0, cpus)
        if soft is not None and soft < max_vmlck:
            top = resource.RLIM_INFINITY if hard is None else hard
            resource.setrlimit(resource.RLIMIT_MEMLOCK, (top, top))

    verdict = {'run': str(a.out), 'cpus': cpu_list(cpus), 'recording_bytes': size, 'gates': {'min_avail_bytes': min_avail, 'floor_avail_bytes': floor_avail,
                                                                   'max_vmlck_bytes': max_vmlck}}
    child, samples, code, start = None, None, 0, time.time()
    old = {s: signal.signal(s, on_signal) for s in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP)}
    try:
        avail = mem_available(a.proc)
        if avail is None:
            raise Stop('MemAvailable reading missing before start')
        if avail < min_avail:
            raise Stop('start gate: MemAvailable %d below %d' % (avail, min_avail))
        err = open(a.out / 'studio.stderr', 'w')
        child = subprocess.Popen([a.binary, '--port', str(a.port), '--bind', '127.0.0.1', '--dev', 'replay:' + a.recording,
                                  '--data', str(a.out / 'data')], env=env, stdout=subprocess.DEVNULL, stderr=err,
                                 preexec_fn=child_setup, start_new_session=True)
        pid, hz = child.pid, os.sysconf('SC_CLK_TCK')
        samples = open(a.out / 'samples.jsonl', 'w')
        start = tick = time.time()
        affinity = None
        while time.time() - start < a.seconds:
            tick += 1.0
            time.sleep(max(0.0, tick - time.time()))
            if child.poll() is not None:
                code = CHILD_ENDED
                verdict['reason'] = 'Studio exited with %s before the run ended' % child.returncode
                break
            try:
                status = Path(a.proc, str(pid), 'status').read_text()
                stat = Path(a.proc, str(pid), 'stat').read_text().rsplit(') ', 1)[1].split()
                reg = regions(Path(a.proc, str(pid), 'smaps'))
            except (OSError, IndexError) as e:
                raise Stop('reading Studio /proc failed: %r' % e)
            vmlck, avail = kb(status, 'VmLck'), mem_available(a.proc)
            if affinity is None:
                affinity = next((l.split(':', 1)[1].strip() for l in status.splitlines() if l.startswith('Cpus_allowed_list:')), None)
                verdict['studio_cpus_allowed_list'] = affinity
            try:
                state = json.load(urllib.request.urlopen('http://127.0.0.1:%d/api/v1/state' % a.port, timeout=2))
            except Exception as e:
                state = {'error': repr(e)}
            meters = state.get('meters') or {}
            ledger = meters.get('ledger') or {}
            row = {'epoch': time.time(), 'minflt': int(stat[7]), 'majflt': int(stat[9]), 'cpu_s': (int(stat[11]) + int(stat[12])) / hz,
                   'rss': kb(status, 'VmRSS'), 'vmlck': vmlck, 'mem_available': avail, 'regions': reg,
                   'ev_s': (meters.get('stats') or {}).get('ev_s'), 'packets': (meters.get('stats') or {}).get('packets'),
                   'ring_bytes': (meters.get('ring') or {}).get('bytes'), 'memory_lock': state.get('memory_lock'),
                   'ledger': {k: ledger.get(k) for k in LOSS}}
            samples.write(json.dumps(row, separators=(',', ':')) + '\n')
            samples.flush()
            if vmlck is None:
                raise Stop('VmLck reading missing')
            if avail is None:
                raise Stop('MemAvailable reading missing')
            if vmlck > max_vmlck:
                raise Stop('VmLck %d passed %d' % (vmlck, max_vmlck))
            if avail < floor_avail:
                raise Stop('MemAvailable %d fell below %d' % (avail, floor_avail))
    except Stop as e:
        code = REFUSED if child is None else STOPPED
        verdict['reason'] = str(e)
    finally:
        stop_child(child, a.grace_s)
        if samples:
            samples.close()
        for s, h in old.items():
            signal.signal(s, h)
    verdict.update(exit=code, studio_returncode=None if child is None else child.returncode, seconds=None if child is None else time.time() - start)
    (a.out / 'verdict.json').write_text(json.dumps(verdict, indent=1) + '\n')
    print(json.dumps(verdict))
    raise SystemExit(code)


if __name__ == '__main__':
    main()
