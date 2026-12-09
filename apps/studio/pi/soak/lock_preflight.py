#!/usr/bin/env python3
import argparse
import ctypes
import json
import mmap
import os
import resource
import shutil
import sys
from pathlib import Path

REFUSED = 3
PR_SET_VMA, PR_SET_VMA_ANON_NAME = 0x53564D41, 0


def parse_cpus(text):
    cpus = set()
    for part in text.split(','):
        part = part.strip()
        if not part:
            continue
        a, _, b = part.partition('-')
        lo, hi = int(a), int(b or a)
        if hi < lo:
            raise ValueError('CPU range %s runs backwards' % part)
        cpus.update(range(lo, hi + 1))
    if not cpus:
        raise ValueError('empty CPU list %r' % text)
    return cpus


def cpu_list(cpus):
    out, run = [], []
    for c in sorted(cpus):
        if run and c == run[-1] + 1:
            run.append(c)
            continue
        if run:
            out.append(str(run[0]) if len(run) == 1 else '%d-%d' % (run[0], run[-1]))
        run = [c]
    if run:
        out.append(str(run[0]) if len(run) == 1 else '%d-%d' % (run[0], run[-1]))
    return ','.join(out)


def mem_available(proc):
    for line in Path(proc, 'meminfo').read_text().splitlines():
        if line.startswith('MemAvailable:'):
            return int(line.split()[1]) * 1024
    return None


def memlock_limit():
    soft, hard = resource.getrlimit(resource.RLIMIT_MEMLOCK)
    return (None if soft == resource.RLIM_INFINITY else soft), (None if hard == resource.RLIM_INFINITY else hard)


def anon_names_work():
    libc = ctypes.CDLL(None, use_errno=True)
    region = mmap.mmap(-1, mmap.PAGESIZE, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
    view = ctypes.c_char.from_buffer(region)
    try:
        name = b'studio-preflight-%d' % os.getpid()
        ok = libc.prctl(PR_SET_VMA, PR_SET_VMA_ANON_NAME, ctypes.c_ulong(ctypes.addressof(view)), ctypes.c_ulong(mmap.PAGESIZE),
                        ctypes.c_char_p(name)) == 0
        return ok and ('[anon:%s]' % name.decode()) in Path('/proc/self/maps').read_text()
    finally:
        del view
        region.close()


def preflight(cpus, min_avail, max_vmlck, out, recording=None, proc='/proc', need_disk=0):
    facts = {'page_size': os.sysconf('SC_PAGE_SIZE'), 'kernel': os.uname().release, 'machine': os.uname().machine,
             'allowed_cpus': cpu_list(os.sched_getaffinity(0)), 'requested_cpus': cpu_list(cpus)}
    soft, hard = memlock_limit()
    facts['ulimit_l_soft_bytes'], facts['ulimit_l_hard_bytes'] = soft, hard
    facts['mem_available_bytes'] = mem_available(proc)
    facts['anon_vma_names'] = anon_names_work()
    out.mkdir(parents=True, exist_ok=True)
    facts['disk_free_bytes'] = shutil.disk_usage(out).free
    problems = []
    outside = cpus - os.sched_getaffinity(0)
    if outside:
        problems.append('CPUs %s are not among the allowed CPUs %s' % (cpu_list(outside), facts['allowed_cpus']))
    if hard is not None and hard < max_vmlck:
        problems.append('ulimit -l hard limit %d bytes is below the %d byte lock the replay may reach; '
                        'run it where LimitMEMLOCK is at least that' % (hard, max_vmlck))
    if min_avail and facts['mem_available_bytes'] is None:
        problems.append('MemAvailable missing from %s/meminfo' % proc)
    elif min_avail and facts['mem_available_bytes'] < min_avail:
        problems.append('MemAvailable %d bytes is below the %d byte start gate' % (facts['mem_available_bytes'], min_avail))
    if not facts['anon_vma_names']:
        problems.append('this kernel does not name anonymous mappings (PR_SET_VMA_ANON_NAME), so the ring region cannot be read')
    if recording is not None and not Path(recording).is_file():
        problems.append('recording %s is missing' % recording)
    if facts['disk_free_bytes'] < need_disk:
        problems.append('%d bytes free under %s, %d needed' % (facts['disk_free_bytes'], out, need_disk))
    facts['refusals'] = problems
    (out / 'preflight.json').write_text(json.dumps(facts, indent=1) + '\n')
    for k, v in facts.items():
        print('%s: %s' % (k, v))
    return facts


def main():
    ap = argparse.ArgumentParser(description='Print the limits a locked replay depends on; refuse a step they make impossible.')
    ap.add_argument('--cpus', required=True)
    ap.add_argument('--out', required=True, type=Path)
    ap.add_argument('--recording')
    ap.add_argument('--min-avail-mb', type=float, default=3072)
    ap.add_argument('--max-vmlck-mb', type=float, default=2048)
    ap.add_argument('--need-disk-mb', type=float, default=256)
    ap.add_argument('--proc', default='/proc')
    a = ap.parse_args()
    facts = preflight(parse_cpus(a.cpus), a.min_avail_mb * 2**20, a.max_vmlck_mb * 2**20, a.out, a.recording, a.proc,
                      a.need_disk_mb * 2**20)
    if facts['refusals']:
        print('refused: ' + '; '.join(facts['refusals']), file=sys.stderr)
        raise SystemExit(REFUSED)


if __name__ == '__main__':
    main()
