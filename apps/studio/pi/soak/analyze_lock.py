#!/usr/bin/env python3
import argparse
import json
import statistics
from pathlib import Path

RING = '[anon:event-vision-sdk-studio-ring]'
LOSS = ('events_lost', 'source_lost', 'lost_frames', 'starved', 'oversize', 'rec_unwritten')
LIMITS = [1, 4, 16, 64, 256, 1_000, 4_000, 10_000, 20_000, 50_000, 100_000, None]


def windows(phases, trim):
    out = {}
    for p in phases:
        a, b = p['start_s'] + trim, p['start_s'] + p['seconds'] - trim
        if b - a < 10:
            raise SystemExit('phase %s is %ss long; after dropping %ss at each transition fewer than 10 s remain'
                             % (p['phase'], p['seconds'], trim))
        out['%s_%.2fMev_s' % (p['phase'], p['events_per_s'] / 1e6)] = (a, b)
    return out


def pooled(buckets, part):
    n = sum(buckets)
    if not n:
        return None
    seen = 0
    for i, c in enumerate(buckets):
        seen += c
        if seen * 100 >= n * part:
            return LIMITS[i]
    return None


def above(buckets, limit_us):
    return sum(c for c, lim in zip(buckets, LIMITS) if lim is None or lim > limit_us)


def legacy_above_lower_bound(rows, limit_us):
    total = 0
    for x in rows:
        n = x['n']
        frac = 0.5 if x['p50_le_us'] > limit_us else 0.05 if x['p95_le_us'] > limit_us else 0.01 if x['p99_le_us'] > limit_us else 0
        total += int(frac * n) + 1 if frac else 0
    return total


def perf_rows(stderr):
    rows = []
    for line in open(stderr, errors='replace'):
        if '"t":"studio_perf"' in line or '"replay_release_late"' in line:
            try:
                rows.append(json.loads(line))
            except ValueError:
                pass
    return rows


def late_of(row):
    return (row.get('timings') or row).get('replay_release_late')


def analyze_run(run, wins):
    s = [json.loads(l) for l in open(run / 'samples.jsonl') if l.strip()]
    anchor = next(r['epoch'] for r in s if r.get('ev_s'))
    src = run / 'studio.stderr' if (run / 'studio.stderr').exists() else run / 'perf_extract.jsonl'
    perf = perf_rows(src)
    exe = next((r.get('exe_sha256') for r in perf if r.get('event') == 'binary_launch'), None)
    if exe is None:
        exe = next((json.loads(l)['exe_sha256'] for l in open(src, errors='replace') if '"binary_launch"' in l), None)
    late_rows = [r for r in perf if late_of(r)]
    stamped = bool(late_rows) and all('unix_ms' in r for r in late_rows)
    out = []
    for name, (a, b) in wins.items():
        w = [r for r in s if a <= r['epoch'] - anchor <= b]
        dt = w[-1]['epoch'] - w[0]['epoch']
        if stamped:
            late = [late_of(r) for r in late_rows if a <= r['unix_ms'] / 1e3 - anchor <= b]
        else:
            late = [late_of(r) for i, r in enumerate(late_rows) if a <= s[0]['epoch'] - 1 + i - anchor <= b]
        counts = [sum(x['buckets'][i] for x in late) for i in range(len(LIMITS))] if late and all('buckets' in x for x in late) else None
        ring = [((r['regions'] or {}).get(RING) or {}) for r in w]
        out.append({'run': run.name, 'build': run.name.split('_')[1], 'window': name, 'window_s': [a, b], 'exe_sha256': exe,
                    'samples': len(w), 'ev_s_median': statistics.median(r['ev_s'] for r in w),
                    'minflt_per_s': (w[-1]['minflt'] - w[0]['minflt']) / dt, 'majflt': w[-1]['majflt'] - w[0]['majflt'],
                    'cpu_ms_per_s': (w[-1]['cpu_s'] - w[0]['cpu_s']) / dt * 1e3,
                    'vmlck_mb_median': statistics.median(r['vmlck'] for r in w) / 1e6,
                    'rss_mb_median': statistics.median(r['rss'] for r in w) / 1e6,
                    'ring_region_locked_mb_median': statistics.median(x.get('locked', 0) for x in ring) / 1e6,
                    'all_locked': all(((r.get('memory_lock') or {}).get('locked') is True) for r in w),
                    'loss_increments': {k: (w[-1]['ledger'][k] or 0) - (w[0]['ledger'][k] or 0) for k in LOSS},
                    'loss_counters_present_every_sample': all(all(r['ledger'].get(k) is not None for k in LOSS) for r in w),
                    'perf_rows_timestamped': stamped, 'release_late_n': sum(x['n'] for x in late),
                    'release_late_bucket_counts': counts,
                    'release_late_pooled_p99_le_us': pooled(counts, 99) if counts else None,
                    'release_late_above_256us': above(counts, 256) if counts else None,
                    'release_late_above_256us_lower_bound_from_per_second_bounds': None if counts else legacy_above_lower_bound(late, 256),
                    'release_late_median_of_per_second_p99_bounds_us': statistics.median(x['p99_le_us'] for x in late) if late else None,
                    'release_late_max_us': max((x['max_us'] for x in late), default=None)})
    return out


def spread(rows, builds, control, key):
    per = {}
    for b in builds:
        v = [r[key] for r in rows if r['build'] == b and r[key] is not None]
        per[b] = {'n': len(v), 'median': statistics.median(v) if v else None, 'min': min(v, default=None), 'max': max(v, default=None),
                  'spread_max_minus_min': (max(v) - min(v)) if v else None}
    for b in builds:
        if b != control and per[b]['median'] is not None and per[control]['median'] is not None:
            per['%s_minus_%s' % (b, control)] = per[b]['median'] - per[control]['median']
    return per


def main():
    ap = argparse.ArgumentParser(description='Per-build costs of locked replays, windows read from the recording phase file.')
    ap.add_argument('runs', type=Path)
    ap.add_argument('phases', type=Path)
    ap.add_argument('per_run', type=Path)
    ap.add_argument('summary', type=Path)
    ap.add_argument('--trim-s', type=float, default=5, help='seconds dropped at each phase transition')
    ap.add_argument('--control', default='C')
    a = ap.parse_args()
    wins = windows(json.loads(a.phases.read_text()), a.trim_s)
    rows = []
    for run in sorted(p for p in a.runs.iterdir() if p.is_dir() and p.name.startswith('lock_')):
        rows += analyze_run(run, wins)
    with open(a.per_run, 'w') as f:
        for r in rows:
            f.write(json.dumps(r) + '\n')
    builds = sorted({r['build'] for r in rows}, key=lambda b: (b != a.control, b))
    summary = {'windows_s': wins, 'trim_s': a.trim_s, 'control': a.control}
    for name in wins:
        w = [r for r in rows if r['window'] == name]
        for key in ('minflt_per_s', 'cpu_ms_per_s', 'release_late_median_of_per_second_p99_bounds_us', 'ring_region_locked_mb_median',
                    'vmlck_mb_median', 'ev_s_median'):
            summary['%s:%s' % (name, key)] = spread(w, builds, a.control, key)
        for b in builds:
            mine = [r for r in w if r['build'] == b]
            counts = [r['release_late_bucket_counts'] for r in mine]
            if counts and all(counts):
                tot = [sum(c[i] for c in counts) for i in range(len(LIMITS))]
                summary['%s:release_late_pooled:%s' % (name, b)] = {
                    'runs': len(mine), 'n': sum(tot), 'bucket_le_us': LIMITS, 'bucket_counts': tot,
                    'p50_le_us': pooled(tot, 50), 'p95_le_us': pooled(tot, 95), 'p99_le_us': pooled(tot, 99),
                    'above_256us': above(tot, 256), 'above_1000us': above(tot, 1000),
                    'per_run_p99_le_us': [r['release_late_pooled_p99_le_us'] for r in mine]}
            else:
                n = sum(r['release_late_n'] for r in mine)
                lb = sum(r['release_late_above_256us_lower_bound_from_per_second_bounds'] or 0 for r in mine)
                summary['%s:release_late_pooled:%s' % (name, b)] = {
                    'runs': len(mine), 'n': n, 'bucket_counts': None, 'above_256us_at_least': lb,
                    'p99_le_us': 'above 256' if lb * 100 > n else 'not computable: rows hold no bucket counts'}
        summary['%s:majflt_total' % name] = {b: sum(r['majflt'] for r in w if r['build'] == b) for b in builds}
        summary['%s:loss_any' % name] = {b: sum(sum(r['loss_increments'].values()) for r in w if r['build'] == b) for b in builds}
        summary['%s:loss_counters_present_every_sample' % name] = all(r['loss_counters_present_every_sample'] for r in w)
    a.summary.write_text(json.dumps(summary, indent=1) + '\n')
    for k, v in summary.items():
        print(k, json.dumps(v))


if __name__ == '__main__':
    main()
