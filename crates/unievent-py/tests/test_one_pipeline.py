"""Every format through one opener: the CLI and Studio's file mode read what `ue.open` reads, event for event."""
import hashlib
import json
import os
import struct
import subprocess
from pathlib import Path

import numpy as np
import pytest
import event_vision_sdk as ue

from test_datasets import ROS2_CDR, ros_message, write_db3, write_mcap, write_rosbag

REPO = Path(__file__).resolve().parents[3]
CLI = Path(os.environ.get('EVENT_VISION_SDK_CLI', REPO / 'target/debug/event_vision_sdk'))
STUDIO = CLI.with_name('event-vision-sdk-studio' + CLI.suffix)
TABLE = REPO / 'target' / 'format_table.md'

EVENTS = np.zeros(6, dtype=ue.EVENT_DTYPE)
EVENTS['x'] = [1, 7, 3, 0, 5, 2]
EVENTS['y'] = [2, 0, 6, 7, 1, 4]
EVENTS['p'] = [1, 0, 1, 1, 0, 0]
EVENTS['t'] = [10, 20, 20, 35, 40, 1000]


def aedat2(p):
    words = b''.join(struct.pack('>II', (y << 8) | (x << 1) | pol, t) for x, y, pol, t in [(1, 2, 1, 10), (5, 3, 0, 12), (2, 2, 1, 30)])
    p.write_bytes(b'#!AER-DAT2.0\r\n# AEChip: DVS128\r\n' + words)


def aedat3(p):
    events = [(2, 3, 1, 7), (4, 5, 0, 8), (1, 1, 1, 20)]
    body = b''.join(struct.pack('<II', 1 | x << 17 | y << 2 | pol << 1, t) for x, y, pol, t in events)
    p.write_bytes(b'#!AER-DAT3.1\r\n#Format: RAW\r\n#Source 1: DVS128\r\n#!END-HEADER\r\n'
                  + struct.pack('<HHIIIIII', 1, 1, 8, 4, 0, len(events), len(events), len(events)) + body)


def atis(p):
    p.write_bytes(bytes([1, 2, 128, 0, 7, 3, 4, 0, 0, 9, 5, 6, 128, 0, 40]))


def npy(p):
    np.save(p, np.array([(2, 3, 7, 1), (4, 5, 8, 0), (1, 1, 9, 1)], dtype=[('x', '<u2'), ('y', '<u2'), ('t', '<i8'), ('p', 'u1')]))


def npz(p):
    np.savez_compressed(p, events=np.array([[2, 3, 7, 1], [4, 5, 9, 0]], dtype='<i8'))


def h5(layout):
    def write(p):
        import h5py
        with h5py.File(p, 'w') as f:
            if layout == 'dsec':
                for key, values in dict(x=[2, 4, 1], y=[3, 5, 0], t=[7, 8, 30], p=[1, 0, 1]).items():
                    f['events/' + key] = np.array(values, dtype='i8')
                f['t_offset'] = 100
                f['ms_to_idx'] = [0]
            elif layout == 'mvsec':
                f['davis/left/events'] = np.array([[2, 3, 1.0, 1], [4, 5, 2.0, 0]], dtype='<f8')
            elif layout == 'm3ed':
                for key, values in dict(x=[2, 4], y=[3, 5], t=[1, 2], p=[1, 0]).items():
                    f['prophesee/left/' + key] = np.array(values, dtype='<i8')
                f['prophesee/left/calib/resolution'] = [1280, 720]
            else:
                for key, values in dict(x=[2, 4], y=[3, 5], t=[1, 2], p=[1, 0]).items():
                    f['events/' + key] = np.array(values, dtype='<i8')
                f['width'] = 304
                f['height'] = 240
    return write


def ros2_in_order():
    first, second = '581b0000', '70170000'
    return bytes.fromhex(ROS2_CDR[(7000, 6000)].replace(first, '#').replace(second, first).replace('#', second))


def raw(fmt):
    return lambda p: ue.write_raw(str(p), EVENTS, format=fmt, geometry=(8, 8))


def copy(rel):
    return lambda p: p.write_bytes((REPO / rel).read_bytes())


CASES = {
    'raw_evt2': ('a.raw', raw('evt2'), {}),
    'raw_evt21': ('a.raw', raw('evt21'), {}),
    'raw_evt3': ('a.raw', raw('evt3'), {}),
    'raw_genx320': ('slice.raw', copy('crates/unievent-backend-genx320/fixtures/hand_wave2_slice.raw'), {}),
    'raw_studio': ('six.raw', copy('apps/studio/tests/fixtures/hand_wave2_6chunks.raw'), {}),
    'dat': ('a.dat', lambda p: ue.write_dat(str(p), EVENTS, geometry=(8, 8)), {}),
    'aedat4': ('a.aedat4', copy('crates/unievent-aedat/fixtures/sample_small.aedat4'), {}),
    'hdf5_ecf': ('a.hdf5', copy('crates/unievent-hdf5/fixtures/tiny_1.hdf5'), {}),
    'mcap_archive_written': ('a.mcap', lambda p: ue.archive.write(str(p), EVENTS, geometry=(8, 8)), {}),
    'mcap_archive': ('a.mcap', copy('crates/unievent-conformance/fixtures/archive_v1.mcap'), {'stream': '1'}),
    'aedat2': ('a.aedat', aedat2, {}),
    'aedat3': ('a.aedat', aedat3, {}),
    'atis_nmnist': ('a.bin', atis, {'format': 'nmnist'}),
    'npy': ('a.npy', npy, {'geometry': (8, 8)}),
    'npz': ('a.npz', npz, {'geometry': (8, 8), 'columns': 'xytp'}),
    'hdf5_dsec': ('dsec.h5', h5('dsec'), {}),
    'hdf5_mvsec': ('mvsec.h5', h5('mvsec'), {}),
    'hdf5_m3ed': ('m3ed.h5', h5('m3ed'), {}),
    'hdf5_gen1': ('gen1.h5', h5('gen1'), {}),
    'rosbag': ('a.bag', lambda p: write_rosbag(p, ros_message(nsec=(6000, 7000))), {}),
    'ros2_mcap': ('a.mcap', lambda p: write_mcap(p, ros2_in_order()), {}),
    'ros2_db3': ('a.db3', lambda p: write_db3(p, ros2_in_order()), {}),
}

FLAGS = {'stream': '--stream', 'format': '--format', 'geometry': '--geometry', 'columns': '--columns'}
RESULTS = {}


def flags(options):
    out = []
    for k, v in options.items():
        out += [FLAGS[k], f'{v[0]}x{v[1]}' if k == 'geometry' else v]
    return out


def make(tmp_path, name):
    file, write, options = CASES[name]
    p = tmp_path / file
    write(p)
    return p, options


def digest(events):
    rec = np.zeros(len(events), dtype=[('x', '<u2'), ('y', '<u2'), ('p', '<i2'), ('pad', '<u2'), ('t', '<i8')])
    for k in 'xypt':
        rec[k] = events[k]
    return len(events), hashlib.sha256(rec.tobytes()).hexdigest()


def python(p, options, **extra):
    return digest(ue.open(str(p), **options, **extra).read())


def sensor_time(p, options):
    return {'time_base': 'absolute'} if ue.open(str(p), **options).format.startswith('EVT') else {}


def run(*args):
    out = subprocess.run([str(a) for a in args], capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, f'{args}: {out.stderr}'
    return out.stdout


def field(text, key):
    return int(next(w for w in text.split() if w.startswith(key + '=')).split('=', 1)[1])


@pytest.mark.parametrize('name', CASES)
def test_cli_reads_what_python_reads(tmp_path, name):
    p, options = make(tmp_path, name)
    want = python(p, options)
    out = tmp_path / 'out.evcd'
    dumped = run(CLI, 'dump-evcd', p, out, *flags(options))
    got = (field(dumped, 'events'), hashlib.sha256(out.read_bytes()).hexdigest())
    RESULTS.setdefault(name, {})['cli'] = (got, want)
    assert got == want, 'CLI_DUMP_EQUALS_PYTHON'
    assert field(run(CLI, 'info', p, *flags(options)), 'events') == want[0], 'CLI_INFO_COUNT'
    assert f'n={want[0]} ' in run(CLI, 'hash', p, '--seeds', '1', *flags(options)), 'CLI_HASH_COUNT'


@pytest.mark.parametrize('name', CASES)
def test_cli_converts_every_format(tmp_path, name):
    p, options = make(tmp_path, name)
    want = python(p, options, **sensor_time(p, options))
    out = tmp_path / 'converted.raw'
    run(CLI, 'convert', p, out, '--to', 'evt3', '--allow-loss', *flags(options))
    assert python(out, {}, time_base='absolute') == want, 'CLI_CONVERT_KEEPS_EVERY_EVENT'


@pytest.mark.parametrize('name', CASES)
def test_studio_file_mode_reads_what_python_reads(tmp_path, name):
    p, options = make(tmp_path, name)
    want = python(p, options, **sensor_time(p, options))
    if want[0] == 0:
        out = subprocess.run([str(STUDIO), '--probe', str(p), *flags(options)], capture_output=True, text=True, timeout=120)
        RESULTS.setdefault(name, {})['studio'] = ((0, want[1]) if 'holds no events' in out.stderr else (None, None), want)
        assert out.returncode == 1 and 'holds no events' in out.stderr, 'STUDIO_REFUSES_AN_EMPTY_FILE_AS_FOR_RAW'
        return
    probe = json.loads(run(STUDIO, '--probe', p, *flags(options)))
    got = (probe['events'], probe['sha256'])
    RESULTS.setdefault(name, {})['studio'] = (got, want)
    assert got == want, 'STUDIO_FILE_EQUALS_PYTHON'
    assert probe['indexed_events'] == want[0], 'STUDIO_LIBRARY_COUNT'


def test_zz_format_table():
    lines = ['| format | CLI count | Studio count | Python count | equal (count and sha256) |', '|---|---|---|---|---|']
    for name in CASES:
        r = RESULTS.get(name, {})
        cli, studio = r.get('cli'), r.get('studio')
        python_count = (cli or studio)[1][0] if (cli or studio) else 'failed'
        same = bool(cli and studio and cli[0] == cli[1] and studio[0] == studio[1])
        lines.append(f"| {name} | {cli[0][0] if cli else 'failed'} | {(str(studio[0][0]) + (' (refused as empty, as for RAW)' if studio[0][0] == 0 else '')) if studio else 'failed'} | {python_count} | {'yes' if same else 'no'} |")
    TABLE.parent.mkdir(exist_ok=True)
    TABLE.write_text('\n'.join(lines) + '\n')
