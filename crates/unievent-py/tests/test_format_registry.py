import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import event_vision_sdk as ue

from test_one_pipeline import CASES, CLI, REPO, STUDIO, digest, flags, make, python, run, sensor_time

WRITERS = ['evt2', 'evt21', 'evt3', 'dat', 'aedat2', 'aedat3', 'aedat4', 'hdf5', 'npy', 'npz', 'csv', 'arrow', 'atis', 'rosbag', 'ros2']
SUFFIX = {'evt2': 'raw', 'evt21': 'raw', 'evt3': 'raw', 'hdf5': 'h5', 'aedat2': 'aedat', 'aedat3': 'aedat', 'atis': 'bin', 'rosbag': 'bag', 'ros2': 'mcap'}
NO_ROOM = {'npy', 'atis'}
MATRIX = REPO / 'target' / 'conversion_matrix.md'
CELLS = {}
LOSSY = {}


def field(text, key):
    return next(w for w in text.split() if w.startswith(key + '=')).split('=', 1)[1]


def lossy(tmp_path, name, p, options):
    if name not in LOSSY:
        out = subprocess.run([str(CLI), 'convert', str(p), str(tmp_path / 'probe.csv'), *flags(options)], capture_output=True, text=True, timeout=120)
        LOSSY[name] = out.returncode != 0 and '--allow-loss' in out.stderr
    return LOSSY[name]


def read_back(out, writer, geometry):
    if writer.startswith('evt'):
        rec = ue.open(str(out), time_base='absolute')
    elif writer == 'npy':
        rec = ue.open(str(out), geometry=geometry)
    elif writer == 'atis':
        rec = ue.open(str(out), format='atis', geometry=geometry)
    else:
        rec = ue.open(str(out))
    return rec, digest(rec.read())


@pytest.mark.parametrize('writer', WRITERS)
@pytest.mark.parametrize('name', CASES)
def test_any_to_any(tmp_path, name, writer):
    p, options = make(tmp_path, name)
    src = ue.open(str(p), **options, **sensor_time(p, options))
    want = digest(src.read())
    loss = lossy(tmp_path, name, p, options)
    out = tmp_path / f'out.{SUFFIX.get(writer, writer)}'
    done = subprocess.run([str(CLI), 'convert', str(p), str(out), '--to', writer, '--allow-loss', *flags(options)], capture_output=True, text=True, timeout=120)
    if writer in NO_ROOM and loss:
        CELLS[(name, writer)] = ('refused', want[0], None)
        assert done.returncode == 1 and 'no room' in done.stderr, f'NPY_REFUSES_A_LEDGER_IT_CANNOT_KEEP: {done.stderr}'
        return
    if writer == 'atis' and done.returncode == 1 and 'does not fit' in done.stderr:
        CELLS[(name, writer)] = ('limit', want[0], None)
        return
    assert done.returncode == 0, f'CONVERT_ANY_TO_ANY: {done.stderr}'
    geometry = src.geometry or (int(src.read()['x'].max(initial=0)) + 1, int(src.read()['y'].max(initial=0)) + 1)
    rec, got = read_back(out, writer, geometry)
    CELLS[(name, writer)] = ('pass' if got == want else 'FAIL', want[0], got[0])
    assert got == want, 'CONVERTED_FILE_READS_BACK_EVENT_FOR_EVENT'
    if loss and writer not in NO_ROOM:
        chain, summary = json.loads(rec.header.get('input_loss_ledger') or '{}'), json.loads(field(done.stdout, 'ledger'))
        last = (chain.get('hops') or [{}])[-1].get('ledger', {})
        assert chain.get('schema') == 'event_vision_sdk.input_loss_chain' and {k: last.get(k) for k in summary} == summary, 'CONVERT_CARRIES_THE_LOSS_LEDGER'
    if writer not in NO_ROOM:
        assert rec.header.get('converted_from') == str(p), 'CONVERT_RECORDS_ITS_SOURCE'


def test_zz_conversion_matrix():
    names = list(CASES)
    lines = ['| source \\ target | ' + ' | '.join(WRITERS) + ' |', '|---' * (len(WRITERS) + 1) + '|']
    for n in names:
        row = []
        for w in WRITERS:
            c = CELLS.get((n, w))
            row.append('not run' if c is None else f'{c[0]} {c[1]}' if c[0] != 'FAIL' else f'FAIL {c[1]}/{c[2]}')
        lines.append(f'| {n} | ' + ' | '.join(row) + ' |')
    passed = sum(c[0] == 'pass' for c in CELLS.values())
    refused = sum(c[0] == 'refused' for c in CELLS.values())
    limit = sum(c[0] == 'limit' for c in CELLS.values())
    lines.append(f'\n{passed} of {len(names) * len(WRITERS)} cells pass (count and sha256 of the 16-byte records equal); {refused} refused because npy and ATIS have no room for a lossy input ledger; {limit} refused because the events do not fit ATIS 40-bit records (x below 256, y below 240).')
    MATRIX.parent.mkdir(exist_ok=True)
    MATRIX.write_text('\n'.join(lines) + '\n')
    assert passed + refused + limit == len(names) * len(WRITERS)


def events6():
    ev = np.zeros(6, dtype=ue.EVENT_DTYPE)
    ev['x'] = [1, 7, 3, 0, 5, 2]
    ev['y'] = [2, 0, 6, 7, 1, 4]
    ev['p'] = [1, 0, 1, 1, 0, 0]
    ev['t'] = [10, 20, 20, 35, 40, 1000]
    return ev


@pytest.mark.parametrize('writer', [w for w in WRITERS if not w.startswith('evt')] + ['evt3'])
def test_python_write_reads_back(tmp_path, writer):
    out = tmp_path / f'a.{SUFFIX.get(writer, writer)}'
    header = {} if writer in NO_ROOM else {'input_loss_ledger': 'kept'}
    ue.write(str(out), events6(), format=writer, geometry=(8, 8), header=header)
    rec, got = read_back(out, writer, (8, 8))
    assert got == digest(events6()), 'UE_WRITE_ROUND_TRIPS'
    if header:
        assert rec.header.get('input_loss_ledger') == 'kept', 'UE_WRITE_KEEPS_HEADER'


def test_writer_from_extension(tmp_path):
    for ext in ['aedat4', 'h5', 'npz', 'csv', 'arrow', 'dat']:
        out = tmp_path / f'a.{ext}'
        ue.write(str(out), events6(), geometry=(8, 8))
        assert digest(ue.open(str(out)).read()) == digest(events6()), ext
    with pytest.raises(ValueError, match='--to|writer'):
        ue.write(str(tmp_path / 'a.raw'), events6(), geometry=(8, 8))


def test_formats_lists_readers_and_writers():
    rows = ue.formats()
    reads = {r['name'] for r in rows if r['role'] == 'read'}
    writes = {r['name'] for r in rows if r['role'] == 'write'}
    assert {'raw', 'dat', 'aedat4', 'hdf5', 'mcap', 'npy', 'npz', 'rosbag', 'ros2', 'db3', 'csv', 'arrow'} <= reads
    assert set(WRITERS) <= writes


def test_csv_reader_takes_text_files(tmp_path):
    p = tmp_path / 'events.txt'
    p.write_text('0.000010 1 2 1\n0.000020 7 0 0\n')
    with pytest.raises(Exception, match='losslessly|decimal|geometry'):
        ue.open(str(p), geometry=(8, 8)).read()
    ev = ue.open(str(p), geometry=(8, 8), time_unit='s').read()
    assert list(ev['t']) == [10, 20] and list(ev['x']) == [1, 7]
    q = tmp_path / 'b.csv'
    q.write_text('x,y,polarity,timestamp\n1,2,1,10\n7,0,0,20\n')
    assert list(ue.open(str(q), geometry=(8, 8)).read()['t']) == [10, 20]
    bad = tmp_path / 'c.csv'
    bad.write_text('x,y,p,t,extra\n1,2,1,10,5\n')
    with pytest.raises(Exception, match='refusing to discard'):
        ue.open(str(bad), geometry=(8, 8), drop_columns=[]).read()
    sub = tmp_path / 'd.txt'
    sub.write_text('0.0000105 1 2 1\n')
    with pytest.raises(Exception, match='losslessly'):
        ue.open(str(sub), geometry=(8, 8), time_unit='s').read()


DND21_LIKE = 'timestamp x y polarity label\n1000 0 0 1 1\n1004 345 259 0 0\n1004 12 200 1 1\n1010 100 5 0 0\n1015 300 100 1 0\n'


def test_csv_drop_columns_declares_the_dropped_label(tmp_path):
    p = tmp_path / 'dnd21_like.txt'
    p.write_text(DND21_LIKE)
    q = tmp_path / 'stripped.txt'
    q.write_text(''.join(' '.join(line.split()[:4]) + '\n' for line in DND21_LIKE.splitlines()))
    try:
        ue.open(str(p), geometry=(346, 260), drop_columns=[]).read()
        strict = None
    except Exception as e:
        strict = str(e)
    assert strict is not None and 'CSV column "label" is not t, x, y or p; refusing to discard it' in strict, f'CSV_DROP_COLUMNS_REACH_PYTHON: an empty drop list must refuse the label column, got {strict}'
    try:
        rec, err = ue.open(str(p), geometry=(346, 260), drop_columns=['label']), None
        ev = rec.read()
    except Exception as e:
        err = str(e)
    assert err is None, f'CSV_DROP_COLUMNS_NAMED_LABEL_READS: {err}'
    want = ue.open(str(q), geometry=(346, 260)).read()
    assert all(np.array_equal(ev[f], want[f]) for f in 'txyp')
    declared = [{'kind': 'dropped_column', 'name': 'label', 'index': 4, 'rows': 5, 'bytes': 5}]
    def drops(ledger):
        return [{k: v for k, v in d.items() if k != 'id'} for d in json.loads(ledger.to_json())['declarations']]
    assert drops(ev.ledger) == declared and ev.ledger.anomalies == want.ledger.anomalies and not ev.ledger.is_clean
    assert any(r.cause == 'DroppedColumn' and r.events == ue.Interval(0, 0) for r in ev.ledger.records)
    assert (ev.ledger.events_lost, ev.ledger.clean_except_declared) == (want.ledger.events_lost, want.ledger.clean_except_declared)
    back = ue.Ledger.from_json(ev.ledger.to_json())
    assert back == ev.ledger and drops(back) == declared, "CSV_DROP_DECLARATION_ROUND_TRIPS"
    forged = json.loads(ev.ledger.to_json())
    forged['declarations'][0]['bytes'] = 6
    with pytest.raises(ValueError, match='declaration'):
        ue.Ledger.from_json(json.dumps(forged))
    forged = json.loads(ev.ledger.to_json())
    dropped = next(i for i in forged['incidents'] if i['witnesses'][0]['record']['cause'] == 'DroppedColumn')
    dropped['witnesses'].append(json.loads(json.dumps(dropped['witnesses'][0])))
    with pytest.raises(ValueError, match='declaration'):
        ue.Ledger.from_json(json.dumps(forged))
    assert drops(ue.read(str(p), geometry=(346, 260), drop_columns=['label']).ledger) == declared
    assert rec.duration == 15


def toy_read(path):
    raw = Path(path).read_bytes()
    assert raw[:4] == b'TOY1'
    rows = np.frombuffer(raw[8:], dtype=[('t', '<i8'), ('x', '<u2'), ('y', '<u2'), ('p', 'u1'), ('pad', 'u1', 3)])
    w, h = np.frombuffer(raw[4:8], dtype='<u2')
    return {'x': rows['x'], 'y': rows['y'], 'p': rows['p'], 't': rows['t'], 'width': int(w), 'height': int(h), 'format': 'TOY', 'header': {'toy': 'yes'}}


def toy_write(path, events, header):
    rows = np.zeros(len(events['t']), dtype=[('t', '<i8'), ('x', '<u2'), ('y', '<u2'), ('p', 'u1'), ('pad', 'u1', 3)])
    for k in 'txyp':
        rows[k] = events[k]
    Path(path).write_bytes(b'TOY1' + np.array([events['width'], events['height']], dtype='<u2').tobytes() + rows.tobytes())
    return rows.nbytes


def test_python_plugin_reads_and_writes_without_a_core_release(tmp_path):
    ue.register_format('toy', read=toy_read, write=toy_write, magic=b'TOY1', extensions=['toy'])
    out = tmp_path / 'a.toy'
    ue.write(str(out), events6(), geometry=(8, 8))
    rec = ue.open(str(out))
    assert rec.format == 'TOY' and rec.geometry == (8, 8) and rec.header.get('toy') == 'yes'
    assert digest(rec.read()) == digest(events6()), 'PYTHON_PLUGIN_ROUND_TRIPS'
    renamed = tmp_path / 'noext'
    renamed.write_bytes(out.read_bytes())
    assert digest(ue.read(str(renamed))) == digest(events6()), 'PYTHON_PLUGIN_FOUND_BY_MAGIC'
    for w in ['csv', 'arrow', 'npz']:
        q = tmp_path / f'from_toy.{w}'
        ue.write(str(q), ue.read(str(out)), format=w)
        assert digest(ue.read(str(q))) == digest(events6()), w
    with pytest.raises(ValueError, match='already registered'):
        ue.register_format('csv', read=toy_read)
    with pytest.raises(ValueError, match='already registered'):
        ue.register_format('toy', read=toy_read)


def test_python_plugin_errors_name_the_plugin(tmp_path):
    def broken(path):
        return {'x': [1], 'y': [1], 'p': [3], 't': [5], 'width': 8, 'height': 8}
    ue.register_format('broken', read=broken, extensions=['brk'])
    p = tmp_path / 'a.brk'
    p.write_bytes(b'x')
    with pytest.raises(Exception, match="broken.*polarity 3"):
        ue.read(str(p))


TOY_TOOL = '''
import json, sys
import numpy as np
mode, path = sys.argv[1], sys.argv[2]
REC = [('x', '<u2'), ('y', '<u2'), ('p', '<i2'), ('pad', '<u2'), ('t', '<i8')]
if mode == 'read':
    raw = open(path, 'rb').read()
    if raw[:4] != b'TOY1':
        sys.exit('not a TOY1 file')
    rows = np.frombuffer(raw[8:], dtype=[('t', '<i8'), ('x', '<u2'), ('y', '<u2'), ('p', 'u1'), ('pad', 'u1', 3)])
    w, h = np.frombuffer(raw[4:8], dtype='<u2')
    out = np.zeros(len(rows), dtype=REC)
    for k in 'xypt':
        out[k] = rows[k]
    sys.stdout.buffer.write(json.dumps({'width': int(w), 'height': int(h), 'events': len(out), 'format': 'TOY', 'header': {'tool': 'external'}}).encode() + b'\\n' + out.tobytes())
else:
    data = sys.stdin.buffer.read()
    nl = data.index(b'\\n')
    head = json.loads(data[:nl])
    ev = np.frombuffer(data[nl + 1:], dtype=REC)
    rows = np.zeros(len(ev), dtype=[('t', '<i8'), ('x', '<u2'), ('y', '<u2'), ('p', 'u1'), ('pad', 'u1', 3)])
    for k in 'txyp':
        rows[k] = ev[k]
    open(path, 'wb').write(b'TOY1' + np.array([head['width'], head['height']], dtype='<u2').tobytes() + rows.tobytes())
'''


def test_external_plugin_serves_the_cli_and_studio(tmp_path):
    plugins = tmp_path / 'plugins'
    plugins.mkdir()
    (plugins / 'toy.py').write_text(TOY_TOOL)
    (plugins / 'toy.json').write_text(json.dumps({'name': 'toy', 'extensions': ['toy'], 'magic_hex': ['544f5931'],
        'read': [sys.executable, '{dir}/toy.py', 'read', '{path}'], 'write': [sys.executable, '{dir}/toy.py', 'write', '{path}']}))
    os.chmod(plugins, 0o755)
    os.chmod(plugins / 'toy.json', 0o644)
    env = dict(os.environ, EVENT_VISION_SDK_FORMAT_PATH=str(plugins))
    src = tmp_path / 'a.csv'
    ue.write(str(src), events6(), geometry=(8, 8))
    toy = tmp_path / 'b.toy'
    back = tmp_path / 'c.arrow'
    assert subprocess.run([str(CLI), 'convert', str(src), str(toy)], env=env, capture_output=True, text=True, timeout=120).returncode == 0
    assert subprocess.run([str(CLI), 'convert', str(toy), str(back)], env=env, capture_output=True, text=True, timeout=120).returncode == 0
    assert digest(ue.read(str(back))) == digest(events6()), 'EXTERNAL_PLUGIN_ROUND_TRIPS'
    info = subprocess.run([str(CLI), 'info', str(toy)], env=env, capture_output=True, text=True, timeout=120).stdout
    assert 'format=TOY' in info and 'events=6 ' in info and 'header.tool=external' in info
    probe = subprocess.run([str(STUDIO), '--probe', str(toy)], env=env, capture_output=True, text=True, timeout=120)
    assert probe.returncode == 0 and json.loads(probe.stdout)['events'] == 6, f'STUDIO_OPENS_A_PLUGIN_FORMAT: {probe.stderr}'
    listed = subprocess.run([str(CLI), 'formats'], env=env, capture_output=True, text=True, timeout=120).stdout
    assert 'read  toy' in listed and 'write toy' in listed


def test_external_manifest_cannot_replace_a_builtin(tmp_path):
    plugins = tmp_path / 'plugins'
    plugins.mkdir()
    (plugins / 'evil.json').write_text(json.dumps({'name': 'raw', 'extensions': ['raw'], 'read': ['false']}))
    os.chmod(plugins, 0o755)
    os.chmod(plugins / 'evil.json', 0o644)
    out = subprocess.run([str(CLI), 'formats'], env=dict(os.environ, EVENT_VISION_SDK_FORMAT_PATH=str(plugins)), capture_output=True, text=True, timeout=120)
    assert 'ignored' in out.stderr and 'taken' in out.stderr, 'A_MANIFEST_NEVER_REPLACES_A_BUILTIN'
    assert sum(line.startswith('read  raw ') for line in out.stdout.splitlines()) == 1
