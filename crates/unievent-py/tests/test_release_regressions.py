"""Release regressions; scratch is supplied by pytest under /tmp."""
import gc
import json
import os
from pathlib import Path
import pickle
import subprocess
import sys

import numpy as np
import pytest
import event_vision_sdk as ue

ROOT = Path(__file__).resolve().parents[3]


def identity(ledger):
    return (ledger.acquisition,
            [(i.id, i.events, [(w.record, w.spans) for w in i.witnesses])
             for i in ledger.incidents], ledger.overlaps, ledger.anomalies)


@pytest.mark.parametrize("kind", ["json", "pickle", "file"])
def test_persistence_preserves_identity_and_spans(raw_files, tmp_path, kind):
    cam = ue.live.replay(str(raw_files["evt21"]), speed=0, lose_frame=3, max_words=32)
    list(cam.stream())
    original = cam.stop()
    assert any(w.spans for i in original.incidents for w in i.witnesses)
    if kind == "pickle":
        restored = pickle.loads(pickle.dumps(original))
    elif kind == "file":
        p = tmp_path / "ledger.json"
        original.save(str(p))
        restored = ue.Ledger.load(str(p))
    else:
        restored = ue.Ledger.from_json(original.to_json())
    assert identity(restored) == identity(original)
    assert identity(ue.Ledger.union([original, restored])) == identity(original)


@pytest.mark.parametrize("policy", ["drop_oldest", "drop_newest", "required"])
def test_subscriber_loss_is_in_ledger(raw_files, policy):
    from _controlled_native import run_native
    assert run_native(  # PYTHON_SUBSCRIBER_OVERFLOW_ORDER
'''
import sys
import event_vision_sdk as ue
cam = ue.live.replay(sys.argv[1], speed=0, max_words=8, credits=1, policy=sys.argv[2], backpressure=False)
cam._test_wait_capture_end()
try:
    list(cam.stream())
except ue.ReadError:
    assert sys.argv[2] == 'required'
ledger = cam.stop()
health = cam.health()
assert int(health['lane_lost']) > 0 or health['lane_uncertain_after'] != 'None'
records = [r for r in ledger.records if r.stage == 'Transport']
assert any(r.cause in {'QueueOverflow', 'CoverageGap'} for r in records)
assert all(r.events.hi is None for r in records)
''', raw_files['evt21'], policy)


def test_close_prefetch_keeps_partial_ledger(raw_files):
    recording = ue.open(str(raw_files["evt21"]), chunk_bytes=1024)
    stream = recording.stream(n_events=10, prefetch=1)
    next(stream)
    stream.close()
    ledger = stream.ledger()
    assert any(r.stage == "Io" and r.cause == "CoverageGap" and
               r.events.hi is None for r in ledger.records)
    assert identity(recording.ledger()) == identity(ledger)


def test_time_arithmetic_at_extremes(raw_files):
    code = '''import event_vision_sdk as ue, sys
s=ue.open(sys.argv[1]).stream(delta_t=10,start_ts=-(1<<63))
assert sum(map(len,s)) == 300000
'''
    p = subprocess.run([sys.executable, "-c", code, str(raw_files["dat"])],
                       capture_output=True, text=True, timeout=20)
    assert p.returncode == 0, p.stderr


@pytest.mark.parametrize('format', ['dat', 'hdf5'])
def test_spawn_failure_is_read_error(raw_files, ref_dir, format):
    code = '''import resource, event_vision_sdk as ue, sys
resource.setrlimit(resource.RLIMIT_NPROC,(0,0))
try:
    ue.open(sys.argv[1]).stream(prefetch=1)
except ue.ReadError as e:
    assert "thread" in str(e)
else:
    raise AssertionError("thread creation unexpectedly succeeded")
'''
    path = raw_files['dat'] if format == 'dat' else ref_dir / 'data_extra/hdf5/sparklers.hdf5'
    p = subprocess.run([sys.executable, "-c", code, str(path)],
                       capture_output=True, text=True, timeout=20)
    assert p.returncode == 0, p.stderr


@pytest.mark.skipif(sys.platform != "linux", reason="reads /proc/self/statm")
def test_anomaly_names_are_reclaimed():
    def rss():
        gc.collect()
        return int(Path('/proc/self/statm').read_text().split()[1]) * os.sysconf('SC_PAGE_SIZE')
    for _ in range(20):
        ue.Ledger().anomaly("Decode", "warm" * 8192, 1)
    before = rss()
    for i in range(600):
        ledger = ue.Ledger()
        ledger.anomaly("Decode", str(i) + "x" * 32768, 1)
    del ledger
    assert rss() - before < 12_000_000


def test_time_budget_splits_without_dropping(tmp_path):
    n = 10003
    events = ue.Events.from_arrays(np.ones(n, dtype='u2'), np.ones(n, dtype='u2'),
                                   np.zeros(n, dtype='u1'), np.zeros(n, dtype='i8'), (8, 8))
    path = tmp_path / 'stalled.dat'
    ue.write_dat(str(path), events)
    stream = ue.open(str(path), chunk_bytes=256).stream(delta_t=100, max_pending_events=1000)
    chunks, flags = [], []
    for chunk in stream:
        chunks.append(chunk)
        flags.append(stream.split)
    assert list(map(len, chunks)) == [1000] * 10 + [3]
    assert flags == [True] * 10 + [False]
    assert sum(map(len, chunks)) == n


def test_filter_external_alias_ownership():
    # Guard the unsafe seam as well as testing concurrent use below: a readonly NumPy
    # borrow does not revoke previously created writable aliases.
    source = (ROOT / 'crates/unievent-py/src/filter.rs').read_text()
    assert 'Some(Ok(s)) => s,' not in source
    assert 'offset_of!' in (ROOT / 'crates/unievent-py/src/buf.rs').read_text()


def test_damage_assertions_reject_ignored_damage(raw_files, events_big, tmp_path, monkeypatch):
    import test_ledger
    baseline = ue.read(str(raw_files['evt21']))
    monkeypatch.setattr(test_ledger.ue, 'read', lambda *a, **k: baseline)
    with pytest.raises(AssertionError):
        test_ledger.test_damage_shows_up_with_its_location(tmp_path, events_big)


def test_archive_assertions_reject_wrong_id():
    import inspect
    import test_archive
    source = inspect.getsource(test_archive.test_inspect)
    assert 'or not i["holes"]' not in source
    source = inspect.getsource(test_archive.test_recording_metadata_of_an_archive)
    assert 'or r.geometry is not None' not in source


def test_arbitrary_anomaly_names_persist():
    name = 'request "42"\\\n\tÃŽÂ»'
    ledger = ue.Ledger()
    ledger.anomaly('Decode', name, 3)
    restored = ue.Ledger.from_json(ledger.to_json())
    assert identity(ledger) == identity(restored)
    assert json.loads(ledger.summary_json())['anomalies'][0]['name'] == name
    prior_ids = [i.id for i in restored.incidents]
    restored.record('Decode', 'ReservedWord', 1)
    assert len({i.id for i in restored.incidents} | set(prior_ids)) == 1


@pytest.mark.parametrize('fmt', ['aedat4', 'hdf5'])
def test_worker_close_preserves_ledger(ref_dir, fmt):
    rel = {'aedat4': 'data_extra/aedat4/sparklers_LZ4.aedat4',
           'hdf5': 'data_extra/hdf5/sparklers.hdf5'}[fmt]
    recording = ue.open(str(ref_dir / rel))
    stream = recording.stream(n_events=10, prefetch=1)
    next(stream)
    stream.close()
    ledger = stream.ledger()
    assert any(r.cause == 'CoverageGap' and r.events.hi is None for r in ledger.records)
    assert identity(ledger) == identity(recording.ledger())


def test_filter_copies_before_detaching():
    from _controlled_native import run_native
    assert run_native(  # PYTHON_FILTER_SNAPSHOT
'''
import numpy as np
import event_vision_sdk as ue
from _controlled_native import progress_during
n = 1003
external = np.zeros(n, ue.EVENT_DTYPE)
external['x'] = 1
external['y'] = 1
alias = external['x']
external.flags.writeable = False
def mutate():
    alias[0] = 7
kept = progress_during(lambda: ue.Filter(8, 8).apply(external),
                       point='filter.snapshot', action=mutate)
assert alias[0] == 7
assert kept['x'][0] == 1
''')


def test_capture_gap_is_not_added_again_as_a_lane_gap(raw_files):
    cam = ue.live.replay(str(raw_files['evt21']), speed=0, lose_frame=3,
                         max_words=4096, credits=1000)
    list(cam.stream())
    ledger = cam.stop()
    assert any(r.stage == 'Transport' and r.cause == 'SequenceGap' for r in ledger.records)
    assert not any(r.stage == 'Transport' and r.cause == 'QueueOverflow' for r in ledger.records)
