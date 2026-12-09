import json

import numpy as np
import pytest

import event_vision_sdk as ue

FILES = [
    "data/80_balls.raw",
    "out_extra/dat/sparklers_cd.dat",
    "data_extra/aedat4/sample_data.aedat4",
    "data_extra/aedat4/80_balls_LZ4.aedat4",
]


def _ledger(ledger):
    records = sorted(
        (r.stage, r.cause, r.frames, r.packets, r.words, r.bytes, r.events.lo, r.events.hi, r.events.certainty, r.first_offset)
        for r in ledger.records
    )
    return json.loads(ledger.summary_json()), records, sorted(ledger.anomalies)


def _columns(events, layout):
    if layout == "soa":
        return [events.x, events.y, events.p, events.t]
    r = events.records
    return [r["x"], r["y"], r["p"], r["t"]]


@pytest.mark.parametrize("layout", ["aos", "soa"])
@pytest.mark.parametrize("rel", FILES)
def test_read_equals_open_then_read(ref_dir, rel, layout):
    path = ref_dir / rel
    assert path.is_file(), f"required fixture missing: {path}"
    once = ue.read(str(path), layout=layout)
    twice = ue.open(str(path)).read(layout=layout)
    assert len(once) == len(twice) > 0
    for a, b in zip(_columns(once, layout), _columns(twice, layout)):
        np.testing.assert_array_equal(a, b)
    assert _ledger(once.ledger) == _ledger(twice.ledger)


def _error(call):
    try:
        call()
    except Exception as caught:
        return type(caught), getattr(caught, "errno", None), getattr(caught, "filename", None), str(caught)
    return None


@pytest.mark.parametrize("content", [None, b"% evt 2.0\n% end\n\x01\x02", b"#!AER-DAT4.0\r\n\x05\x00", b"% Version 2\n\x0c\x07"])
def test_read_errors_equal_open_then_read(tmp_path, content):
    path = tmp_path / "broken.bin"
    if content is not None:
        path.write_bytes(content)
    once = _error(lambda: ue.read(str(path)))
    twice = _error(lambda: ue.open(str(path)).read())
    assert once == twice


def test_read_argument_errors_equal_open_then_read(ref_dir):
    path = str(ref_dir / "data/80_balls.raw")
    for kwargs in ({"layout": "columns"}, {"time_base": "late"}, {"chunk_bytes": 8}, {"archive_mode": "loose"}):
        layout = kwargs.pop("layout", "aos")
        assert _error(lambda: ue.read(path, layout=layout, **kwargs)) == _error(lambda: ue.open(path, **kwargs).read(layout=layout))
