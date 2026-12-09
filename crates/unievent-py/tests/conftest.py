"""Shared fixtures.

Tests that need data they cannot make skip when the data is absent. Nothing is faked: the synthetic recordings are
written with the package's own writers and judged against independent numpy code in the tests.

Environment (all optional):

- ``EVENT_VISION_SDK_REF_DIR``: a directory with ``data/*.raw`` and the OpenEB/dv-processing decodes of them (``out/*.evcd``,
  ``out_extra/...``).
- ``EVENT_VISION_SDK_CLI``: the ``event_vision_sdk`` command line binary built from the same workspace, the Rust reader the Python
  reader is compared with. Default ``target/release/event-vision-sdk`` next to the crate's workspace when it exists.
- ``EVENT_VISION_SDK_RAW_DIR``: a directory of real ``*.raw`` recordings (default ``~/.cache/openevent/recordings``).
- ``EVENT_VISION_SDK_SEAL``: page-protected event storage is opt-in; the suite turns it on unless the variable is set.
- ``EVENT_VISION_SDK_LIVE=1``: allow the live-camera smoke test. The caller holds the camera lock around pytest.
"""
import hashlib
import os
import pathlib
import shutil

os.environ.setdefault("EVENT_VISION_SDK_SEAL", "1")

import numpy as np
import pytest

import event_vision_sdk as ue

HERE = pathlib.Path(__file__).resolve().parent


def pytest_configure(config):
    for m in ("slow: long-running tests", "pi: needs the Raspberry Pi and its GenX320", "openeb: needs OpenEB's Python bindings"):
        config.addinivalue_line("markers", m)


def sha_array(a) -> str:
    """Hash of the four event fields (x, y, p, t), so numpy-made copies, whose padding bytes are not defined, compare
    by their events. The padding of arrays the library hands out is tested on its own."""
    a = np.asarray(a)
    h = hashlib.sha256()
    for f in ("x", "y", "p", "t"):
        h.update(np.ascontiguousarray(a[f]).tobytes())
    return h.hexdigest()


def lossless(ledger) -> bool:
    """A read that lost nothing it knows of. A file's ledger never claims completeness (a cut on a word boundary
    leaves no trace), so it keeps its one ``Io/Unknown`` record: that is the honest 'cannot know'."""
    return ledger.events_lost.lo == 0 and not ledger.anomalies and all((r.stage, r.cause) == ("Io", "Unknown") for r in ledger.records)


def sha_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def synth_arrays(n=20000, w=320, h=320, span=2_000_000, seed=1, bursty=True, t0=0):
    """Sorted event columns. Gaps between events are random but never reach one 64 us time step, so a written file
    carries no sensor-time hole; ``span`` sets the mean gap (span / n) up to that bound. Equal timestamps occur."""
    rng = np.random.default_rng(seed)
    top = int(min(2 * span // max(n, 1), 60))
    t = t0 + np.cumsum(rng.integers(0, top + 1, n))
    if not bursty:
        t = t + np.arange(n)  # strictly increasing
    x = rng.integers(0, w, n)
    y = rng.integers(0, h, n)
    p = rng.integers(0, 2, n)
    return x, y, p, t


def synth_events(n=20000, w=320, h=320, span=2_000_000, seed=1, t0=0):
    x, y, p, t = synth_arrays(n, w, h, span, seed, t0=t0)
    return ue.Events.from_arrays(x, y, p, t, (w, h))


@pytest.fixture(scope="session")
def tmp_session(tmp_path_factory):
    return tmp_path_factory.mktemp("event_vision_sdk")


@pytest.fixture(scope="session")
def events_small():
    return synth_events(5000, seed=11)


@pytest.fixture(scope="session")
def events_big():
    return synth_events(300_000, span=3_000_000, seed=3)


@pytest.fixture(scope="session")
def raw_files(tmp_session, events_big):
    """The same 300k events as RAW EVT 2.0, 2.1 and 3.0, plus a legacy .dat of them."""
    d = {}
    for fmt in ("evt2", "evt21", "evt3"):
        p = tmp_session / f"big_{fmt}.raw"
        ue.write_raw(str(p), events_big, format=fmt)
        d[fmt] = p
    p = tmp_session / "big.dat"
    ue.write_dat(str(p), events_big)
    d["dat"] = p
    return d


@pytest.fixture(scope="session")
def ref_dir():
    r = os.environ.get("EVENT_VISION_SDK_REF_DIR") or "/nonexistent"
    p = pathlib.Path(r)
    if not (p / "data").is_dir():
        pytest.skip("no reference data (set EVENT_VISION_SDK_REF_DIR)")
    return p


@pytest.fixture(scope="session")
def cli():
    c = os.environ.get("EVENT_VISION_SDK_CLI")
    if not c:
        for cand in (HERE.parents[2] / "target" / "release" / "event-vision-sdk",):
            if cand.exists():
                c = str(cand)
                break
    if not c or not os.path.exists(c):
        c = shutil.which("event-vision-sdk")
    if not c:
        pytest.skip("no event_vision_sdk command line binary (set EVENT_VISION_SDK_CLI)")
    return c


@pytest.fixture(scope="session")
def raw_dir():
    r = os.environ.get("EVENT_VISION_SDK_RAW_DIR") or os.path.expanduser("~/.cache/openevent/recordings")
    p = pathlib.Path(r)
    if not any(p.glob("*.raw")):
        pytest.skip("no real recordings (set EVENT_VISION_SDK_RAW_DIR)")
    return p
