import io
import pathlib
import socket
import subprocess
import sys
import tokenize

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[3]
DIR = ROOT / "examples" / "ten_lines"

EXPECTED = {
    "01_read_any_file.py": "EVT21 189605 (320, 320)\nAEDAT4 3 (640, 480)\nHDF5 1 (1280, 720)\n",
    "02_time_windows.py": "52641 829 49999\n43195 50000 99997\n42428 100001 149999\n40276 150000 199998\n11065 200000 214005\n189605 95836\n",
    "03_seal_and_certify.py": "Certificate(mode='seal', window_us=1000, time_base='first', {'exact': 9})\nTrue 9 9\n",
    "04_fetch_registry_dataset.py": "97501f9ab11f0c71 True\nNumPy 2076 (35, 35)\n",
    "05_convert_formats.py": "copy.dat 189605 True\ncopy.raw 189605 True\ncopy.npy 189605 True\ncopy.hdf5 189605 True\ncopy.aedat4 189605 True\n",
    "06_stream_large_file.py": "4 189605 101485\n",
    "07_frames_to_numpy.py": "(2, 320, 320) float32 189605\n(5, 320, 320) float32\n(7, 320, 320, 3) uint8\n",
    "08_verify_intact_vs_damaged.py": (
        "fault_detect_evt3_control.raw True Certificate(mode='seal', window_us=1000, time_base='first', {'exact': 9})\n"
        "fault_detect_evt3_duplicate_chunk.raw False Certificate(mode='seal', window_us=1000, time_base='first', {'exact': 7, 'changed': 2})\n"
    ),
    "09_diagnose_damage.py": (
        "fault_detect_evt3_control.raw\n"
        "EVT3, 128 events delivered. no damage found. Unproven: no event is known lost, and nothing in the source proves that none was.\n"
        "fault_detect_evt3_duplicate_chunk.raw\n"
        "EVT3, 144 events delivered. timestamps that step backwards (Decode/TimestampRegression, events 0..unbounded): "
        "kept the events in file order and counted the backward steps. Unproven: no event is known lost, "
        "but completeness is not proven (timestamps that step backwards).\n"
    ),
    "10_train_on_event_files.py": "20 samples 5 batches (4, 2, 35, 35)\n",
}


def online(host="raw.githubusercontent.com"):
    try:
        socket.create_connection((host, 443), timeout=10).close()
        return True
    except OSError:
        return False


def test_every_example_is_listed():
    assert sorted(p.name for p in DIR.glob("*.py")) == sorted(EXPECTED)


@pytest.mark.parametrize("name", sorted(EXPECTED))
def test_example_has_at_most_ten_lines_and_no_comments(name):
    source = (DIR / name).read_text()
    assert sum(1 for line in source.splitlines() if line.strip()) <= 10
    tokens = tokenize.generate_tokens(io.StringIO(source).readline)
    assert not [t for t in tokens if t.type == tokenize.COMMENT]


@pytest.mark.parametrize("name", sorted(EXPECTED))
def test_example_runs_and_prints_its_expected_output(name):
    if name.startswith("10_"):
        pytest.importorskip("torch")
    if name.startswith(("04_", "10_")) and not online():
        pytest.skip("the registry download needs the network")
    run = subprocess.run([sys.executable, "-I", str(DIR / name)], cwd=ROOT, capture_output=True, text=True, timeout=600)
    assert run.returncode == 0, run.stderr
    assert run.stdout == EXPECTED[name]
