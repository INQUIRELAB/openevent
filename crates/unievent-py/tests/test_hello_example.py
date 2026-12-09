import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[3]
RAW = ROOT / "crates" / "unievent-backend-genx320" / "fixtures" / "hand_wave2_slice.raw"


def test_hello_example_runs_on_the_installed_wheel(tmp_path):
    out = subprocess.run([sys.executable, "-I", str(ROOT / "examples" / "python" / "hello.py"), str(RAW)],
                         cwd=tmp_path, capture_output=True, text=True, timeout=120, check=True).stdout.splitlines()
    assert out[0] == "11269 events from a EVT21 file, sensor 320x320"
    assert out[1].endswith("voxel grid (5, 320, 320) float32")
    assert len(out) == 2
