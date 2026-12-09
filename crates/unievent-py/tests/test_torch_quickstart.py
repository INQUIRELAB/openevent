"""Execute the published script and every notebook code cell against the wheel."""
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

pytest.importorskip("torch", exc_type=ImportError)

ROOT = Path(__file__).resolve().parents[3]
EXAMPLE = ROOT / "examples/python/torch_quickstart.py"
NOTEBOOK = ROOT / "examples/python/torch_quickstart.ipynb"
TRANSCRIPT = (
    "events=3 columns=4 copied=True alive=True\n"
    "batch=(8, 5, 480, 640) samples=8 ledgers=8\n"
    "iterable_events=3 ledger=True\n"
)


def _run(args, *, env=None):
    return subprocess.run(
        [sys.executable, *map(str, args)], cwd=ROOT, env=env,
        text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=180,
    )


def _installed_wheel():
    explicit = os.environ.get("EVENT_VISION_SDK_WHEEL")
    if explicit:
        return Path(explicit).resolve()
    # xtask builds exactly one distribution for its fresh environment before
    # pytest. Locate that wheel without coupling the notebook to the repository.
    candidates = sorted(
        [*ROOT.glob("target/gate-wheel/event_vision_sdk-*.whl"),
         *ROOT.glob("target/wheels/event_vision_sdk-*.whl"),
         *(ROOT.parent / "wheels").glob("event_vision_sdk-*.whl")],
        key=lambda p: p.stat().st_mtime, reverse=True,
    )
    if candidates:
        return candidates[0].resolve()
    pytest.fail("notebook requires EVENT_VISION_SDK_WHEEL or a wheel built by cargo xtask ci")


def test_torch_quickstart_script_runs():
    result = _run([EXAMPLE, "--workers", "0"])
    assert result.returncode == 0, "TORCH_EXAMPLE_RUN: " + result.stdout + result.stderr
    assert result.stdout == TRANSCRIPT, "TORCH_EXAMPLE_TRANSCRIPT: " + result.stdout


def test_torch_quickstart_book_transcript():
    book = (ROOT / "docs/src/guides/python-torch.md").read_text()
    assert TRANSCRIPT in book, "TORCH_BOOK_TRANSCRIPT_MUST_MATCH_EXECUTED_EXAMPLE"


def test_torch_quickstart_notebook_runs_every_cell(tmp_path):
    wheel = _installed_wheel()
    notebook = json.loads(NOTEBOOK.read_text())
    assert all(not cell.get("outputs") for cell in notebook["cells"]), "TORCH_NOTEBOOK_OUTPUTS_MUST_BE_CLEAR"
    driver = tmp_path / "execute_notebook.py"
    driver.write_text(
        "import json, sys\n"
        "from pathlib import Path\n"
        "book = json.loads(Path(sys.argv[1]).read_text())\n"
        "scope = {'__name__': '__main__'}\n"
        "for i, cell in enumerate(book['cells']):\n"
        "    if cell['cell_type'] == 'code':\n"
        "        exec(compile(''.join(cell['source']), f'{sys.argv[1]}:cell{i}', 'exec'), scope)\n"
        "assert scope['notebook_result'] == {'events': 3, 'samples': 8, 'ledgers': 8, 'iterable_events': 3}\n"
        "print('NOTEBOOK_ALL_CELLS_OK')\n"
    )
    env = os.environ.copy()
    env["EVENT_VISION_SDK_WHEEL"] = str(wheel)
    env["EVENT_VISION_SDK_NOTEBOOK_TMPDIR"] = str(tmp_path)
    result = _run([driver, NOTEBOOK], env=env)
    assert result.returncode == 0, "TORCH_NOTEBOOK_RUN: " + result.stdout + result.stderr
