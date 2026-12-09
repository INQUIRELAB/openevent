import os
from pathlib import Path
import subprocess
import sys

import pytest

pytest.importorskip("torch", exc_type=ImportError)

ROOT = Path(__file__).resolve().parents[3]
EXAMPLE = ROOT / "examples/python/ops_chain.py"
TRANSCRIPT = (
    "read=189605 geometry=(320, 320)\n"
    "kept=121817 after denoise_neighbour\n"
    "tensor=(5, 160, 160) dtype=torch.float32 nonzero=17017\n"
    "tensor path matches=True\n"
)


def test_ops_chain_example_runs():
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES", "")}
    result = subprocess.run([sys.executable, str(EXAMPLE)], cwd=ROOT, env=env, text=True,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=180)
    assert result.returncode == 0, "OPS_EXAMPLE_RUN: " + result.stdout + result.stderr
    assert result.stdout == TRANSCRIPT, "OPS_EXAMPLE_TRANSCRIPT: " + result.stdout


def test_ops_chain_book_transcript():
    book = (ROOT / "docs/src/ops.md").read_text()
    assert TRANSCRIPT in book, "OPS_BOOK_TRANSCRIPT_MUST_MATCH_EXECUTED_EXAMPLE"
