import subprocess
import sys

import pytest

pytest.importorskip("torch")


@pytest.mark.parametrize("name,says", [("gen1", "prophesee.ai"), ("1mpx", "prophesee.ai"), ("etram", "docs.google.com/forms"), ("nosuch", "fred")])
def test_a_dataset_that_cannot_be_fetched_says_what_to_do_in_one_line(name, says, tmp_path):
    run = subprocess.run([sys.executable, "-m", "event_vision_sdk", "experiment", name, "--cache", str(tmp_path)], capture_output=True, text=True, cwd=tmp_path)
    lines = run.stderr.strip().splitlines()
    assert run.returncode == 1 and len(lines) == 1 and says in lines[0], run.stderr
