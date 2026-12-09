import os
import pathlib
import subprocess
import sys

HERE = pathlib.Path(__file__).parent
TORCH_FILES = ["test_datasets.py::test_dataset_ns_unit_scales_torch_windows", "test_torch_dataset.py", "test_torch_quickstart.py", "test_torch_repr.py",
               "test_torch_columns.py", "test_ops_example.py", "test_ops_regressions.py", "test_ops_regressions_2.py"]


def test_a_torch_that_fails_to_import_skips_the_torch_tests(tmp_path):
    fake = tmp_path / "torch"
    fake.mkdir()
    (fake / "__init__.py").write_text("raise ImportError('DLL load failed while importing _C: the specified module could not be found')\n")
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(filter(None, [str(tmp_path), os.environ.get("PYTHONPATH")])))
    run = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", *[str(HERE / f) for f in TORCH_FILES]],
                         cwd=tmp_path, env=env, capture_output=True, text=True, timeout=600)
    tail = run.stdout[-1500:]
    assert run.returncode == 0 and "skipped" in tail and "failed" not in tail and "error" not in tail, f"A_TORCH_IMPORT_ERROR_MUST_SKIP: {tail} {run.stderr[-500:]}"
