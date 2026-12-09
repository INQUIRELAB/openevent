"""Pickleable torch transforms use the existing SDK representations."""
import gc
import pickle

import numpy as np
import pytest

import event_vision_sdk as ue

torch = pytest.importorskip("torch", exc_type=ImportError)


def events():
    return ue.Events.from_arrays([0, 1, 2, 1], [0, 1, 1, 2], [0, 1, 0, 1], [0, 10, 20, 30], (4, 3))


@pytest.mark.parametrize("kind, params", [
    ("event_count", {"polarity": "merged"}),
    ("time_surface", {"tau_us": 20.0, "decay": "linear"}),
    ("voxel", {"bins": 3, "interp": "nearest", "polarity": "split"}),
])
def test_factories_pickle_and_match_existing_represent(kind, params):
    transform = getattr(ue.repr, kind)(**params)
    restored = pickle.loads(pickle.dumps(transform))
    ev = events()
    tensor = restored(ev)
    assert isinstance(tensor, torch.Tensor)
    assert np.array_equal(tensor.numpy(), ue.represent(ev, kind, **params)), "TRANSFORM_MUST_USE_REQUESTED_NATIVE_REPRESENTATION"


def test_dense_tensor_aliases_numpy_owned_representation(monkeypatch):
    arrays = []
    native = ue.represent

    def observed(*args, **kwargs):
        array = native(*args, **kwargs)
        arrays.append(array)
        return array

    monkeypatch.setattr(ue.repr, "_represent", observed)
    tensor = ue.repr.voxel(bins=3)(events())
    assert tensor.data_ptr() == arrays[0].__array_interface__["data"][0], "representation must not copy NumPy buffer"
    expected = arrays[0].copy()
    arrays.clear()
    gc.collect()
    np.testing.assert_array_equal(tensor.numpy(), expected)


def test_transform_preserves_report_and_ledger():
    ev = events()
    ledger = ue.Ledger()
    tensor, report = ue.repr.event_count(window=(0, 20), report=True, ledger=ledger)(ev)
    reference, expected = ue.represent(ev, "event_count", window=(0, 20), report=True)
    np.testing.assert_array_equal(tensor.numpy(), reference)
    assert report == expected
    assert any(r.stage == "Represent" for r in ledger.records)


@pytest.mark.parametrize("empty", [False, True])
def test_sparse_voxel_matches_dense_and_aliases_values(monkeypatch, empty):
    captured = []
    native = ue.represent

    class ObservedSparse:
        def __init__(self, sparse):
            self.shape = sparse.shape
            self.indices = sparse.indices
            self.values = sparse.values

    def observed(*args, **kwargs):
        result = ObservedSparse(native(*args, **kwargs))
        captured.append(result)
        return result

    monkeypatch.setattr(ue.repr, "_represent", observed)
    ev = events()[:0] if empty else events()
    tensor = ue.repr.voxel(bins=3, sparse=True, polarity="split")(ev)
    assert tensor.layout == torch.sparse_coo
    assert tensor.is_coalesced()
    assert tensor._values().data_ptr() == captured[0].values.__array_interface__["data"][0] or empty, "sparse values must not copy"
    np.testing.assert_array_equal(tensor.to_dense().numpy(), ue.represent(ev, "voxel", bins=3, polarity="split"))


def test_transform_forwards_unknown_parameters():
    with pytest.raises(TypeError, match="unexpected keyword"):
        ue.repr.voxel(typo=3)(events())


def test_package_and_factories_import_without_torch(tmp_path):
    import os
    import subprocess
    import sys
    script = r'''
import importlib.abc
import sys
class NoTorch(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "torch" or fullname.startswith("torch."):
            raise ModuleNotFoundError("torch intentionally unavailable")
sys.meta_path.insert(0, NoTorch())
import event_vision_sdk as ue
assert "torch" not in sys.modules
transform = ue.repr.voxel(bins=3)
assert "torch" not in sys.modules, "factory construction must keep torch optional"
try:
    transform(ue.Events.from_arrays([], [], [], [], (1, 1)))
except ImportError as exc:
    assert "pip install 'event-vision-sdk[torch]'" in str(exc)
else:
    raise AssertionError("missing torch must raise a useful ImportError")
'''
    completed = subprocess.run([sys.executable, "-c", script], cwd=tmp_path, env=os.environ.copy(), capture_output=True, text=True)
    assert completed.returncode == 0, "FACTORIES_MUST_KEEP_TORCH_OPTIONAL: " + completed.stderr
