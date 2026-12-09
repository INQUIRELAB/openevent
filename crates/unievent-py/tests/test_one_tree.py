from pathlib import Path

import numpy as np
import pytest

import event_vision_sdk as ue
from event_vision_sdk import _native as n

ROOT = Path(__file__).resolve().parents[3]
TINY = ROOT / "crates/unievent-hdf5/fixtures/tiny_1.hdf5"


def test_file_dataset_takes_receipt_or_transform_and_refuses_both():
    torch = pytest.importorskip("torch")
    from event_vision_sdk.torch import FileDataset
    with pytest.raises(ValueError, match="transform"):
        FileDataset([str(TINY)], transform=lambda e: e, receipt=True)
    ds = FileDataset([str(TINY)], transform=lambda e: torch.as_tensor(len(e)))
    assert int(ds[0]["data"]) == 1
    with pytest.raises(ValueError, match="representation= or transform="):
        FileDataset([str(TINY)], representation="count_image", transform=lambda e: e)


def test_window_reader_reports_late_like_the_stacked_histogram():
    rec = ue.open(str(TINY))
    w, h = rec.geometry
    r = n.WindowReader(rec, "rvt", ends=[10**9])
    out = np.empty((1,) + r.shape, np.uint8)
    assert r.fill(out) == 1
    assert set(r.report) == {"used", "out_of_geometry", "outside_window", "late"}
    s = n.StackedHistogram("rvt", geometry=(w, h), ends=[10**9])
    assert set(s.report) == set(r.report)


def test_window_reader_downsample_rounds_geometry_up():
    rec = ue.open(str(TINY))
    w, h = rec.geometry
    r = n.WindowReader(rec, "rvt", ends=[10**9], downsample=3)
    assert r.shape[1:] == (-(-h // 3), -(-w // 3))
    with pytest.raises(ValueError):
        n.WindowReader(rec, "rvt", ends=[10**9], downsample=0)
