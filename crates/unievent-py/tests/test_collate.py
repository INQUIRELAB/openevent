import pathlib

import numpy as np
import pytest

torch = pytest.importorskip("torch")

import event_vision_sdk as ue
from event_vision_sdk.torch import EventDataset, FileDataset, collate, collate_packed

CRATES = pathlib.Path(__file__).resolve().parents[2]
RAW = CRATES / "unievent-backend-genx320" / "fixtures" / "hand_wave2_slice.raw"
AEDAT4 = CRATES / "unievent-aedat" / "fixtures" / "sample_small.aedat4"
FIELDS = ("x", "y", "p", "t")


def columns(path):
    ev = ue.read(path, layout="soa")
    return {f: np.asarray(getattr(ev, f)) for f in FIELDS}



def json(ledger):
    return None if ledger is None else ledger.to_json()

def test_padded_batch_over_two_formats_holds_every_event():
    files = [RAW, AEDAT4, RAW]
    loader = torch.utils.data.DataLoader(FileDataset(files), batch_size=3, collate_fn=collate)
    (batch,) = list(loader)
    data = batch["data"]
    want = [columns(f) for f in files]
    lengths = [len(w["t"]) for w in want]
    assert lengths[0] != lengths[1]
    assert data["lengths"].tolist() == lengths
    assert data["mask"].shape == (3, max(lengths)) and data["mask"].sum().item() == sum(lengths)
    for f in FIELDS:
        assert data[f].shape == (3, max(lengths))
        assert data[f].dtype == torch.from_numpy(want[0][f]).dtype
        for i, w in enumerate(want):
            np.testing.assert_array_equal(data[f][i, :lengths[i]].numpy(), w[f])
            assert not data[f][i, lengths[i]:].any()
    assert batch["source"] == [str(f) for f in files] or batch["source"] == files
    assert batch["index"].tolist() == [0, 1, 2]


def test_packed_batch_has_offsets_and_sample_index():
    files = [AEDAT4, RAW]
    loader = torch.utils.data.DataLoader(FileDataset(files), batch_size=2, collate_fn=collate_packed)
    data = next(iter(loader))["data"]
    want = [columns(f) for f in files]
    n = [len(w["t"]) for w in want]
    assert data["offsets"].tolist() == [0, n[0], n[0] + n[1]]
    assert data["batch"].tolist() == [0] * n[0] + [1] * n[1]
    for f in FIELDS:
        np.testing.assert_array_equal(data[f].numpy(), np.concatenate([w[f] for w in want]))


def test_windowed_dataset_batches_with_workers():
    ds = EventDataset([RAW, AEDAT4], n_events=1000)
    loader = torch.utils.data.DataLoader(ds, batch_size=4, collate_fn=collate, num_workers=2)
    total = 0
    for batch in loader:
        data = batch["data"]
        assert data["lengths"].max().item() <= 1000
        assert data["t"].shape[1] == data["lengths"].max().item()
        assert data["lengths"].tolist() == batch["event_count"].tolist()
        total += data["mask"].sum().item()
    assert total == sum(len(columns(f)["t"]) for f in (RAW, AEDAT4))


def test_events_objects_and_structured_arrays_collate_alike():
    ev = ue.read(RAW)
    a = collate([ev, ev[:10]])
    b = collate([np.asarray(ev), np.asarray(ev)[:10]])
    assert a["lengths"].tolist() == b["lengths"].tolist() == [len(ev), 10]
    np.testing.assert_array_equal(a["t"].numpy(), b["t"].numpy())



def test_collated_events_keep_each_samples_geometry_and_ledger():
    ev = ue.read(RAW)
    small = ue.Events.from_records(np.asarray(ev)[:1], (640, 480))
    want = [json(e.ledger) for e in (ev, small)]
    assert want[0] is not None
    for packed in (False, True):
        out = collate([ev, small], packed=packed)
        assert out["geometry"] == [tuple(ev.geometry), (640, 480)]
        assert [json(led) for led in out["ledger"]] == want


def test_pad_value_and_errors():
    s = [{"x": np.array([1, 2], np.uint16), "y": np.zeros(2, np.uint16), "p": np.ones(2, np.uint8), "t": np.array([5, 6], np.int64)},
         {"x": np.array([3], np.uint16), "y": np.zeros(1, np.uint16), "p": np.ones(1, np.uint8), "t": np.array([7], np.int64)}]
    out = collate(s, pad_value=-1)
    assert out["t"].tolist() == [[5, 6], [7, -1]] and out["x"].dtype == torch.uint16
    assert out["mask"].tolist() == [[True, True], [True, False]]
    bad = [dict(s[0]), dict(s[1], t=np.array([7], np.float64))]
    with pytest.raises(TypeError, match="column 't' of sample 1 has a different dtype"):
        collate(bad)
    with pytest.raises(ValueError, match="differ in length"):
        collate([dict(s[0], x=np.array([1], np.uint16))])
    with pytest.raises(ValueError, match="reserved"):
        collate([dict(s[0], lengths=np.zeros(2))])
    with pytest.raises(ValueError, match="empty batch"):
        collate([])
