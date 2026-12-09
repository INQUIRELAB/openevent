import pickle

import pytest

import event_vision_sdk as ue
from conftest import synth_events

torch = pytest.importorskip("torch", exc_type=ImportError)
uet = pytest.importorskip("event_vision_sdk.torch", exc_type=ImportError)

GEOMETRY = (64, 48)


def tree(root, ext, **write):
    files = []
    for n, name in enumerate(["sp", "cl", "di"]):
        for k in range(2):
            folder = root / name
            folder.mkdir(exist_ok=True)
            path = str(folder / f"{k}.{ext}")
            ue.write(path, synth_events(120, w=GEOMETRY[0], h=GEOMETRY[1], seed=10 * n + k), **write)
            files.append(path)
    return sorted(files)


def test_npy_with_the_default_fused_names_fused_false(tmp_path):
    files = tree(tmp_path, "npy")
    data = uet.FileDataset(files, representation="count_image", open_kwargs={"geometry": GEOMETRY})
    with pytest.raises(ValueError, match=r"fused=False") as e:
        data[0]
    assert files[0] in str(e.value) and "use read()" in str(e.value)


def test_npy_with_fused_false_builds_the_same_tensor_as_reading_first(tmp_path):
    files = tree(tmp_path, "npy")
    data = uet.FileDataset(files, representation="count_image", fused=False, open_kwargs={"geometry": GEOMETRY})
    sample = data[0]
    expected = ue.represent(ue.read(files[0], geometry=GEOMETRY), "count_image")
    assert tuple(sample["data"].shape) == (2, 48, 64)
    assert (sample["data"].numpy() == expected).all()


def test_other_errors_of_the_fused_path_pass_through_unchanged(tmp_path):
    files = tree(tmp_path, "dat")
    data = uet.FileDataset(files, representation="not_a_kind")
    with pytest.raises(ValueError, match="kind") as e:
        data[0]
    assert "fused=False" not in str(e.value)


def test_dat_fused_default_still_works(tmp_path):
    files = tree(tmp_path, "dat")
    assert tuple(uet.FileDataset(files, representation="count_image")[0]["data"].shape) == (2, 48, 64)


def test_labels_folder_uses_sorted_parent_names(tmp_path):
    files = tree(tmp_path, "npy")
    data = uet.FileDataset(files, representation="count_image", labels="folder", fused=False, open_kwargs={"geometry": GEOMETRY})
    assert data.classes == ("cl", "di", "sp")
    assert data.labels == [0, 0, 1, 1, 2, 2]
    assert [data[i]["label"] for i in range(len(data))] == data.labels
    assert pickle.loads(pickle.dumps(data)).classes == data.classes


def test_explicit_labels_are_unchanged_and_have_no_classes(tmp_path):
    files = tree(tmp_path, "npy")
    data = uet.FileDataset(files, labels=list("abcdef"))
    assert data.labels == list("abcdef") and data.classes is None


def test_labels_other_string_and_wrong_length_are_refused(tmp_path):
    files = tree(tmp_path, "npy")
    with pytest.raises(ValueError, match="'folder'"):
        uet.FileDataset(files, labels="parent")
    with pytest.raises(ValueError, match="one label per file"):
        uet.FileDataset(files, labels=[0, 1])


def test_dataloader_batches_integer_folder_labels(tmp_path):
    files = tree(tmp_path, "npy")
    data = uet.FileDataset(files, representation="count_image", labels="folder", fused=False, open_kwargs={"geometry": GEOMETRY})
    batch = next(iter(torch.utils.data.DataLoader(data, batch_size=3, collate_fn=uet.collate)))
    assert batch["label"].dtype == torch.int64 and batch["label"].tolist() == [0, 0, 1]
