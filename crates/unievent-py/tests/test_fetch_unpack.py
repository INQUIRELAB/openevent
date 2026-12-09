import io
import os
import tarfile
import zipfile

import pytest

import event_vision_sdk as ue

SHA = "0" * 64


def fake_fetch(monkeypatch, archive):
    monkeypatch.setattr(ue.datasets, "_fetch", lambda dataset, split, root, download=False: (archive, SHA, False))


def make_tar(path, members, mode="w:gz"):
    with tarfile.open(path, mode) as tf:
        for name, data in members:
            info = tarfile.TarInfo(name)
            if data is None:
                info.type = tarfile.DIRTYPE
                tf.addfile(info)
            else:
                info.size = len(data)
                tf.addfile(info, io.BytesIO(data))
    return str(path)


def make_zip(path, members):
    with zipfile.ZipFile(path, "w") as zf:
        for name, data in members:
            zf.writestr(name, data)
    return str(path)


def test_default_returns_the_archive_and_extracts_nothing(tmp_path, monkeypatch):
    archive = make_tar(tmp_path / "a.tar.gz", [("top/x.txt", b"x")])
    fake_fetch(monkeypatch, archive)
    got = ue.datasets.fetch("any", root=tmp_path)
    assert str(got["path"]) == archive and "archive" not in got
    assert not (tmp_path / "top").exists()


def test_tar_with_one_top_folder_returns_that_folder(tmp_path, monkeypatch):
    archive = make_tar(tmp_path / "a.tar.gz", [("top/cl/0.npy", b"0"), ("top/di/1.npy", b"1")])
    fake_fetch(monkeypatch, archive)
    got = ue.datasets.fetch("any", root=tmp_path, unpack=True)
    assert str(got["path"]) == str(tmp_path / "top") and str(got["archive"]) == archive
    assert got["sha256"] == SHA and got["downloaded"] is False
    assert (tmp_path / "top" / "cl" / "0.npy").read_bytes() == b"0"
    assert (tmp_path / "top" / "di" / "1.npy").read_bytes() == b"1"


def test_zip_with_two_top_folders_returns_the_directory(tmp_path, monkeypatch):
    archive = make_zip(tmp_path / "a.zip", [("Train/a.bin", b"a"), ("Test/b.bin", b"b")])
    fake_fetch(monkeypatch, archive)
    got = ue.datasets.fetch("any", root=tmp_path, unpack=True)
    assert str(got["path"]) == str(tmp_path)
    assert (tmp_path / "Train" / "a.bin").read_bytes() == b"a" and (tmp_path / "Test" / "b.bin").read_bytes() == b"b"


def test_a_file_that_is_no_archive_comes_back_unchanged(tmp_path, monkeypatch):
    plain = tmp_path / "rec.aedat4"
    plain.write_bytes(b"data")
    fake_fetch(monkeypatch, str(plain))
    got = ue.datasets.fetch("any", root=tmp_path, unpack=True)
    assert str(got["path"]) == str(plain) and "archive" not in got


def test_second_call_does_not_extract_again_and_a_new_archive_does(tmp_path, monkeypatch):
    archive = make_tar(tmp_path / "a.tar.gz", [("top/x.txt", b"one")])
    fake_fetch(monkeypatch, archive)
    ue.datasets.fetch("any", root=tmp_path, unpack=True)
    (tmp_path / "top" / "x.txt").write_bytes(b"edited")
    ue.datasets.fetch("any", root=tmp_path, unpack=True)
    assert (tmp_path / "top" / "x.txt").read_bytes() == b"edited"
    monkeypatch.setattr(ue.datasets, "_fetch", lambda dataset, split, root, download=False: (archive, "1" * 64, False))
    ue.datasets.fetch("any", root=tmp_path, unpack=True)
    assert (tmp_path / "top" / "x.txt").read_bytes() == b"one"


def tar_link(kind, target):
    info = tarfile.TarInfo("top/link")
    info.type, info.linkname = kind, target
    return info


@pytest.mark.parametrize("name", ["/abs.txt", "../escape.txt", "top/../../escape.txt", "C:/escape.txt", "top\\..\\..\\escape.txt"])
@pytest.mark.parametrize("pack", ["tar", "zip"])
def test_unsafe_names_are_refused_before_anything_is_written(tmp_path, monkeypatch, pack, name):
    folder = tmp_path / "root"
    folder.mkdir()
    members = [("top/fine.txt", b"fine"), (name, b"bad")]
    archive = make_tar(folder / "a.tar.gz", members) if pack == "tar" else make_zip(folder / "a.zip", members)
    fake_fetch(monkeypatch, archive)
    with pytest.raises(ValueError, match="unsafe|outside"):
        ue.datasets.fetch("any", root=folder, unpack=True)
    assert sorted(os.listdir(folder)) == [os.path.basename(archive)]
    assert not (tmp_path / "escape.txt").exists() and not os.path.exists("/abs.txt")


@pytest.mark.parametrize("kind", [tarfile.SYMTYPE, tarfile.LNKTYPE])
def test_tar_links_are_refused(tmp_path, monkeypatch, kind):
    folder = tmp_path / "root"
    folder.mkdir()
    path = folder / "a.tar.gz"
    with tarfile.open(path, "w:gz") as tf:
        tf.addfile(tar_link(kind, "/etc/passwd"))
    fake_fetch(monkeypatch, str(path))
    with pytest.raises(ValueError, match="link"):
        ue.datasets.fetch("any", root=folder, unpack=True)
    assert sorted(os.listdir(folder)) == ["a.tar.gz"]


def test_zip_symlink_is_refused(tmp_path, monkeypatch):
    folder = tmp_path / "root"
    folder.mkdir()
    path = folder / "a.zip"
    with zipfile.ZipFile(path, "w") as zf:
        info = zipfile.ZipInfo("top/link")
        info.external_attr = (0o120777) << 16
        zf.writestr(info, "/etc/passwd")
    fake_fetch(monkeypatch, str(path))
    with pytest.raises(ValueError, match="link"):
        ue.datasets.fetch("any", root=folder, unpack=True)
    assert sorted(os.listdir(folder)) == ["a.zip"]
