"""A Recording reopens its source for each read or stream."""
import errno
import shutil
import numpy as np
import pytest
import event_vision_sdk as ue
from conftest import sha_array, synth_events


@pytest.mark.parametrize("kind", ["evt2", "evt21", "evt3", "dat", "mcap", "hdf5", "aedat4"])
def test_today_reopen_errno_and_filename(tmp_path, kind, request):
    path = tmp_path / ("recording." + ("raw" if kind.startswith("evt") else kind))
    events = synth_events(20)
    if kind.startswith("evt"):
        ue.write_raw(str(path), events, format=kind)
    elif kind == "dat":
        ue.write_dat(str(path), events)
    elif kind == "mcap":
        ue.archive.write(str(path), events)
    else:
        ref_dir = request.getfixturevalue("ref_dir")
        source = ref_dir / ("data_extra/hdf5_synth/tiny_3.hdf5" if kind == "hdf5" else "data_extra/aedat4/test-minimal.aedat4")
        if not source.exists():
            pytest.skip("Reference fixture absent")
        shutil.copyfile(source, path)
    recording = ue.open(str(path))
    path.unlink()
    for operation in (recording.read, lambda: next(recording.stream(n_events=16))):
        error = None
        try:
            operation()
        except OSError as caught:
            error = caught
        assert isinstance(error, ue.ReadError) and error.errno == errno.ENOENT and error.filename == str(path), "REOPEN_MUST_KEEP_ERRNO_AND_FILENAME: " + repr(error)


def test_today_reopen_reads_a_replaced_aedat4_file(tmp_path, ref_dir):
    first = ref_dir / "data_extra/aedat4/sample_data.aedat4"
    second = ref_dir / "data_extra/aedat4/test-minimal.aedat4"
    if not (first.exists() and second.exists()):
        pytest.skip("Reference fixture absent")
    path = tmp_path / "recording.aedat4"
    shutil.copyfile(first, path)
    recording = ue.open(str(path))
    assert len(recording.read()) == len(ue.read(str(first)))
    staged = tmp_path / "staged.aedat4"
    shutil.copyfile(second, staged)
    staged.replace(path)
    want = ue.read(str(second))
    got = recording.read()
    assert len(got) == len(want) and (got.t == want.t).all(), "REOPEN_MUST_READ_THE_REPLACED_FILE"
    assert sum(len(c) for c in recording.stream()) == len(want), "REOPEN_MUST_READ_THE_REPLACED_FILE"


def test_today_reopen_reads_a_replaced_archive(tmp_path):
    first, second = synth_events(5000, seed=3), synth_events(5000, seed=4)
    path, staged = tmp_path / "recording.mcap", tmp_path / "staged.mcap"
    ue.archive.write(str(path), first, geometry=(320, 320))
    recording = ue.open(str(path))
    ue.archive.write(str(staged), second, geometry=(320, 320))
    staged.replace(path)
    got = [c for c in recording.stream()]
    assert sha_array(np.concatenate(got)) == sha_array(second.as_aos().records), "REOPEN_MUST_READ_THE_REPLACED_ARCHIVE"
