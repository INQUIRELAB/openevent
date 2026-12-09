"""AoS packing agrees with the decoders' native columns in every supported container."""
import sys
import gc

import numpy as np
import pytest

import event_vision_sdk as ue
from conftest import synth_arrays


FIELDS = ("x", "y", "p", "t")


def assert_records_match_columns(path, expected=None):
    recording = ue.open(str(path), time_base="absolute")
    default = recording.read()
    columns = recording.read(layout="soa")
    assert default.layout == "aos" and columns.layout == "soa"
    assert default.geometry == columns.geometry
    records = default.records
    assert records.dtype.names == FIELDS
    assert records.dtype.itemsize == 16
    assert [records.dtype.fields[f][1] for f in FIELDS] == [0, 2, 4, 8]
    assert [records.dtype.fields[f][0] for f in FIELDS] == [
        np.dtype("<u2"), np.dtype("<u2"), np.dtype("<i2"), np.dtype("<i8")
    ]
    assert not records.flags.writeable
    assert records.base is not None
    assert len(records) == len(columns) > 0
    for i, field in enumerate(FIELDS):
        # Access the SoA decoder's own column, without converting it into records.
        native = getattr(columns, field)
        np.testing.assert_array_equal(records[field], native, err_msg=field)
        if expected is not None:
            np.testing.assert_array_equal(records[field], expected[i], err_msg=field)
    assert not np.any(records.view(np.uint8).reshape(-1, 16)[:, 6:8])


@pytest.fixture(scope="module")
def packing_events():
    arrays = synth_arrays(130_001, seed=83, span=900_000)
    return ue.Events.from_arrays(*arrays, (320, 320)), arrays


@pytest.mark.parametrize("fmt", ["evt2", "evt21", "evt3", "dat"])
@pytest.mark.skipif(sys.platform != "linux", reason="zero-copy sealed storage is memfd and mprotect on Linux only; other systems get a read-only copy by design")
def test_default_records_match_native_columns_in_generated_files(tmp_path, packing_events, fmt):
    events, arrays = packing_events
    path = tmp_path / ("events.dat" if fmt == "dat" else "events.raw")
    if fmt == "dat":
        ue.write_dat(str(path), events)
    else:
        ue.write_raw(str(path), events, format=fmt)
    assert_records_match_columns(path, arrays)


@pytest.mark.parametrize("fmt", ["evt2", "evt21", "evt3"])
@pytest.mark.skipif(sys.platform != "linux", reason="zero-copy sealed storage is memfd and mprotect on Linux only; other systems get a read-only copy by design")
def test_default_records_match_native_columns_in_mcap_codecs(tmp_path, packing_events, fmt):
    # The writer uses XDC1 for EVT21 and zstd for EVT2/EVT3 payloads.
    events, arrays = packing_events
    raw = tmp_path / "events.raw"
    ue.write_raw(str(raw), events, format=fmt)
    path = tmp_path / "events.mcap"
    ue.archive.write(str(path), str(raw), packet_bytes=4096, chunk_bytes=65536)
    assert_records_match_columns(path, arrays)


@pytest.mark.parametrize("relative", [
    "data_extra/aedat4/sparklers_NONE.aedat4",
    "data_extra/aedat4/sparklers_LZ4.aedat4",
    "data_extra/aedat4/sparklers_ZSTD.aedat4",
    "data_extra/hdf5/sparklers.hdf5",
])
def test_default_records_match_native_columns_in_external_containers(ref_dir, relative):
    path = ref_dir / relative
    assert path.is_file(), f"required packing reference missing: {path}"
    assert_records_match_columns(path)


def test_default_record_view_survives_owner_deletion_and_pool_reuse(tmp_path, packing_events):
    events, _ = packing_events
    path = tmp_path / "retained.dat"
    ue.write_dat(str(path), events)
    owner = ue.read(str(path), time_base="absolute")
    held = owner.records[777:50_000]
    before = held.tobytes()
    del owner
    gc.collect()
    for _ in range(4):
        replacement = ue.read(str(path), time_base="absolute").records
        assert len(replacement) == len(events)
        del replacement
    assert not held.flags.writeable and held.base is not None
    assert held.tobytes() == before
