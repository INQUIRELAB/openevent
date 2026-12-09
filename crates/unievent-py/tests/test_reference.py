"""Event-for-event agreement with the readers the rest of the field uses.

The reference decodes are files written by OpenEB (RAW, HDF5), dv-processing (AEDAT4) and the Rust command line of the
same workspace: 16-byte ``EventCD`` records, compared as bytes. Each test skips when its reference is not on the host.
"""
import hashlib
import os
import subprocess

import numpy as np
import pytest

import event_vision_sdk as ue
from conftest import sha_array, sha_file

RAW_SMALL = ["sparklers", "200_jets_at_200hz", "80_balls", "hand_spinner"]
RAW_BIG = ["laser", "pedestrians"]


def sha_records(ev) -> str:
    """Hash of the 16-byte records exactly as the reader produced them, padding included (the reference files hold
    OpenEB's records byte for byte)."""
    return hashlib.sha256(ev.records.tobytes()).hexdigest()


def need(path):
    if not os.path.exists(path):
        pytest.skip(f"reference file missing: {path}")
    return path


@pytest.mark.parametrize("name", RAW_SMALL + [pytest.param(n, marks=pytest.mark.slow) for n in RAW_BIG])
def test_raw_equals_openeb(ref_dir, name):
    ev = ue.read(need(f"{ref_dir}/data/{name}.raw"))
    assert sha_records(ev) == sha_file(need(f"{ref_dir}/out/{name}.evcd"))
    # Real files can contain pre-time-base or malformed words even when every delivered event agrees with
    # OpenEB. Preserve that evidence instead of requiring an empty loss ledger (laser.raw has such losses).
    assert ue.Ledger.from_json(ev.ledger.to_json()) == ev.ledger


@pytest.mark.parametrize("name", RAW_SMALL)
def test_hdf5_equals_openeb(ref_dir, name):
    ev = ue.read(need(f"{ref_dir}/data_extra/hdf5/{name}.hdf5"))
    assert sha_records(ev) == sha_file(need(f"{ref_dir}/out/{name}.evcd"))


@pytest.mark.parametrize("name", ["sample_data", "test-minimal", "py_sample_data", "sparklers_LZ4_unclosed", "sparklers_ZSTD_unclosed"])
def test_aedat4_equals_dv_processing(ref_dir, name):
    ev = ue.read(need(f"{ref_dir}/data_extra/aedat4/{name}.aedat4"))
    assert sha_records(ev) == sha_file(need(f"{ref_dir}/out_extra/aedat4/{name}.dv.evcd"))


@pytest.mark.parametrize("name", ["sparklers", "200_jets_at_200hz", "80_balls"])
def test_dat_written_by_openeb_has_the_events_of_the_raw(ref_dir, name):
    raw = ue.read(need(f"{ref_dir}/data/{name}.raw"))
    dat = ue.read(need(f"{ref_dir}/out_extra/dat/{name}_cd.dat"))
    assert len(dat) == len(raw)
    assert sha_array(dat.records) == sha_array(raw.records)


@pytest.mark.parametrize("fmt", ["evt2", "evt21", "evt3", "dat"])
def test_synthetic_files_equal_the_rust_reader(cli, raw_files, tmp_path, fmt):
    out = tmp_path / "o.evcd"
    subprocess.run([cli, "dump-evcd", str(raw_files[fmt]), str(out)], check=True, capture_output=True)
    assert sha_records(ue.read(str(raw_files[fmt]))) == sha_file(out)


@pytest.mark.parametrize("fmt", ["evt2", "evt21", "evt3", "dat"])
def test_ledger_agrees_with_rust(cli, raw_files, fmt):
    output = subprocess.run([cli, "info", str(raw_files[fmt])], check=True, capture_output=True, text=True).stdout
    import json
    rust = json.loads(output.split("ledger=", 1)[1].strip())
    mine = json.loads(ue.read(str(raw_files[fmt])).ledger.summary_json())
    assert mine == rust



@pytest.mark.parametrize(
    "rel",
    ["data/sparklers.raw", "data_extra/hdf5/sparklers.hdf5", "data_extra/aedat4/sparklers_LZ4.aedat4", "data_extra/aedat4/sparklers_ZSTD.aedat4",
     "data_extra/aedat4/sparklers_NONE.aedat4", "data_extra/aedat4/sparklers_LZ4_unclosed.aedat4", "out_extra/dat/sparklers_cd.dat"],
)
def test_real_files_equal_the_rust_reader(cli, ref_dir, tmp_path, rel):
    path = need(f"{ref_dir}/{rel}")
    out = tmp_path / "o.evcd"
    subprocess.run([cli, "dump-evcd", path, str(out)], check=True, capture_output=True)
    assert sha_records(ue.read(path)) == sha_file(out)


def test_the_same_events_in_every_container(ref_dir, tmp_path):
    # RAW -> every other container -> read back: one set of events
    raw = ue.read(need(f"{ref_dir}/data/sparklers.raw"))
    mc = tmp_path / "s.mcap"
    ue.archive.write(str(mc), str(f"{ref_dir}/data/sparklers.raw"))
    assert sha_records(ue.read(str(mc))) == sha_records(raw)
    h5 = ue.read(need(f"{ref_dir}/data_extra/hdf5/sparklers.hdf5"))
    assert sha_records(h5) == sha_records(raw)
    for conv in ("evt2", "evt21", "evt3"):
        p = tmp_path / f"s_{conv}.raw"
        ue.write_raw(str(p), raw, format=conv, geometry=raw.geometry)
        assert sha_array(ue.read(str(p)).records) == sha_array(raw.records), conv
