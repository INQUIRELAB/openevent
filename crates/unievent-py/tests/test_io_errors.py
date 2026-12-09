"""OS error attributes at the Python file I/O boundary."""
import errno
import pytest
import event_vision_sdk as ue
from conftest import synth_events


def test_today_io_errno_and_filename(tmp_path):
    events = synth_events(16)
    missing = str(tmp_path / "missing" / "out.raw")
    operations = [
        (lambda: ue.open(missing), ue.ReadError),
        (lambda: ue.archive.inspect(missing), ue.ReadError),
        (lambda: ue.archive.write(str(tmp_path / "out.mcap"), missing), ue.ReadError),
        (lambda: ue.write_raw(missing, events), ue.WriteError),
        (lambda: ue.write_dat(missing, events), ue.WriteError),
        (lambda: ue.archive.write(missing, events), ue.WriteError),
        (lambda: ue.Ledger().save(missing), ue.WriteError),
    ]
    for operation, expected in operations:
        error = None
        try:
            operation()
        except OSError as caught:
            error = caught
        assert isinstance(error, expected) and error.errno == errno.ENOENT and error.filename == missing, "IO_ERROR_MUST_KEEP_ERRNO_AND_FILENAME: " + repr(error)


def test_today_io_non_os_error_has_no_errno(tmp_path):
    invalid = tmp_path / "invalid.raw"
    invalid.write_bytes(b"% end\n")
    with pytest.raises(ue.ReadError) as caught:
        ue.open(str(invalid))
    assert caught.value.errno is None
