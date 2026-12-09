"""Failed replacements preserve existing files and clean same-directory scratch."""
import os
import subprocess
import sys
import pytest


@pytest.mark.parametrize("writer", ["ledger", "archive"])
@pytest.mark.skipif(sys.platform == "win32", reason="needs the POSIX resource module")
def test_today_atomic_failed_replacement(tmp_path, writer):
    output = tmp_path / "saved"
    original = b"previous recording or ledger\n" * 100
    output.write_bytes(original)
    script = r'''
import resource, signal, sys
import event_vision_sdk as ue
signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
resource.setrlimit(resource.RLIMIT_FSIZE, (1024, 1024))
try:
    if sys.argv[2] == 'ledger':
        ledger = ue.Ledger()
        for i in range(100):
            ledger.record('Decode', 'ReservedWord', 1)
        ledger.anomaly('Io', 'large anomaly ' + ('x' * 8192), 1)
        ledger.save(sys.argv[1])
    else:
        events = ue.Events.from_arrays(list(range(1000)), [1]*1000, [1]*1000, list(range(1000)), (1024, 8))
        ue.archive.write(sys.argv[1], events)
except ue.WriteError:
    print('expected write failure', flush=True)
'''
    result = subprocess.run([sys.executable, "-c", script, str(output), writer], capture_output=True, text=True, timeout=30)
    assert result.returncode == 0 and "expected write failure" in result.stdout, (result.returncode, result.stdout, result.stderr)
    assert output.read_bytes() == original and sorted(p.name for p in tmp_path.iterdir()) == ["saved"], "ATOMIC_REPLACEMENT_MUST_KEEP_OLD_TARGET"
