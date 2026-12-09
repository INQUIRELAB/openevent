"""Regression checks through the installed wheel's public API."""
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import event_vision_sdk as ue

from conftest import synth_events


def test_today_auto_i2c_failure_names_bus(tmp_path):
    if not sys.platform.startswith('linux'):
        pytest.skip('I2C camera opener is Linux only')
    # The fixture intentionally fails before touching a V4L2 device. Hosts with this
    # actual bus need hardware isolation, so they cannot safely execute this check.
    if Path('/dev/i2c-10').exists():
        pytest.skip('host has the auto I2C bus')
    with pytest.raises(ue.ReadError) as exc:
        ue.live.Camera(str(tmp_path / 'not-a-camera'), i2c='auto')
    assert 'i2c /dev/i2c-10' in str(exc.value), 'failed automatic I2C open was suppressed'

def test_today_camera_configure(evt21_file):
    from _controlled_native import run_native
    assert run_native(  # PYTHON_CAMERA_CONFIGURE_ORDER
'''
import sys
import event_vision_sdk as ue
from _controlled_native import armed
with armed('live.start') as start:
    camera = ue.live.replay(sys.argv[1], speed=0)
    start.wait()
    try:
        assert hasattr(camera, 'configure')
        def outcome(facility, value):
            try:
                camera.configure(facility, value)
                return 'accepted'
            except ValueError:
                return 'invalid'
        assert outcome('sensor.stc_ms', b'') == 'invalid'
        assert outcome('nonexistent', b'') == 'invalid'
        assert outcome('sensor.stc_ms', (11).to_bytes(4, 'little')) == 'accepted'
    finally:
        start.release()
        camera.stop()
''', evt21_file)


@pytest.fixture
def evt21_file(tmp_path):
    path = tmp_path / 'events.raw'
    ue.write_raw(str(path), synth_events(20_003), format='evt21')
    return path

def test_today_replay_preserves_every_event(evt21_file):
    expected = ue.read(str(evt21_file), time_base='absolute').records
    for layout in ('aos', 'soa'):
        for words in (64, 257, 4096):
            camera = ue.live.replay(str(evt21_file), speed=0, layout=layout, max_words=words)
            chunks = [e.copy() if layout == 'aos' else e.records.copy() for e in camera.stream(n_events=5000)]
            ledger = camera.stop()
            got = np.concatenate(chunks)
            before = sum(r.events.lo for r in ledger.records if r.cause == 'BeforeTimeBase')
            assert len(got) == len(expected) and before == 0, (layout, words, len(got), before, len(expected))
            # The live decoder uses absolute sensor time; fields compare exactly.
            assert np.array_equal(got, expected)

def test_today_replay_portable_surface():
    assert hasattr(ue.live, 'replay'), 'portable replay is unavailable'
    assert callable(ue.live.replay)
    assert callable(ue.live.available)
    assert hasattr(ue.live, 'Camera')


def test_today_replay_startup_planted_loss_remains_uncertain(evt21_file):
    camera = ue.live.replay(str(evt21_file), speed=0, max_words=64, lose_frame=1)
    got = np.concatenate([e.copy() for e in camera.stream(n_events=5000)])
    ledger = camera.stop()
    assert len(got) < len(ue.read(str(evt21_file)))
    assert not ledger.is_clean
    assert any(r.cause == 'SequenceGap' for r in ledger.records)
