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


def test_today_write_errors(tmp_path):
    events = synth_events(16)
    for write in (ue.write_raw, ue.write_dat, ue.archive.write):
        with pytest.raises(OSError) as exc:
            write(str(tmp_path / 'missing' / 'out'), events)
        assert type(exc.value).__name__ == 'WriteError', str(exc.value)
        assert isinstance(exc.value, ue.WriteError)
    with pytest.raises(ValueError):
        ue.write_raw(str(tmp_path / 'out'), events, format='invalid')


def test_today_live_record_write_error(tmp_path):
    path = tmp_path / 'events.raw'
    ue.write_raw(str(path), synth_events(32))
    with pytest.raises(OSError) as exc:
        ue.live.replay(str(path), record=str(tmp_path / 'missing' / 'record.raw'))
    assert type(exc.value).__name__ == 'WriteError', 'live recording raised a read error'
