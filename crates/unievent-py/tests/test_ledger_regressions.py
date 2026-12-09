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


def test_today_ledger_equality_keeps_identities():
    a, b = ue.Ledger(), ue.Ledger()
    for ledger in (a, b):
        ledger.record('Decode', 'ReservedWord', 3)
    assert a.acquisition != b.acquisition
    assert a != b, 'independent incident identities compared equal'
    assert a == ue.Ledger.from_json(a.to_json())
    data = json.loads(a.to_json())
    data['branch'] += 1
    assert a != ue.Ledger.from_json(json.dumps(data)), 'branch identity compared equal'

def test_today_ledger_version_error():
    data = json.loads(ue.Ledger().to_json())
    data['version'] = 2
    with pytest.raises(ValueError) as exc:
        ue.Ledger.from_json(json.dumps(data))
    assert 'unsupported ledger JSON version 2' in str(exc.value), 'version error omitted the received version'


def test_today_clean_except_declared_and_persistence(tmp_path):
    assert hasattr(ue.Ledger(), 'clean_except_declared'), 'declared cleanliness is unavailable'
    assert ue.Ledger().clean_except_declared
    path = tmp_path / 'declared.raw'
    ue.write_raw(str(path), synth_events(40))
    ledger = ue.read(str(path)).ledger
    assert not ledger.is_clean
    assert ledger.is_declared, 'declared RAW EOF was treated as an unexplained loss'
    assert not ledger.clean_except_declared and ledger.state == 'unproven', 'a declared unbounded end is not clean except declared'
    restored = ue.Ledger.from_json(ledger.to_json())
    assert restored.is_declared, 'persistence lost the validated declaration'
    assert restored == ledger
    unknown = ue.Ledger()
    unknown.record('Io', 'Unknown', None)
    assert not unknown.is_declared, 'undeclared uncertainty was accepted'
    data = json.loads(ledger.to_json())
    data['declarations'][0]['kind'] = 'invented'
    with pytest.raises(ValueError, match='declaration'):
        ue.Ledger.from_json(json.dumps(data))
