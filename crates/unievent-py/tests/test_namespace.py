import subprocess
import sys

import event_vision_sdk as ue

MOVED = {"Incident": "evidence", "Interval": "evidence", "LossRecord": "evidence", "Witness": "evidence",
         "xdc1_decode": "archive", "xdc1_encode": "archive", "usb_preflight": "live",
         "Certificate": "cert", "certify": "cert", "seal": "cert"}


def test_internal_names_left_the_front_page():
    front = set(ue.__all__)
    assert not front & set(MOVED)
    assert not set(dir(ue)) & set(MOVED)
    assert {"open", "read", "represent", "Events", "Ledger", "show", "evidence"} <= front
    assert len(front) <= 34
    assert "receipt" not in front and ue.receipt is ue.cert.receipt


def test_old_import_paths_still_work_and_name_the_same_objects():
    for name, home in MOVED.items():
        new = getattr(getattr(ue, home), name)
        assert getattr(ue, name) is new
        ns = {}
        exec(f"from event_vision_sdk import {name} as old", ns)
        assert ns["old"] is new
    from event_vision_sdk.evidence import Ledger
    assert Ledger is ue.Ledger


def test_star_import_needs_no_optional_dependency():
    code = "import sys; sys.modules['torch'] = None\nfrom event_vision_sdk import *\nprint(sorted(k for k in dir() if not k.startswith('_'))[:3])"
    subprocess.run([sys.executable, "-c", code], check=True, capture_output=True, timeout=60)
