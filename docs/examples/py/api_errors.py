"""Which exception each kind of mistake raises. Every call below fails on purpose.

usage: python api_errors.py <file.raw> <scratch folder>
"""
import os
import sys

import numpy as np
import event_vision_sdk
from event_vision_sdk import ReadError

raw, scratch = sys.argv[1], sys.argv[2]
events = event_vision_sdk.read(raw)


def attempt(label, call):
    try:
        call()
        print(f"{label:<44} no exception")
    except Exception as e:
        print(f"{label:<44} {type(e).__name__}: {e}")


attempt("open a missing file", lambda: event_vision_sdk.open(os.path.join(scratch, "missing.raw")))
attempt("open with an unknown format name", lambda: event_vision_sdk.open(raw, format="evt5"))
attempt("open with an unknown keyword", lambda: event_vision_sdk.open(raw, chunk=4096))
attempt("read with layout='rows'", lambda: event_vision_sdk.open(raw).read(layout="rows"))
attempt("stream with delta_t=0", lambda: event_vision_sdk.open(raw).stream(delta_t=0))
attempt("stream with n_events=0", lambda: event_vision_sdk.open(raw).stream(n_events=0))
attempt("ledger() before any read finished", lambda: event_vision_sdk.open(raw).ledger())
attempt("index past the last event", lambda: events[len(events)])
attempt("write_raw with a negative time", lambda: event_vision_sdk.write_raw(
    os.path.join(scratch, "neg.raw"), event_vision_sdk.Events.from_arrays([1], [1], [1], [-5], geometry=(4, 4))))
attempt("write_raw into a missing folder", lambda: event_vision_sdk.write_raw(os.path.join(scratch, "no", "such", "out.raw"), events))
attempt("represent with an unknown option", lambda: event_vision_sdk.represent(events, "event_count", colour=True))
attempt("Ledger.from_json on a summary", lambda: event_vision_sdk.Ledger.from_json(events.ledger.summary_json()))
attempt("xdc1_decode of a cut body", lambda: event_vision_sdk.xdc1_decode(event_vision_sdk.xdc1_encode(b"\0" * 64)[:-1], 64))
attempt("live.Camera with csi2_regs", lambda: event_vision_sdk.live.Camera(csi2_regs="/dev/mem"))
attempt("live.replay with policy='keep_all'", lambda: event_vision_sdk.live.replay(raw, policy="keep_all"))
print("ReadError is an OSError:", issubclass(ReadError, OSError))
print("arrays from a read are read-only:", not events.x.flags.writeable, isinstance(events.records, np.ndarray))
