"""The two ledger JSON forms, and what the persistence parser accepts and refuses.

usage: python ledger_json.py <file.raw> <scratch folder>
"""
import json
import os
import sys

import event_vision_sdk

raw, scratch = sys.argv[1], sys.argv[2]
ledger = event_vision_sdk.read(raw).ledger

full = json.loads(ledger.to_json())
summary = json.loads(ledger.summary_json())
print("persistence keys:", sorted(full))
print("summary keys:    ", sorted(summary))
print("schema", full["schema"], "version", full["version"], "acquisition", full["acquisition"], "branch", full["branch"], "next", full["next"])
print("one summary record: ", json.dumps(summary["records"][0]))
print("one witness record: ", json.dumps(full["incidents"][0]["witnesses"][0]))

path = os.path.join(scratch, "ledger.json")
ledger.save(path)
back = event_vision_sdk.Ledger.load(path)
print("saved", os.path.getsize(path), "bytes; loaded back equal:", back == ledger, "; same text:", back.to_json() == ledger.to_json())


def attempt(label, text):
    try:
        event_vision_sdk.Ledger.from_json(text)
        print(f"{label:<38} accepted")
    except ValueError as e:
        print(f"{label:<38} ValueError: {e}")


attempt("the summary form", ledger.summary_json())
attempt("version 2", json.dumps(dict(full, version=2)))
attempt("without 'partition' (older files)", json.dumps({k: v for k, v in full.items() if k != "partition"}))
attempt("with an extra key", json.dumps(dict(full, note="hand edit")))
attempt("overlaps edited", json.dumps(dict(full, overlaps=[["1.0.1", "1.0.2"]])))
attempt("an unknown cause", ledger.to_json().replace('"BeforeTimeBase"', '"Bogus"', 1))
