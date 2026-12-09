"""Save a loss ledger, then write RAW, DAT and archive files from the events of a RAW file."""
import sys
import tempfile
from pathlib import Path
import event_vision_sdk

path = sys.argv[1] if len(sys.argv) > 1 else "recording.raw"
recording = event_vision_sdk.open(path)
events = recording.read()

ledger = events.ledger
json_str = ledger.to_json()  # full identity-preserving JSON
summary = ledger.summary_json()  # compact summary
restored = event_vision_sdk.Ledger.from_json(json_str)
print(f"ledger json: {len(json_str)} characters, summary: {len(summary)} characters")
print(f"restored ledger equals the original: {restored == ledger}")

sample = events[:100_000]

with tempfile.TemporaryDirectory() as folder:
    raw_path = str(Path(folder) / "output.raw")
    dat_path = str(Path(folder) / "output.dat")
    mcap_path = str(Path(folder) / "output.mcap")

    print(f"write_raw: {event_vision_sdk.write_raw(raw_path, sample, format='evt3')} payload bytes")
    print(f"write_dat: {event_vision_sdk.write_dat(dat_path, sample)} payload bytes")
    print(f"archive.write: {event_vision_sdk.archive.write(mcap_path, sample)}")

    info = event_vision_sdk.archive.inspect(mcap_path)
    print(f"records: {info['records']}, closed: {info['closed']}")

    for name, file in (("RAW", raw_path), ("DAT", dat_path), ("archive", mcap_path)):
        print(f"{name} reads back {len(event_vision_sdk.read(file))} of {len(sample)} events")
