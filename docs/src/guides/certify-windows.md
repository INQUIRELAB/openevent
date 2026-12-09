# Certifying time windows

A damaged recording often still holds stretches that are exactly right. A
window certificate says, window by window, which ones you can use.

Seal a file while it is known good. `seal` reads it on both time bases
(absolute, and the default `first` base that `evs.read` uses) and writes a
sidecar `FILE.ueseal`: the file's size and SHA-256; the declared metadata that
shapes what a reader builds from the events (format, geometry, time unit); the
first time base origin (absolute minus default time of the first event); the
window length; the origin `t0` (the earliest absolute event time floored to a
whole window); and, for each window, its event count and the first 16 bytes of
a SHA-256 over its events (x u16, y u16, p u8, absolute t i64, default-base t
i64, little endian, in file order). Window bounds are in absolute time.

```python
import event_vision_sdk as evs

evs.cert.seal("run.raw", window_us=50_000)              # writes run.raw.ueseal
cert = evs.cert.certify("copy_of_run.raw", seal="run.raw.ueseal")
print(cert)                                       # counts per verdict
good = [(v["start_us"], v["end_us"]) for v in cert.kept()]
bad = [v["window"] for v in cert if v["verdict"] == "changed"]

cert = evs.cert.certify("copy_of_run.raw")              # no seal: the ledger decides
print(cert.state, cert.verdict_at(6_000_000))
```

With a seal, a window is `exact` when its count and hash equal the sealed
ones and `changed` otherwise; a sealed window that is now empty is `changed`,
and events outside the sealed windows fall in `unsealed` windows. An `exact`
window is exact on one time base, named by `cert.time_base`. The seal holds
a hash per window for each base. `certify` checks the default base, `first`,
the times `evs.read` returns; pass `time_base="absolute"` to check the times
`evs.read(..., time_base="absolute")` returns. If the declared format,
geometry, time unit or, on the default base, first time base origin differs
from the seal,
`cert.metadata_changed` names each difference and every sealed window is
`changed`: the events may be intact, but every tensor built from them is not. Without a
seal the certificate rests on the read's loss ledger. It lists the windows
from the first to the last event; any other window is `unknown`. On a file
whose ledger is clean, clean except declared, or unproven, every listed window
is `kept`. On any other file, windows that meet a located damage site (its
events, plus one window either side) are `suspect` and the rest `kept`; a
damaged file with no located site is `suspect` throughout. Only a seal can
prove a window exact: a change the decoder cannot see, such as a flipped
address bit, leaves the ledger clean.

The command line writes the same seal: `openevent seal run.raw [--window-us N]
[--out SEAL]`.
