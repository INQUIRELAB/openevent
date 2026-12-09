# Reports and ledger files

event-vision-sdk writes three kinds of text besides event data:

- **ledger JSON**, in two forms: a summary, and a versioned file that keeps
  every incident;
- **command reports**: the `key=value` lines of `event-vision-sdk info`,
  `capture` and `bench`, and the JSON and CSV files of `event-vision-sdk latency`;
- **configuration records**: a profile's canonical TOML, and the session
  TOML that puts requested and observed values side by side.

| Report | Written by | Form | Versioned | Read back by |
|---|---|---|---|---|
| Ledger summary | `LossLedger::to_json()` (Rust), `Ledger.summary_json()` (Python), the `ledger=` line of `info`, `dump-evcd`, `hash`, `capture` and live `bench` | JSON | No | Nothing in the SDK |
| Ledger file | `Ledger.to_json()`, `Ledger.save()` (Python) | JSON | `"schema": "event_vision_sdk.ledger"`, `"version": 1` | `Ledger.from_json()`, `Ledger.load()` |
| File report | `event-vision-sdk info`, `dump-evcd`, `hash`, file `bench` | `key=value` lines on stdout | No | Nothing in the SDK |
| Live report | `event-vision-sdk capture`, live `bench` | `key=value` lines on stdout; `capture` also writes `<out>.ledger.txt` | No | Nothing in the SDK |
| Latency reports | `event-vision-sdk latency calibrate`, `run`, `audit-buffers` | `cal.json`, `summary.json`, `slots.csv`, `frames.csv`, `mask.txt`, JSON on stdout | No | `run --mask` reads `mask.txt` |
| Profile | `Resolved::to_toml()` | TOML | `schema_version = 1` | `resolve()` |
| Session record | `Session::to_toml()` (profile crate) | TOML, the profile plus `[effective]` | `schema_version = 1` | `Session::parse()` |

The archive's own JSON records are part of the archive format. See
[Archive and XDC1 format](archive-xdc1.md).

## Ledger summary JSON

The summary has three keys. It holds counts, not identities, so it cannot
rebuild a ledger.

```json
{"records":[{"stage":"Decode","cause":"BeforeTimeBase","frames":0,"packets":0,"words":5,"bytes":0,"events":5,"events_hi":5,"events_kind":"exact","first_offset":null},
            {"stage":"Io","cause":"Unknown","frames":0,"packets":0,"words":0,"bytes":0,"events":0,"events_hi":null,"events_kind":"at_least","first_offset":98304}],
 "anomalies":[],
 "overlaps":[]}
```

| Key | Content |
|---|---|
| `records[]` | One aggregate per stage and cause: `stage`, `cause`, `frames`, `packets`, `words`, `bytes`, `events` (the lower bound), `events_hi` (the upper bound, `null` when unknown), `events_kind`, `first_offset` |
| `events_kind` | `"exact"` (lower equals upper bound), `"between"` (a finite range), `"at_least"` (no upper bound) |
| `anomalies[]` | Counted oddities that lose nothing: `stage`, `name`, `count` |
| `overlaps[]` | Pairs of incidents that may count the same events, each id written `source:<hex>/branch:<n>/incident:<n>` or `process:<hex>/branch:<n>/incident:<n>` |

Per-cause records are aggregates. Summing their `events` does not give the
unique number of lost events, because two records can witness the same
loss. Use the ledger's `events_lost` for the total.

The acquisition id in `overlaps` uses the `source:<hex>` prefix when
derived from the file (path openers derive a stable identity from the
canonical path and file metadata), and the `process:<hex>` prefix when
minted in the process (generic byte-stream readers). Two reads of the
same file through a path opener give the same acquisition id. Compare
`records` and `anomalies` when identity does not matter.

`event-vision-sdk info` on the GenX320 fixture prints the summary as its last line
(the command is described in [CLI](../cli.md)):

```bash
event-vision-sdk info crates/unievent-backend-genx320/fixtures/hand_wave2_slice.raw
```

```text
file=crates/unievent-backend-genx320/fixtures/hand_wave2_slice.raw
header.camera_integrator_name=rp1-cfe
header.date=2026-10-07 13:42:47
header.format=EVT21;height=320;width=320
header.generation=320.0
header.plugin_integrator_name=Prophesee
header.plugin_name=hal_plugin_prophesee
header.sensor_name=GenX320
header.serial_number=genx320 10-003c
format=Evt21 geometry=Some(Geometry { width: 320, height: 320 }) word_order=Native
header_bytes=245 payload_bytes=98304
events=11269 on_events=5924 triggers=0 time_shift_us=Some(2686400)
first_txyp=Some((0, 123, 239, 0)) last_txyp=Some((16219, 41, 18, 1))
decode_wall_s=0.000 ev_per_s=74347995
lost_lo=5 lost_hi=unbounded (a file cut on a word boundary leaves no trace in its bytes, so its end stands as Io/Unknown)
ledger={"records":[{"stage":"Decode","cause":"BeforeTimeBase","frames":0,"packets":0,"words":5,"bytes":0,"events":5,"events_hi":5,"events_kind":"exact","first_offset":null},{"stage":"Io","cause":"Unknown","frames":0,"packets":0,"words":0,"bytes":0,"events":0,"events_hi":null,"events_kind":"at_least","first_offset":98304}],"anomalies":[],"overlaps":[]}
```

`decode_wall_s` and `ev_per_s` time that one run on a Linux x86-64 workstation (x86-64); they
change from run to run.

## Ledger file (version 1)

The Python `Ledger.to_json()` writes the summary's three keys plus
`declarations` and `partition`, and adds what a ledger needs to be
rebuilt exactly:

| Key | Content |
|---|---|
| `schema`, `version` | `"event_vision_sdk.ledger"` and `1` |
| `acquisition` | The acquisition id. Path openers derive it from the file; generic readers mint one in the process. IDs at or above 2^63 are process-minted |
| `branch` | The branch id of this view (0 for the trunk) |
| `next` | The next incident number this view will issue |
| `incidents[]` | Each incident: `id` as `[acquisition, branch, number]`, and its `witnesses` |
| `witnesses[]` | `record` (stage, cause, the counts, `events` as `[lo, hi]` with `hi` `null` when unknown), and three spans: `seq` as `[stream, boot, start, end]`, `ticks` as `[epoch, start, end]`, `poll` as `[poller, start, end]`, each `null` when absent |
| `anomaly_records[]` | Each anomaly with its incident `id`, `stage`, `name`, `count` |
| `declarations[]` | Each declaration with its incident `id` and `kind`: `"stopping_bytes"` (with `max_bytes`), `"startup_boundary"` (a `DeclaredStartupGap` boundary), or `"raw_eof"` (with `payload_bytes`) |
| `partition[]` | Ids of the aggregates recorded as disjoint from every other loss |

Note the two shapes of `events`: a number plus `events_hi` in `records`, a
`[lo, hi]` pair inside a witness.

`Ledger.from_json()` checks, in order:

1. `schema` is `"event_vision_sdk.ledger"` and `version` is `1`. Anything else, the
   summary form included, raises `ValueError`.
2. Every incident, witness, stage and cause parses. An unknown stage or
   cause name raises `ValueError` and lists the known ones.
3. The ledger rebuilt from the incidents gives the same `overlaps` as the
   file. A hand-edited `overlaps` raises `ValueError`.

Extra keys are ignored.

### Example

Source: `docs/examples/py/ledger_json.py`

```python
{{#include ../../../examples/py/ledger_json.py}}
```

```bash
python docs/examples/py/ledger_json.py crates/unievent-backend-genx320/fixtures/hand_wave2_slice.raw scratch
```

**Output:**

```text
persistence keys: ['acquisition', 'anomalies', 'anomaly_records', 'branch', 'declarations', 'incidents', 'next', 'overlaps', 'partition', 'records', 'schema', 'version']
summary keys:     ['anomalies', 'overlaps', 'records']
schema event_vision_sdk.ledger version 1 acquisition 5171165820647794219 branch 0 next 2
one summary record:  {"stage": "Decode", "cause": "BeforeTimeBase", "frames": 0, "packets": 0, "words": 5, "bytes": 0, "events": 5, "events_hi": 5, "events_kind": "exact", "first_offset": null}
one witness record:  {"poll": null, "record": {"bytes": 0, "cause": "BeforeTimeBase", "events": [5, 5], "first_offset": null, "frames": 0, "packets": 0, "stage": "Decode", "words": 5}, "seq": null, "ticks": null}
saved 1082 bytes; loaded back equal: True ; same text: True
the summary form                       ValueError: ledger JSON requires the event_vision_sdk.ledger persistence schema (summary JSON is not persistence)
version 2                              ValueError: unsupported ledger JSON version 2 (supported version 1)
without 'partition' (older files)      accepted
with an extra key                      accepted
overlaps edited                        ValueError: ledger JSON overlap mismatch
an unknown cause                       ValueError: unknown cause 'Bogus'; causes are BeforeTimeBase, ReservedWord, OutOfGeometry, InvalidVectorBase, UnsupportedEventClass, TruncatedStream, ReceiverDiscard, MissingFrameMarker, MarkerMidFrame, MarkerUnresolved, BufferError, SequenceGap, FrameGap, SensorTimeHole, QueueOverflow, CorruptPacket, IntentionalFilter, OutsideTimeWindow, Unknown, SourceError, WriteError, InvalidLength, CoverageGap, DeclaredStartupGap, VerifiedEmptyTail
```

The acquisition id differs on every run when the reader mints it. A path
opener derives a stable id from the file, so reopening the same unchanged
file gives the same id.

Two behaviours to know:

- The summary form raises `ValueError` that names the persistence schema.
  An unsupported version number raises a different `ValueError` that names
  the version it found and the one it supports.
- Older persistence objects without `partition` are accepted when the
  remaining witnesses and overlap records are consistent.
- `Ledger.__eq__` compares complete persisted state, including identities,
  witnesses, spans, partition and declarations. Compare `to_json()` strings
  for byte-level identity, as the `same text` check above does.

The Rust `LossLedger` has no reader for either form. Persistence is
implemented in the Python bindings only.

## Live capture report

`event-vision-sdk capture --secs N --out FILE` and live `event-vision-sdk bench --secs N`
print a report of `key=value` lines when the session ends. When `--out` is
present, `capture` also tries to write the same lines to `FILE.ledger.txt`,
beside the RAW file. It tries on every ending of the command once the
arguments parsed, including a failure before streaming starts: then the
sidecar holds `session_started=false`, a ledger with one `Capture /
SourceError` record, `ledger_clean=false` and `clean_except_declared=false`.
When the command fails, the sidecar ends with a `capture_error=` line that
repeats the error. If the sidecar itself cannot be written, the command fails
with `writing ledger FILE.ledger.txt: ...`, joined to the capture's own error
when there was one. An archive-only capture (`--archive` without `--out`)
writes no sidecar. If a session started but final source accounting is
unavailable, the sidecar retains an incomplete report: `session_started=true`,
`report_incomplete=true`, `source_accounting="unavailable"`, `frames=null`
and `source_events=null`. It keeps the observed session health and CLI
progress, with both cleanliness verdicts false. Packet counts do not establish
sensor-frame or source-event totals. Parse the `ledger=` line as JSON, and
treat the other lines as `key=value` text.

The complete report's lines, in order (from `crates/unievent-cli/src/live.rs`). String values
are JSON-escaped and quoted; numeric values are unquoted. Lines that carry
several fields sometimes use a `scope="..."` prefix:

| First key | What the line holds |
|---|---|
| `session_started` | `true`, followed by `report_incomplete=false` and `source_accounting="available"` |
| `api="unievent_session"` | `mode` (capture or bench), `events`, `wall_s`, `ev_per_s`, `cpu_pct`, `sensor_s`, `ev_per_sensor_s` |
| `open_s` | Open time, streaming time, CPU and host load while streaming. Present once a frame arrived |
| `frames` | Frames, rate, frame period, first sequence number, buffers, buffer size, heap and device (JSON-escaped strings) |
| `scope="decoder"` | The decoder's counters: `words_before_base`, `events_before_base`, `reserved_words`, `out_of_range_words`, `out_of_range_events`, `time_high_discrepancies`, `time_loops`, `time_high_jumps`, `time_high_jump_us`, `marker_mid_frame` |
| `scope="injected_drop"` | Only with `--inject-drop`: `frames`, `bytes`, `events` dropped on purpose |
| `out` | Only with `--out`: the file, payload bytes written, write error |
| `frame_gap_frames` | Frame gaps confirmed by host time, holes seen only in sensor time, timestamp jitter |
| `scope="session"` | `tail`, `stored`, `lane_lost`, `lane_uncertain_after`, `lane_ended`, `source_lost`, and the I2C state |
| `scope="cli"` | `received_records`, `received_data_records`, `received_payload_bytes`, `admitted_records`: observed CLI delivery and session admission, separate from sensor-frame counts |
| `scope="withheld_bytes"` | `announced_on_stream` (bytes the backend withheld), `verified_empty_bytes`, `unproven_withheld_bytes`, `marker_unresolved_bytes_in_ledger`, `marker_unresolved_frames` |
| `csi2` | The receiver counters as a JSON-escaped string, or why they were not read |
| `archive` | Only with `--archive`: the archive file and its error (or `null`) |
| `ledger` | The summary JSON above |
| `ledger_clean` | `true` only when the ledger is clean and the strict `clean()` check passes (SourceEnded, zero loss, Complete tail) |
| `clean_except_declared` | `true` when the declared-boundary check passes (see below) |
| `bounded_uncertainty` | Only when `clean_except_declared` is true and `ledger_clean` is false: `stopping_word`, `max_bytes` (the total measured stopping-suffix bound), `frames`, `bytes`, `verified_empty_bytes`, `unproven_withheld_bytes`, `declared_startup_boundary` |

The command exits 0 when `clean_except_declared` is true. This check accepts
a capture where the only uncertainty comes from declared boundaries: bytes
withheld past each frame's stopping word, and an optional declared startup
gap. It requires `SourceEnded`, zero lane and source loss, no anomalies, no
restarts, agreement between announced withheld bytes, the backend's measured
stopping-suffix bound and `verified_empty_bytes`, zero
`unproven_withheld_bytes`, and `is_clean_except_declared()` on the ledger.

On a GenX320 with host clearing, the backend withholds, for each frame with
its end-of-frame marker, the bytes from the word that stopped publication
(that word included) to the last non-zero byte of the buffer, rounded up to a
whole 8-byte word. A frame without a marker, or one dropped or flagged with an
error, withholds every byte written. Nothing caps this at the 8-byte stopping
word. The sum is `announced_on_stream`, and End is `Uncertain` from 0 to that
many bytes, so `ledger_clean` is `false`. `clean_except_declared` is `true`
only when announced withheld bytes equal the backend's measured stopping-suffix
bound and `verified_empty_bytes`, `unproven_withheld_bytes` is zero, and every
other completion check passes; then the capture exits 0. [Completion](../../concepts/completion.md) explains the
labels.

This page shows no live output: the examples in this book never take the
camera.

## Latency reports

`event-vision-sdk latency` measures light-to-user-code latency of the Pi's ACT LED
through the production capture path. `calibrate` and `run` need access to
the LED, I2C, video device and heap. [CLI](../cli.md) lists their options.

| File | Written by | Content |
|---|---|---|
| `mask.txt` | `calibrate` | A `#` comment line, then one `x,y` line per LED pixel |
| `cal.json` | `calibrate` (also printed) | `"calibrate":true`, the run head (below), switches, LED write failures, `write1_pol`, mask size and bounding box, response and idle rates, `led_in_view` with its rule |
| `summary.json` | `run` (also printed) | `"calibrate":false`, the run head, mode, detection window, slots, the evaluation `result`, the gate `rules` and `pass` |
| `slots.csv` | `run` | One row per slot: `i,kind,value,pol,t_write_start_ns,t_write_return_ns,write_err,valid,why,offset_hi_us,write_sensor_us,bg,detect_ns,latency_us,det_frame_start_ns,det_frame,first_sensor_t,detect_sensor_t,counted,pre_write_excluded,detect_ns_nocausal` |
| `frames.csv` | `run` | One row per frame: `i,frame_start_ns,dq_ns,done_ns,seq,events,tmin,tmax,bad` |

The run head in both JSON files starts with `"tree":"event-vision-sdk latency"` and
carries the window registers, the frame count, the CSI-2 counters, the
`ledger` summary and `ledger_clean`. `bad` in `frames.csv` is a bit set:
1 error flag, 2 length mismatch, 4 no end marker, 8 decoder anomaly,
16 sequence step, 32 host-time gap, 64 sensor-time hole. `run` exits 3 when
a gate rule fails.

`audit-buffers` needs no camera. It reads a `buffers.csv` whose first four
columns are `k,frame_start_ns,dq_ns,seq`, and looks for frames lost
without a sequence gap: stretches where frame starts pull ahead of the
sequence numbers for good. `audit_buffers_csv.py` writes a clean file and
one with a hidden frame.

Source: `docs/examples/py/audit_buffers_csv.py`

```python
{{#include ../../../examples/py/audit_buffers_csv.py}}
```

```bash
python docs/examples/py/audit_buffers_csv.py scratch
event-vision-sdk latency audit-buffers scratch/clean.csv; echo "exit $?"
event-vision-sdk latency audit-buffers scratch/hidden.csv; echo "exit $?"
```

**Output:**

```text
wrote scratch/clean.csv
wrote scratch/hidden.csv
{"buffers":40,"period_us":4000.0,"long_single_steps":0,"stretches":0,"frames_hidden":0,"trials_invalidated":[],"stretch_list":[],"stretch_columns":"first index, last index, trial k first, trial k last, frame-start span us, frames hidden","verdict":"clean"}
exit 0
{"buffers":40,"period_us":4000.0,"long_single_steps":1,"stretches":1,"frames_hidden":1,"trials_invalidated":[1, 2],"stretch_list":[[16,23,1,2,36000,1]],"stretch_columns":"first index, last index, trial k first, trial k last, frame-start span us, frames hidden","verdict":"FAIL: frames lost with no sequence gap; these trials are invalid and the run fails the ledger rule"}
exit 3
```

One frame is hidden in a stretch from buffer 16 to buffer 23, and it
invalidates trials 1 and 2 (the `k` values in that range). `stretch_columns`
names the six numbers of each `stretch_list` entry; the list keeps at most 40
stretches.

## Configuration records

A profile is TOML that `unievent-profile` resolves against a device table.
`Resolved::to_toml()` writes its canonical text: `schema_version`, `name`,
`[device]`, every setting with its value, then `[provenance]` with the
defaults version, the SHA-256 hash of the values and the origin of each
setting (`"profile"`, `"preset"` or `"default"`). `Session::to_toml()`
appends an `[effective]` table: the keys left `unconfirmed`, the keys whose
observation `disagree`s with the request, and `[effective.values]`, each
observed value under its full key. The
[Rust API](../rust-api.md#unievent-profile) page shows a canonical text,
and [Configuration](../configuration.md) specifies every setting.

## See also

- [Loss ledger](../../concepts/loss-ledger.md): what the counts mean.
- [Written file formats](../written-formats.md): every file the SDK writes.
- [Python API](../python-api.md): `Ledger` and its methods.
