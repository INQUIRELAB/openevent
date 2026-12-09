# Studio API

Studio's pages talk to the server through one WebSocket and a set of HTTP
routes. This page lists all of them, as built in the Studio crate
(`apps/studio`). Every entry names the source line it was read
from. Paths like `src/main.rs:203` are inside that crate. How to start and
use Studio is on the [Studio guide](../guides/studio.md).

Studio has no sign-in unless it was started with `--access-key-file`. Without
a key file, every route and command is open to anyone who can reach the port,
except a request from a web page of another site (its `Origin` is not the host
it was sent to) and a request to a `Host` Studio does not serve; both get 403.
With a key file, every route needs the key (cookie, `X-Studio-Key` header or
bearer token) and a missing key gets 401. The
[Studio guide](../guides/studio.md#who-may-connect) describes both checks.

## Conventions

- **Base address:** `http://<host>:<port>`, port 8070 by default.
- **Times** are in microseconds (`_us`) of sensor time unless a name says
  otherwise. `mono_us` is microseconds since Studio started. `utc` fields are
  ISO 8601 text.
- **Ids:** a recording is `c_<UTC stamp>_<16 hex digits>`, a snapshot
  `s_<UTC stamp>_<16 hex digits>`, for example
  `s_20261021T163707Z_0000000000000001` (`src/engine.rs:768`). A RAW file
  in the library is `f_` and 16 hex digits, a hash of its path
  (`src/clips.rs:261`).
- **Settings** set by a command persist in `<data>/studio.json`
  (`src/state.rs:543`). A thread of its own writes the file (a temporary
  file, then a rename), so a command never waits for the disk and its reply
  does not say whether the file was written; saves made while the thread is
  busy are merged, and the file ends with the newest settings. A write that
  fails is reported as an `error` event with the code `settings_save`
  (and `settings_saved` once a later write works), and in the journal. Studio
  writes what is still queued before it exits. Saved ring limits and `stc_ms` are
  clamped to their endpoints at the next start; render and Views settings
  fall back to their defaults when validation fails (`src/state.rs:383`).

## Errors and the busy reply

A refused command or request answers with this body (`src/main.rs:375`,
`:394`):

```json
{"ok": false, "error": {"code": "bad_request", "message": "Learn noise needs the live camera."}}
```

`code` is one of three values:

| `code` | When |
|---|---|
| `busy` | "Studio is busy. Try again in a moment.", "The sensor is busy. Try again in a moment.", "The player is busy. This change was not accepted; try again in a moment.", or "The sensor has not answered yet. Studio goes on applying the change." An admitted change may still land |
| `unsupported_kind` | A RAW file was passed to verify or another operation that requires an archive |
| `bad_request` | Every other refusal. The message says why in a full sentence |

HTTP status codes:

| Status | Meaning |
|---|---|
| 200 | Done. Commands answer `{"ok": true, "result": ...}` |
| 204 | Deleted, no body |
| 401 | The access key is required and the request has none, or a wrong one. Plain text, not the envelope above |
| 403 | The request names a host Studio does not serve, or comes from a page of another site. Plain text, not the envelope above |
| 404 | No such item (snapshot, recording, part or thumbnail) |
| 408 | An upload stopped sending for 30 seconds |
| 503 | Studio already has its maximum number of connections open (`--max-connections`, default 64); the connection is closed after this plain-text answer |
| 409 | Busy, or a conflict such as a name already in the library. Read `code` to tell them apart |
| 415, 400 | `POST /api/v1/cmd` without a JSON content type, or with a body that is not JSON. These come from the HTTP framework as plain text, not in the envelope above |
| 422 | A refused command or an invalid upload |

Two load-related refusals answer `busy` (HTTP 409) instead of `bad_request`:

- A full player queue answers "The player is busy. This change was not
  accepted; try again in a moment." and sends a `player_busy` event
  (`src/main.rs:106`, `:118`).
- A sensor command whose answer takes more than 6 seconds answers "The
  sensor has not answered yet. Studio goes on applying the change." The
  admitted change may still land (`src/sensor.rs:591`).

### Admission

Studio refuses work at once instead of queueing it without a bound:

| Limit | Shared by | Source |
|---|---|---|
| 1 heavy task at a time, server-wide | Opening a file or recording in the player, `snapshot`, `clip.verify`, `storage.calibrate`, snapshot uploads, import checks, indexing new files in the library, finishing a recording | `src/state.rs:402`, `src/main.rs:412` |
| 8 small reads at a time, 10 s each | Clip list, clip metadata, thumbnail, start of a download, snapshot list and files | `src/state.rs:414`, `src/main.rs:402` |
| 2 snapshot uploads, 1 import | The upload routes | `src/state.rs:409` |
| 8 sensor commands waiting, or one running over 10 s | Every `sensor.*` command and Mute, Learn noise, Undo, Forget | `src/sensor.rs:499`, `:566` |

So a `snapshot` can be busy while Studio indexes a file that was just added.

## HTTP routes

| Method and path | Answer | Source |
|---|---|---|
| `GET /`, `GET /index.html` | The calm page, or the `--web` file | `src/main.rs:203`, `:336` |
| `GET /classic`, `GET /classic/` | The classic page | `src/main.rs:205`, `:344` |
| `GET /basic` | A bare live view | `src/main.rs:207` |
| `GET /healthz` | `ok`, as text | `src/main.rs:208` |
| `GET /ws/v1` | The WebSocket (below) | `src/main.rs:209`, `:1098` |
| `GET /api/v1/state` | The `hello` object (below) | `src/main.rs:210`, `:357` |
| `POST /api/v1/cmd` | Runs one command (below) | `src/main.rs:211`, `:379` |
| `GET /api/v1/snapshots` | A page of snapshots | `src/main.rs:212`, `:793` |
| `POST /api/v1/snapshots` | Stores a PNG the browser drew | `src/main.rs:212`, `:810` |
| `GET /api/v1/snapshots/{name}` | One snapshot's sidecar, PNG or JSON file | `src/main.rs:213`, `:838` |
| `DELETE /api/v1/snapshots/{name}` | Deletes a snapshot | `src/main.rs:213`, `:856` |
| `GET /api/v1/clips` | Every recording and RAW file | `src/main.rs:214`, `:867` |
| `GET /api/v1/clips/{id}` | One item's metadata | `src/main.rs:215`, `:875` |
| `DELETE /api/v1/clips/{id}` | Deletes a recording | `src/main.rs:215`, `:884` |
| `GET /api/v1/clips/{id}/thumb.png` | The thumbnail | `src/main.rs:216`, `:892` |
| `GET /api/v1/clips/{id}/download` | An archive part, the metadata, or the RAW file | `src/main.rs:217`, `:911` |
| `GET /api/v1/clips/{id}/verify` | Reads a recording back and compares it | `src/main.rs:218`, `:969` |
| `POST /api/v1/imports?name=X.raw` | Adds a RAW file to the library | `src/main.rs:219`, `:1007` |
| `GET /api/v1/storage` | Disk numbers | `src/main.rs:220`, `:1082` |
| `GET /api/v1/sensor` | The sensor state | `src/main.rs:221`, `:1087` |

Any other path answers 404 with an empty body.

### `POST /api/v1/cmd`

The body is `{"op": "<command>", "args": {...}}`; `args` may be left out.
The answer is `{"ok": true, "result": ...}`, or the error envelope with
status 409 (busy) or 422 (`src/main.rs:379`). HTTP commands run directly:
they do not go through the WebSocket lanes, and `views.subscribe` does not
exist over HTTP ("unknown command views.subscribe").

### Snapshots

- `GET /api/v1/snapshots?limit=N&before=ID` gives
  `{"snapshots": [...], "next": ID or null}`, newest first. `limit` is 1 to
  500, 200 by default. Pass `next` as `before` for the next page
  (`src/snap.rs:429`). Each item is the sidecar plus `png_bytes`. A limit that
  is not a number answers 422 "Invalid snapshot limit."; a bad cursor 422
  "Invalid snapshot cursor.".
- `GET /api/v1/snapshots/{name}`: with a bare id, the sidecar as JSON. With
  `<id>.png` or `<id>.json`, that file, cached as immutable. Add `?download`
  for an attachment header (`src/main.rs:838`).
- `POST /api/v1/snapshots`: the body is a PNG of at most 16 MiB, and the
  header `X-Studio-Meta` may carry JSON fields for the sidecar. The whole
  body must arrive within 30 seconds (`src/main.rs:810`). The answer is
  `{"ok": true, "result": <sidecar>}`.
- `DELETE /api/v1/snapshots/{name}` takes the id with or without `.png` or
  `.json`. It answers 204, or 404 when neither file existed. It is not
  admitted, so it is never busy (`src/main.rs:856`).

A sidecar holds `schema` (1), `id`, `n`, `name`, `time_utc`, `kind`
(`manual` or `motion`), `sensor_t_us`, `seq`, `paused`, `drawn_from`
(`live`, `ring`, `clip` or `file`), `source`, `render` (picture settings,
the theme and scale; `display_hz` is omitted), `events_in_frame`,
`rate_ev_s`, `on_ev_s`, `off_ev_s`, `size` in pixels, `file`, `clip_id`
and `orient` (stored separately from `render`)
(`src/snap.rs:292`). A sheet upload's sidecar holds `views_<stamp>` as name
and the fields the page sent.

### Recordings and files

- `GET /api/v1/clips` gives `{"clips": [...], "lists_rev": N}`
  (`src/clips.rs:412`). Recordings being written come first, then saved
  recordings newest first, then RAW files. `lists_rev` rises whenever a list
  changes; the meters carry it too.
- A RAW file new to the library is listed with `"status": "indexing"` and
  null numbers until Studio has read it.
- `GET /api/v1/clips/{id}`: a saved recording's metadata, or a RAW file's
  entry. A recording still being written answers 404.
- `DELETE /api/v1/clips/{id}` deletes the archive parts, thumbnail and
  metadata, and a motion recording's snapshot (`src/clips.rs:579`). It
  answers 204. A missing item answers 404. An existing RAW file or a
  recording still being written answers 409. Other failures answer 500. All
  error codes are `bad_request` (`src/main.rs:912`).
- `GET /api/v1/clips/{id}/download`: `?part=N` (default 1) streams archive
  part N as `<name>.pNNN.mcap`; `?part=meta` gives the metadata as
  `<name>.json`. For a RAW file it streams the whole file under its own name
  (`src/main.rs:911`).
- `GET /api/v1/clips/{id}/verify` reads every archive part back and compares
  its packets, events, bytes and hash with the stored ledger. The answer is
  `{"id", "match", "read_back", "stored", "parts", "seconds"}`
  (`src/clips.rs:1163`). With `?independent=1` it compares the archive with
  the session's ledger lane, packet by packet, instead
  (`src/clips.rs:1191`). The lane holds the newest 120,000 packets of the
  running session only (`src/state.rs:320`). For a RAW file, verify answers
  422 with code `unsupported_kind` and the message "RAW files cannot be
  verified: this file kind has no recorded clip ledger to compare."

The metadata of a saved recording (`src/clips.rs:1103`):

| Field | Meaning |
|---|---|
| `schema`, `id`, `name`, `kind` | 1; the id; `rec_<stamp>`, `last<N>_<stamp>` or `motion_<stamp>`; `manual`, `last` or `motion` |
| `status`, `end` | `complete`, `recovered` or `recovered-incomplete`; `stopped`, `camera_lost` or `rolled_over` (a manual recording that reached 256 parts went on in the clip named by `chain.next_clip`) |
| `chain` | `{index, prev_clip, next_clip}` of a clip that is part of a rolled-over recording; absent otherwise |
| `format` | `archive` |
| `created_utc`, `wall_ms` | When it started |
| `camera_gen`, `first_seq`, `last_seq` | The camera start and the packet sequence numbers it holds |
| `parts` | Per part: `n`, `file`, `t0_us`, `t1_us`, `wire_bytes`, `packets`, `bytes` |
| `t0_us`, `t1_us`, `dur_us`, `events`, `on_events` | Its time span and event counts |
| `peak_ev_s`, `peak_at_us` | The busiest 100 ms |
| `bytes`, `bytes_per_event`, `geometry` | Disk size; `[320, 320]` |
| `ledger` | `packets`, `wire_bytes`, `hash`, `events`, `lost_frames`, the loss counters, `state` (`clean` or `lossy`) and `summary` |
| `sensor`, `sensor_changes` | The sensor state at the first packet (mask with every muted pixel, anti-flicker, picture noise choice) and each change during the recording, including unconfirmed states such as `not_responding`. `mask_state` and `mask_confirmed` distinguish confirmation |
| `rate` | `bin_us` (100,000) and `ev_s`, the rate graph |
| `trigger`, `snap_id` | For motion recordings |
| `record` | `zstd_level` (3), `part_wire_max_bytes`, `seconds_to_write` |

A RAW file's entry has `kind: "file"`, `format: "raw"`, `path`, its own
`geometry`, and a `ledger` whose summary only reports holes in sensor time
(`src/clips.rs:515`).

### Imports

`POST /api/v1/imports?name=X.raw` with the file as the body
(`src/main.rs:1007`):

| Answer | When |
|---|---|
| 200 `{"ok": true, "bytes": N, "clip": <entry>}` | Stored in `<data>/imports/` and listed |
| 409 "A file with this name is already in the library." | The name is taken |
| 409 busy | Another import runs, or heavy work is busy |
| 422 "The file needs a name that does not start with a dot." | After sanitization (non-alphanumeric characters other than `.`, `_` and `-` are removed), the name is empty or starts with `.` |
| 422 "The file is too large for the free space." | Over 8 GiB, or less than 5 GiB would stay free |
| 422 "This file cannot be read as an event recording." | No SDK reader opens it: the format is found from the content first and the name second, as `event_vision_sdk.open` finds it. Nothing is kept |
| 408 "The import upload timed out." | No data for 30 seconds |

### Storage and sensor

`GET /api/v1/storage` answers `free_bytes`, `total_bytes`, `clips_bytes`,
`floor_bytes`, `cap_bytes`, `write` (the measured disk speed, or null),
`bytes_per_event`, `lossless_ev_s` and `building` (`src/clips.rs:1243`).
On systems other than Linux, `free_bytes`, `total_bytes`, `floor_bytes` and
`cap_bytes` are null. `clips_bytes` remains a computed filesystem total.

`GET /api/v1/sensor` answers the sensor state: `stc`, `stc_ms`, `status`
(`idle`, `pending`, `applied`, `failed`, `unsupported` or `not_responding`),
`message`, `effective`, `subdev`, `controls` (each with its name, range,
default and value), `wanted` and `owners_retired` (sensor threads given up
on since Studio started; `src/sensor.rs:35`). In live mode, when the
camera start found no driver controls, this request first asks the sensor
again and waits up to 6 seconds (`src/main.rs:1087`).

## The WebSocket

Connect to `ws://<host>:<port>/ws/v1`. Messages from the browser are text
JSON of at most 16 KiB (`src/main.rs:1099`). Studio ignores binary
messages, text that is not JSON, and unknown `t` values
(`src/main.rs:1221`). Studio closes a session that sends no message for
`--ws-idle-secs` seconds (600 by default); any message, a ping included,
keeps it open. A script that only listens should send a ping now and then.

### Messages to Studio

| Message | Effect | Source |
|---|---|---|
| `{"t": "cmd", "id": ID, "op": "...", "args": {...}}` | Runs a command. The answer is a `reply` with the same `id` | `src/main.rs:1234` |
| `{"t": "ping", "id": ID, "c_us": N}` | Answered at once with `{"t": "pong", "id", "c_us", "s_mono_us"}` | `src/main.rs:1228` |
| `{"t": "ack", "seq": N}` | Acknowledges every display frame up to `seq` | `src/main.rs:1224` |
| `{"t": "caps", "deflate": true}` | Asks for compressed frames | `src/main.rs:1229` |

### Messages from Studio

| `t` | When | Content |
|---|---|---|
| `hello` | First, once | The full state (below) |
| `meters` | 10 times a second | Live numbers (below), `src/main.rs:324` |
| `reply` | After each command | `{"id", "ok": true, "result"}` or `{"id", "ok": false, "error"}` |
| `pong` | After each ping | As above |
| `event` | A one-off notice | `{"level", "code", "message", "utc"}`, sometimes `ref.clip` (`src/state.rs:530`) |
| `tiles_info` | Before a tiles bundle | `{"seq", "info"}`, the tiles' legends |
| binary | Display frames and tiles bundles | Below |

`hello` (the same object as `GET /api/v1/state`, `src/main.rs:357`) holds:
`t`, `proto` (1), `server` (`studio`), `build` (the crate version),
`mono_us`, `utc`, `live`, `source`, `render`, `views`, `sensor`, `trigger`
(its settings), `transport`, `noise`, `sensor_rev`, `ring` (`max_mb`,
`seconds`), `history` (the last 60 s of rates in 100 ms steps),
`event_notifications_dropped` (starts at 0; see below) and `meters`
(the newest meters message).

`meters` holds: `t`, `mono_us`, `utc`, `live`, `source`, `stats` (live
rates and counts), `transport`, `fps`, `rec` (recordings being written),
`building`, `trigger` (state, rates, last fire), `storage`, `ring` (bytes,
span, evictions), `ledger` (loss counters, `state`, `summary`,
`display_line`, `replay_line`), `lists_rev`, `views_clients`, `noise`,
`sensor_rev` and `process` (CPU and memory of Studio).

Fields worth knowing:

- `source.state` is `starting`, `streaming`, `camera_missing`, `camera_lost`,
  `playing` or `error` (`src/state.rs:25`).
- `transport.mode` is `live`, `ring` (paused or replaying the replay
  buffer), `file` (a RAW file, including the file Studio was started with)
  or `clip` (an archive recording) (`src/player.rs:1079`).
- `transport.gen` changes with every new source. Its low byte is header byte
  37 of every frame, so a frame of an old source can be dropped
  (`src/state.rs:477`).
- `sensor_rev` changes when the sensor state changes. Fetch
  `GET /api/v1/sensor` again when it does (`src/main.rs:350`).
- `noise.sensor.state` is the stuck-pixel mask on the sensor: `none` (a
  file), `waiting`, `writing`, `applied`, `cleared`, `not_responding` or
  `failed` (`src/noise.rs:511`). Only `applied` and `cleared` are confirmed
  by the sensor.

Event codes:

| Code | Level | Source |
|---|---|---|
| `record_start` | info | `src/main.rs:569` |
| `clip_saved` | info | `src/clips.rs:1136` |
| `record_cancelled` | warn | `src/clips.rs:1044` |
| `clip_meta` | error | `src/clips.rs:1126` |
| `rotation` | info | `src/clips.rs:1153` |
| `motion_start`, `motion_end` | info | `src/trigger.rs:400`, `:290` |
| `motion_skipped` | warn | `src/trigger.rs:406` |
| `noise_learned` | info | `src/noise.rs:765` |
| `back_to_live` | info | `src/player.rs:909`, `:944` |
| `replay_expired` | warn | `src/player.rs:916` |
| `part_unreadable` | warn | `src/player.rs:987` |
| `file_error` | error | `src/player.rs:825` |
| `player_busy`, `player_down` | error | `src/main.rs:114` |

### Lanes

Each connection runs its commands in three lanes (`src/main.rs:1132`,
`:1150`):

| Lane | Commands | Order |
|---|---|---|
| view and player | every command not listed below | One at a time, in order. Up to 16 wait |
| sensor and noise | `sensor.*`, `noise.*` | One at a time, in order. Up to 16 wait |
| disk | `clip.verify`, `clip.delete`, `snapshot`, `storage.calibrate` | Up to 2 at once, each on its own |

A command for a full lane, or a third disk command, is answered at once with
the busy reply (`src/main.rs:1252`, `:1265`). A slow lane never delays
another lane, a ping or an acknowledgement. Replies from different lanes can
therefore arrive in a different order than the commands were sent; match
them by `id`. `views.subscribe` is answered by the connection itself, in no
lane (`src/main.rs:1238`).

The writer sends replies, pongs and busy answers before any picture, and
keeps only the newest frame and meters while the socket is slow
(`src/main.rs:1294`). A write that takes more than 5 seconds ends the
connection (`src/main.rs:1126`). So does a full queue of 256 waiting replies
at the moment the connection itself must answer a ping or a busy reply
(`src/main.rs:1138`, `:1275`). Events are sent through a queue of 64 per
server; a connection that falls behind it skips the events it missed
(`src/state.rs:353`, `src/main.rs:1322`). When a connection falls behind,
Studio sends a warning event with code `slow_connection` and the cumulative
`event_notifications_dropped` count for that connection
(`src/main.rs:1354`). The meters carry the connection's running total.

### Binary messages

Every binary message starts with a 40-byte header, little-endian
(`src/engine.rs:236`):

| Offset | Type | Field |
|---|---|---|
| 0 | u8 | kind: 1 display frame, 3 tiles bundle |
| 1 | u8 | view: 0 main, 2 tiles |
| 2 | u8 | display frame: picture mode. Tiles bundle: number of tiles |
| 3 | u8 | encoding: 0 raw, 1 raw deflate (bundle: 0, each tile has its own) |
| 4 | u32 | frame sequence number |
| 8 | i64 | sensor time of the picture, µs |
| 16 | u64 | live: when the data arrived, Studio clock µs. Otherwise 0 |
| 24 | u64 | when Studio sent it, Studio clock µs |
| 32 | u16 | width (0 in a bundle) |
| 34 | u16 | height (0 in a bundle) |
| 36 | u8 | flags |
| 37 | u8 | low byte of `transport.gen` |
| 38 | u8 | pool: the spatial downsampling factor of the voxel plane. For voxel frames with a 320×320 accumulator and 160-pixel voxel resolution, this is 2 |
| 39 | u8 | tile, 0 |

A display frame's body is one byte per pixel, `width × height` bytes, row by
row. The page colours them through its colour table. Picture modes
(`src/engine.rs:36`): 0 polarity, 1 time surface, 2 event count, 4 motion,
5 rhythm, 6 space-time, 7 voxel slices. 3 is not used.

Flags:

| Bit | Meaning | Source |
|---|---|---|
| 4 | Paused | `src/player.rs:526` |
| 8 | A jump: a seek, a new source, a loop restart or a new noise choice | `src/player.rs:991` |
| 16 | Fast playback drew less history (150 ms) | `src/player.rs:640` |
| 32 | The picture's history was cut at the 2 M-event bound | `src/player.rs:485` |
| 64 | A live frame whose step was not one display period | `src/player.rs:490` |

A tiles bundle's header is followed, per tile, by `tile u8, mode u8, enc u8,
pool u8, width u16, height u16, length u32` and `length` bytes of plane
(`src/engine.rs:264`). Bundles come only while the connection subscribed
with `views.subscribe`.

Frames go out with at most 3 unacknowledged. Studio sends the newest frame
only, never a backlog. When no `ack` came for 2 seconds, it resets the count
(`src/main.rs:1336`, `:1341`). Compressed frames come only after
`{"t": "caps", "deflate": true}`, and only when compression saves at least
10 % (`src/engine.rs:205`).

## Commands

Commands run through the WebSocket (`cmd`) or `POST /api/v1/cmd`, except
`views.subscribe` which is WebSocket only (HTTP answers "unknown command
views.subscribe"). All others are in `run_cmd` (`src/main.rs:440`). "Live
only" commands answer an error in file mode.

### Picture and Views (view lane)

| `op` | `args` | `result` | Source |
|---|---|---|---|
| `render.set` | Any of: `mode` (`polarity`, `time_surface`, `count`, `motion`, `rhythm`, `spacetime`, `voxel`), `polarity` (`both`, `on`, `off`), `window_us` 1,000 to 1,000,000, `decay_tau_us` 1,000 to 1,000,000, `count_max` 1 to 255, `motion_events` 500 to 200,000, `rhythm_window_us` 250,000 to 4,000,000, `spacetime_depth_us` 20,000 to 2,000,000, `voxel_window_us` 4,000 to 1,000,000, `display_hz` 5 to 60, `afterglow` true or false, `orient` `{fx: ±1, fy: ±1, rot: 0 to 3}` | Every picture setting | `src/main.rs:451`, `src/engine.rs:133` |
| `views.set` | Any of: `motion_events` 2,000 to 100,000, `decay_tau_us` 5,000 to 1,000,000, `count_window_us` 5,000 to 500,000, `rhythm_window_us` 500,000 to 4,000,000, `spacetime_depth_us` 50,000 to 2,000,000, `voxel_window_us` 8,000 to 400,000, `split_window_us` 5,000 to 200,000 | Every Views setting | `src/main.rs:460`, `src/views.rs:38` |
| `views.subscribe` | `on` true or false, `px` 40 to 640 (tile size in device pixels) | `{"on"}`. WebSocket only | `src/main.rs:1238` |

Invalid numeric ranges are rejected. A non-boolean `afterglow` is ignored,
and non-integer orientation components fall back to their existing values.
Unknown fields are ignored. `display_hz` is raised to
the next of 5, 10, 15, 20, 30 or 60, so 25 becomes 30
(`src/engine.rs:154`).

### Live, replay and player (view lane)

| `op` | `args` | `result` | Source |
|---|---|---|---|
| `live.pause` | none | `{"paused": true}`. Live: pauses inside the replay buffer, also when a recording is open in the player, which it leaves. File: pauses | `src/main.rs:469` |
| `live.play` | none | `{"paused": false}`. Plays a paused replay or file. Does nothing at live, and nothing for a recording open in live mode (use `player.play`) | `src/main.rs:477` |
| `live.back` | none | `{"live": ...}`. Live: back to the live picture. File: does nothing | `src/main.rs:483` |
| `live.replay` | `behind_ms` 0 to 600,000 (default 10,000), `speed` 0.001 to 100 (default 1), `play` (default true) | `{}`. Live only | `src/main.rs:489` |
| `player.open` | `id` of a recording or a RAW file | `{"id", "name"}` | `src/main.rs:498` |
| `player.close` | none | `{}`. Live: back to live. File mode: back to the file Studio was started with | `src/main.rs:514` |
| `player.play`, `player.pause` | none | `{}` | `src/main.rs:521`, `:525` |
| `player.seek` | `t_us` | `{}`. Clamped to the source's span | `src/main.rs:529` |
| `player.step` | `n` −1,000 to 1,000 (default 1) | `{}`. Moves `n` render windows and pauses. At live it first pauses in the replay buffer | `src/main.rs:533`, `src/player.rs:854` |
| `player.speed` | `x` 0.001 to 100 | `{"x"}`. At live, a speed of 1 or less replays from the newest data; above 1 is refused | `src/main.rs:541` |
| `player.loop` | `on` (default true), `a_us` and `b_us` with `b_us` after `a_us`, or neither to clear | `{}` | `src/main.rs:556` |

`behind_ms`, `speed` and `n` are clamped to their ranges, not refused.
A queued `player.seek` or `player.speed` replaces the nearest older one of
the same kind that is not separated by an intervening command of another kind
(`src/player.rs:781`).

### Recording (view lane, live only)

| `op` | `args` | `result` | Source |
|---|---|---|---|
| `record.start` | none | `{"clip_id"}`. Starts at the live display timestamp, which advances even during replay | `src/main.rs:577` |
| `record.stop` | none | `{"clip_id"}` | `src/main.rs:572` |
| `clip.save_last` | `seconds` 1 to 60 (default 30, clamped) | `{"clip_id", "seconds"}`, the span it could cover | `src/main.rs:577` |
| `trigger.set` | Any of: `enabled`, `thr_kev_s` 1 to 20,000, `pre_s` 0 to 10, `post_s` 1 to 30, `cooldown_s` 0 to 120, `learn_s` 2 to 60, `area` `[x0, y0, x1, y1]` as fractions of the view, at least 0.02 wide and tall, or null for the whole view | The trigger settings | `src/main.rs:603`, `src/trigger.rs:155` |
| `trigger.relearn` | none | `{}`. Learns the background again | `src/main.rs:617` |
| `ring.set` | `max_mb` 16 to 1,024, `seconds` 5 to 60. Out-of-range, null and non-numeric values are refused; omitted fields keep their existing values | `{"max_mb", "seconds"}` | `src/main.rs:632` |

In file mode, `trigger.set` refuses only `"enabled": true`; other fields are
saved. `ring.set` is accepted in both modes.

Refusals you may meet: "This needs the live camera.", "The camera has not
started yet.", "A recording is already running.", "Studio is busy with
other recordings." (3 at once), "No recording is running.", "The replay
buffer is empty: no camera data yet.", and the disk floor: "The disk is full:
… GB free is below the … GB floor. Delete recordings first."
(`src/clips.rs:642`).

### Disk (disk lane)

| `op` | `args` | `result` | Source |
|---|---|---|---|
| `snapshot` | `seq` (the frame to save; default the newest), `theme` `{id, bg, on, off, heat: [...]}` as `#rrggbb` text, `scale` 1 to 8 (default 3) | The sidecar, plus `substituted`: true when frame `seq` was gone and the newest was used | `src/main.rs:596`, `src/snap.rs:258` |
| `clip.verify` | `id` | As `GET .../verify` | `src/main.rs:585` |
| `clip.delete` | `id` | `{}` | `src/main.rs:590` |
| `storage.calibrate` | none | `{"write_bytes_s", "probe_bytes", "measured_utc", "dir"}`. Writes and syncs 64 MiB | `src/main.rs:784`, `src/clips.rs:1226` |

The default snapshot theme is blue `#56B4E9` and orange `#E69F00` on
`#0A0B0C` (`src/snap.rs:61`).

### Sensor and noise (sensor lane)

| `op` | `args` | `result` | Source |
|---|---|---|---|
| `sensor.set` | Any of: `controls` `{name: number}` (driver controls by name, within their range), `stc` (`off`, `stc_cut_trail`, `stc_keep_trail`, `trail`), `stc_ms` 1 to 100, `afk` `{on, low_hz 50 to 520, high_hz 50 to 520, duty_pct 1 to 100, start 0 to 7, stop 0 to 7, band_stop}`. Live only | The sensor state, after the sensor answered (at most 6 s) | `src/main.rs:628` |
| `sensor.reset` | none | The sensor state, with every `bias_*` control at its default. Live only | `src/main.rs:764` |
| `sensor.refresh` | none | The sensor state, read again from the driver. Live only | `src/main.rs:775` |
| `noise.set` | `mode` `clean`, `max` or `all` | The noise state. Picture only | `src/main.rs:667` |
| `noise.mute` | `on` true or false | The noise state | `src/main.rs:677` |
| `noise.learn` | none | `{"seconds": 11}`, 1 s to settle and 10 s counted. Live and streaming only | `src/main.rs:697` |
| `noise.cancel` | none | The noise state. Never refused | `src/main.rs:717` |
| `noise.undo` | none | The noise state. Swaps the mask with the one before | `src/main.rs:736` |
| `noise.forget` | none | The noise state. Clears the mask; Undo brings it back | `src/main.rs:736` |

`noise.mute`, `noise.undo` and `noise.forget` are refused while Learn noise
runs. They return before the sensor is written; watch `noise.sensor.state`
in the meters for `applied` or `cleared`. In file mode, `noise.mute`,
`noise.undo` and `noise.forget` are refused with "The saved camera mask
cannot be changed in file mode. Open the live camera first."

The noise state (`src/noise.rs:530`) holds `mode`, `label`, `modes`,
`mute`, `mask` (`file`, `pixels`, `hash`, `info`, or null), `undo` (whether
Undo has a step), `learn` (`phase`, `progress`, `left_s`, `seconds`, or
null), `result` (the last Learn noise, Undo or Forget, in words), `sensor`
(the mask on the sensor, above), `afk`, `afk_state`, `view` (what the
picture's filter hides now), `learn_rate_ev_s` (50) and `learn_s` (10).

Any other `op` answers `"unknown command <op>"`.

## Example: talk to Studio from Python

`docs/examples/py/studio_api.py` uses only the Python standard library. It
calls the HTTP routes, opens the WebSocket, reads `hello` and the first
display frame header, and sends a ping and two commands.

```python
{{#include ../../examples/py/studio_api.py}}
```

Start Studio on a file as in the [guide example](../guides/studio.md#example-studio-on-a-file),
then run:

```bash
python3 docs/examples/py/studio_api.py
```

**Output** (Linux x86-64, file mode, `hand_wave2_6chunks.raw`):

```text
GET /healthz -> 200 ok
GET /api/v1/state -> 200 {'t': 'hello', 'proto': 1, 'server': 'studio', 'live': False} source: file playing transport: file
POST /api/v1/cmd render.set -> 200 ok {'mode': 'count', 'window_us': 20000}
POST /api/v1/cmd render.set -> 422 error {'code': 'bad_request', 'message': 'window_us must be between 1000 and 1000000'}
POST /api/v1/cmd noise.learn -> 422 error {'code': 'bad_request', 'message': 'Learn noise needs the live camera.'}
POST /api/v1/cmd no.such -> 422 error {'code': 'bad_request', 'message': 'unknown command no.such'}
upgrade -> HTTP/1.1 101 Switching Protocols
first message: hello proto 1 live False render.mode count
binary frame: kind 1 view 0 mode 2 enc 0 size 320 x 320 plane bytes 102400 flags 0 seq True
pong: {'id': 7, 'c_us': 123} s_mono_us present: True
reply 9 error {'code': 'bad_request', 'message': 'Sensor settings are not available for files.'}
reply 8 ok polarity
```

The `flags` field varies between runs. Flag 8 marks the first frame after a
jump: the source opening, a seek, a step backwards, a play from the end, a
loop or file-loop restart, or a new noise-filter choice or mask
(`src/player.rs:824-969`, set at `src/player.rs:1011`). Whether the script's
first frame is such a frame depends on timing, so it prints `flags 0` or
`flags 8`.

Reply 9 (sensor lane) came before reply 8 (view lane) although it was sent
after: the lanes run apart. The pong came before both. In another run the
two replies may come in the other order.

A command in file mode that needs the camera, sent with curl:

```bash
curl -s -w ' [%{http_code}]\n' -X POST -H 'Content-Type: application/json' \
  -d '{"op":"record.start"}' http://127.0.0.1:8070/api/v1/cmd
```

```text
{"error":{"code":"bad_request","message":"This needs the live camera."},"ok":false} [422]
```
