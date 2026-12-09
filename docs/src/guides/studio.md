# Studio

Studio is the event-vision-sdk viewer that runs in a web browser. One program,
`event-vision-sdk-studio`, reads events and serves the pages. It does one of two
things:

- **Live mode:** it streams a GenX320 camera on a Linux board (for example a
  Raspberry Pi 5) through the SDK's capture session.
- **File mode:** it plays any recording `openevent.open` opens (RAW EVT 2/2.1/3,
  DAT, AEDAT 2/3/4, HDF5, MCAP, ROS 1/2, NumPy, ATIS).

In the browser you watch the picture in several styles, hide noise, pause and
replay the last seconds, record lossless clips, and save snapshots. The
server provides the rates, losses and disk numbers; the browser counts its
own display frame rate. The page says so when the server cannot confirm a
state.

The [Studio API](../reference/studio-api.md) page lists every HTTP route and
WebSocket message, if you want to script Studio instead of clicking.

## What is real and what is still simulated

The pages grew out of a design mock-up. Studio makes most of it real. The
parts it does not do yet stay as they were and carry an orange **SIM** mark,
whose tooltip says why (`web/real.js:632`, `:633`, `:645`). In this build:

| Real | Still simulated (SIM) |
|---|---|
| The picture in all styles, the Views page, the replay buffer, pause, step, speed, loop | Comparing two pictures side by side |
| Record, Save last, motion recordings, the Recordings list, archive download and check | Exporting MP4, GIF, PNG sequence or RAW |
| Snapshots and Views sheets | Object speed on the meters |
| The noise menu, stuck pixels, Learn noise, Undo, Forget | The Storage and Disk space settings (fixed limits, see [Disk limits](#disk-limits)) |
| Sensor biases, data rate limit, the sensor noise filter (STC), light flicker filter | The neighbour filter rows in Settings |
| Loss counts and the disk meter | Any other setting marked "Not real yet" |

In file mode, settings that need the camera carry a **camera only** mark,
and Record and Save last are disabled (`web/real.js:641`).

## Starting Studio

Studio is the `event-vision-sdk-studio` workspace member in `apps/studio`. Its web
assets, file-mode fixtures and `pi/` scripts live with the crate. Build it
from the repository root:

```bash
cargo build --release -p event-vision-sdk-studio
```

The SDK requires Rust 1.91 or newer, so Studio inherits that requirement.
Then start it:

```bash
target/release/event-vision-sdk-studio                    # live camera
target/release/event-vision-sdk-studio recording.raw      # file mode
```

Open `http://<host>:8070/` in a browser. Options (`src/main.rs:57`, `:65`):

| Option | Default | Meaning |
|---|---|---|
| `FILE` | none | Play this file: any recording `event_vision_sdk.open` opens (RAW, DAT, AEDAT 2/3/4, HDF5, MCAP, ROS1/ROS2, NumPy, ATIS). RAW files stream from disk; other formats are read whole into memory, up to 67,108,864 events. Without it, Studio opens the live camera |
| `--format F`, `--stream NAME`, `--geometry WxH`, `--columns xytp`, `--chip C`, `--convention V`, `--time-unit U`, `--timestamp-unit U` | none | How to open `FILE`, the same as the `event_vision_sdk.open` arguments. Needed for headerless ATIS (`--format nmnist`) and plain NumPy arrays |
| `--probe` | off | Open `FILE` as file mode does, print its event count and the SHA-256 of its 16-byte records as JSON, and exit |
| `--port N` | `8070` | The port the pages and the API listen on |
| `--bind ADDR` | `127.0.0.1` | The address to listen on. The default is loopback; pass a wider address to allow remote access |
| `--data DIR` | `studio_data` | Where settings, clips, snapshots, imports and masks are kept. A relative path is taken from the folder you start Studio in |
| `--dev PATH` | `/dev/video0` | The camera's video device (live mode) |
| `--nbuf N` | `32` | Driver buffers for the camera (live mode) |
| `--web FILE` | none | Serve this HTML file at `/` instead of the built-in calm page. If it cannot be read, Studio serves the built-in page |
| `--access-key-file PATH` | none | Require the key stored in this file on every request and on the WebSocket. See [Who may connect](#who-may-connect) |
| `--allow-host NAME` | none | Accept this extra host name in the `Host` header, for example a name your router gives the Pi. Repeat the option for more names |
| `--max-connections N` | `64` | The most connections Studio keeps open at once, pages, WebSocket sessions and downloads together. A client that arrives past the limit gets "503 Studio has too many connections open." and the connection is closed. A slot returns when a connection closes |
| `--ws-idle-secs N` | `600` | Close a WebSocket session that has sent nothing for this many seconds. The pages send a small ping every 30 seconds, so an open page is never idle |

Three things may surprise you:

- **There is no sign-in unless you give Studio a key file.** Without
  `--access-key-file`, anyone who can reach the port can watch, record,
  change sensor settings and delete recordings. The default bind address is
  loopback (`127.0.0.1`), so only the local machine can connect. When Studio
  binds to a non-loopback address it prints a warning at startup. Whatever the
  bind address, a web page open in your own browser cannot drive Studio; see
  [Who may connect](#who-may-connect).
- **`-h` and `--help` exit with status 0.** A wrong option exits with
  status 2. `-V` and `--version` print `Studio <version>` and exit 0.
- **Live mode needs Linux.** On another system Studio still starts, but the
  source stays "camera missing" with the message "The live camera needs Linux
  (V4L2). Start Studio with a file name to play a recording."
  (`src/live.rs:651`). File mode works anywhere.

When Studio is ready it prints one line to standard error:

```text
Studio on http://127.0.0.1:8070/ (file apps/studio/tests/fixtures/hand_wave2_6chunks.raw)
```

### The journal

Studio writes one line to standard error for every notice the pages show
(a toast: recording started, clip saved, a metadata write that failed, motion
detected, replay ended), so the timeline of an unattended run is there to read
when no page was open. Under systemd that is the service journal
(`journalctl -u studio`); with `pi/start.sh` it is `studio_yield.log` in `$STUDIO_DIR`
(default `~/.local/share/openevent-studio`).
Each line starts with the UTC time:

```text
2026-10-22T16:41:03.512Z error clip_meta: Rec_20261022T164059Z: the metadata could not be written (...). The archive parts are on the disk.
2026-10-22T16:41:09.870Z camera camera_missing (attempt 1): Camera not found or busy: /dev/video0 (...). Studio keeps looking.
```

A camera that stays missing or lost is tried again every 2 seconds. Studio
journals the first failure, then one line a minute while it goes on, and a new
line as soon as a stream that was running ends. When the camera session does
not stop within 3 seconds as Studio restarts the camera, Studio shows the
warning `session_stuck`, because the old session may still hold the device.

### Who may connect

Studio checks every request, and the WebSocket upgrade, before it runs a route.

- **Host.** The `Host` header must name an address Studio serves: loopback
  (`127.0.0.1`, `[::1]`, `localhost`), the bind address (any IP address of
  the machine when the bind address is `0.0.0.0` or `::`), the machine's host
  name and `<host name>.local`, a name given with `--allow-host`, or the
  name used with `--bind`. Any other name gets 403. This stops a web page
  from pointing its own name at Studio's address.
- **Origin.** A request that carries an `Origin` header (every request a
  browser makes from a web page of another site, and every WebSocket upgrade)
  is accepted only when the origin is the same address as the `Host`. A page
  on another site, open in your browser, therefore cannot read the state,
  change settings, start or delete recordings, or send files. A client that
  sends no `Origin` (curl, a script) is not affected by this check.
- **Access key (optional).** With `--access-key-file PATH`, every HTTP request
  (the pages, `/healthz` and the API) and the WebSocket must carry the key.
  The file holds one line of at least 16 characters from `A-Z a-z 0-9 . _ ~ -`,
  for example the output of `openssl rand -hex 24`. A wrong, short or
  missing file stops Studio at start with status 2. Open the page once as
  `http://<host>:8070/?key=<key>`: Studio sets a cookie (`HttpOnly`,
  `SameSite=Strict`, kept for a year) and redirects to the page without the
  key. The browser sends the cookie on every later request and on the
  WebSocket. A script sends the header `X-Studio-Key: <key>` or
  `Authorization: Bearer <key>`. The key in the address works on the pages
  (`/`, `/classic`, `/basic`) only, never on the API. The connection is plain
  HTTP, so the key and the pictures are readable by anyone who can watch
  the network between the browser and Studio; use the key against casual
  access on a trusted LAN, or reach Studio through an SSH tunnel.

The Pi launch files keep their `--bind 0.0.0.0` and start Studio without a key
file; add `--access-key-file` and `--allow-host` to the `ExecStart` line or to
`start.sh`'s arguments when you want them.

### Stopping

Press Ctrl-C, or send SIGTERM. Studio ends every running recording at the
newest data, waits up to 8 seconds for them to be saved
(`src/clips.rs:750`), prints how many were saved, and exits
(`src/main.rs:225`):

```text
stopping: 0 recordings saved, 0 recordings not saved (0 still running or finalizing, 0 cancelled or failed)
```

The exit status is 0 when nothing was left unsaved, and 1 otherwise
(`src/main.rs:266`).

### On the Pi

The crate's `pi/` folder holds two scripts and a service file. All three
expect the program in `$STUDIO_DIR` (default `~/.local/share/openevent-studio`
for the scripts, `/opt/openevent-studio` in the service file).

- `pi/start.sh` starts Studio detached on port 8070, after it takes the
  camera lock `/tmp/genx_camera.lock`. It waits up to 90 minutes for that
  lock, so a job that holds the camera is never interrupted. Extra options
  are passed on to Studio.
- `pi/stop.sh` stops only the Studio that `start.sh` started, by its PID. It
  waits up to 20 seconds (`STOP_WAIT_S`) for the process to be gone, because
  Studio takes up to 8 seconds to end its running recordings. It prints
  `stopped` and removes the PID file only then; if Studio is still saving it
  says so, keeps the PID file and exits with status 1, and you run it again.
- `pi/studio.service` runs Studio at boot, behind the same lock. Its
  comments give the commands to install it in place of the old viewer.

### The data folder

| Path in `--data` | What it holds |
|---|---|
| `studio.json` | Settings that persist: picture, Views, sensor, motion trigger, replay buffer, noise, measured disk speed (`src/state.rs:203`) |
| `clips/` | Recordings: archive parts, metadata and thumbnails |
| `snapshots/` | Snapshot PNGs and their JSON sidecars |
| `imports/` | RAW files sent from the browser |
| `masks/` | Stuck-pixel masks (`.npy`) and their sidecars (`.json`) |

Settings are shared by live and file mode when you use the same folder. In
file mode, `noise.mute`, `noise.undo` and `noise.forget` are refused because
they change the saved camera mask. Other settings changed while a file plays
are still in force at the next camera start.

## The calm page and the classic page

Studio serves three pages. All of them talk to the same server, so two
browsers see the same picture state, and a change in one shows in the other.

| Address | Page |
|---|---|
| `/` | The calm page, the default |
| `/classic` | The classic layout, with every panel open |
| `/basic` | A bare live view with no simulated parts, used for checks |

The calm page links to the classic layout from its three-dot **More** menu.
The classic layout links back with **New layout**. Each page keeps its own
panel layout and colours in browser storage, so they never read each
other's.

### The calm page

The top bar holds:

- **Source**: camera or file, with a coloured dot.
- **Key numbers**: events per second, the loss line, and free disk space.
  Click any of them for detail.
- **Snapshot** (S), **Save last 30 s**, and **Record** (R).
- **Details** (I), which opens the meters panel, and **More**.

Under the picture, the view bar picks the picture style, opens **More
views**, sets **Noise**, the colours, and **Time shown** (how much recent
time the picture holds). The timeline at the bottom has play and pause,
step, **Live**, **Loop a section** and **Speed**.

### The classic page

The classic page shows the same functions with every panel open. Its
**Hide specks** button restores the last non-Show-everything choice (Clean or
Max clean), which is what N does there (`web/real.js:874`).

### Picture styles

Keys 1 to 5 pick Polarity, Time surface, Event count, ON only and OFF only.
**More views** adds Motion, Rhythm, Space-time and Voxel slices. V opens the
Views page, which draws seven styles at once from the same events; click a
tile to open it large. Studio draws every picture on the server
(`src/engine.rs:24`).

### Keyboard

| Key | Action |
|---|---|
| Space | Pause or play |
| Left, Right | Step back or forward by one window of time (Shift: ten windows) |
| End, Esc | Back to live (Esc first closes an open menu or dialog) |
| 1 to 5 | Picture style |
| V | All views, and back |
| N | Noise: Clean or Show everything |
| S | Snapshot |
| R | Record or stop |
| M | Motion recording on or off |
| `[`, `]`, L | Loop start, loop end, repeat |
| +, −, 0 | Zoom in, zoom out, fit |
| F, Shift F, W | Flip left to right, flip top to bottom, rotate 90° |
| G | Pixel grid |
| I | Details panel |
| T | Dark or light |
| ? | This list |

Source: `web/index.html:3202`.

## Live mode

In live mode Studio opens the GenX320 through V4L2 and the SDK's capture
session (`src/live.rs:1`). The source goes through these states
(`src/state.rs:25`):

| State | Meaning |
|---|---|
| `starting` | Studio is opening the camera |
| `streaming` | Events arrive |
| `camera_missing` | The device could not be opened. Studio tries again every 2 seconds |
| `camera_lost` | The stream ended. Studio tries again every 2 seconds |

The page shows a "no camera" state for the last two.

### The replay buffer

Studio always keeps the newest camera data in memory, 30 seconds or 256 MB,
whichever is reached first (`src/state.rs:356`). Settings > Replay buffer
changes the limits, from 5 to 60 seconds and 16 to 1,024 MB. The age of the
buffer is measured on the monotonic clock, so a step of the host's clock (a Pi
without a battery clock that syncs after boot) does not drop or keep history. A value
outside those ranges, or a non-numeric value, is refused; omitted fields
keep their existing values.

- **Pause** (Space) freezes the picture and moves into the replay buffer.
- **Step** moves by one window of the picture's time, or ten with Shift
  (`web/index.html:2316`).
- **Speed** chosen from live replays the buffer: a speed above 1× starts 4
  seconds back, a slower one starts at the newest data
  (`web/index.html:2292`). The server itself refuses a speed above 1× from
  live with "Live cannot run faster than the camera. Pause or replay
  first."
- When a replay catches up with live, Studio returns to live at 1× and says
  "The replay caught up with the live picture. Speed is 1x."
  (`src/player.rs:944`).
- If the buffer has already dropped the next part of a replay, the replay
  ends and returns to live. A camera restart ends a replay too.

The live picture runs a few milliseconds behind the newest data. The display
clock subtracts half a display period plus an adaptive delay (clamped to
4–40 ms) that tracks the jitter between the camera and the display
(`src/live.rs:65`).

## File mode

Start Studio with a RAW file name, or drop a `.raw` file on the page. Studio
plays it through the same renderer as the live view.

How file mode behaves:

- **Studio reads the whole file once when it opens it.** It builds an index
  for seeking and a rate graph (`src/player.rs:112`). A large file takes a
  while before it plays, and the Recordings list shows it as "indexing"
  until then.
- **The file loops.** At the end it starts again from the beginning, for as
  long as Studio runs (`src/player.rs:1047`, `:947`).
- **The picture is 320 × 320.** A larger sensor is shrunk by a whole factor
  and centred (`src/player.rs:62`). A 640 × 480 file is drawn at 320 × 240
  with a band above and below; a 1280 × 720 file at 320 × 180. Snapshots
  default to 3× scaling of the rendered plane, so a 320 × 320 picture
  produces a 960 × 960 PNG.
- **The noise filter is on.** It starts at Clean when no valid saved mode
  exists; a saved mode (Clean, Max clean or Show everything) is restored.
  The picture hides lone events from the file. Press N for Show everything.
  The file on disk never changes.
- **No recordings and no sensor.** Record, Save last, motion recording,
  Learn noise and the sensor settings need the live camera. The API answers
  them with an error such as "This needs the live camera."
- **RAW files report transport mode `file`.** Archive recordings report
  `clip`.

### Opening other files

Drop a `.raw` file on the page, or choose Source > **Send a RAW file…**.
The browser sends it to
Studio, which stores it in `<data>/imports/` and lists it in Recordings
(`src/main.rs:1007`). Rules:

- the name must end in `.raw` (case-insensitive), be at least 5 characters
  after non-alphanumeric characters other than `.`, `_` and `-` are removed,
  and must not start with `.`;
- a name that already exists in `<data>/imports/` is refused;
- at most 8 GiB, and the disk must keep 5 GiB free beside the file;
- a file Studio cannot read as events is refused and deleted.

Studio lists RAW files but never deletes them. Remove them on the disk.

### The loss line for a file

For a file, the loss line is derived from the SDK's
[loss ledger](../concepts/loss-ledger.md) (`src/player.rs:174`). It reports
lost events (with bounds when the count is uncertain), and shows "Waiting
for the SDK to read the file's loss ledger." while indexing is in progress
(`src/state.rs:113`). The ledger fields `events_lost` and `events_lost_hi`
appear in the meters; a null upper bound means the loss count is unknown,
not zero.

## Noise controls

Studio has two separate noise controls. One changes only the picture. The
other changes what the sensor sends.

### The picture: Clean, Max clean, Show everything

The **NOISE** menu (calm page) or the **Noise filter** section of Settings
(classic page) chooses what the picture hides (`src/noise.rs:36`):

| Choice | The picture shows |
|---|---|
| Clean (default) | An event only when one of its 8 neighbours fired within the time window. The window follows the scene, from 5 to 50 ms |
| Max clean | An event only when two neighbours fired. The quietest picture; faint motion may fade too |
| Show everything | Every event the sensor sent |

This choice never changes the sensor, recordings, Save last or motion clips.
They keep every event the sensor sent. The meters count what the filter hid
as "filtered for display", apart from losses (`src/state.rs:87`).

N switches between Show everything and the last non-Show-everything choice
(Clean or Max clean).

### Stuck pixels on the sensor

Some pixels fire on their own. Studio can switch them off on the sensor
itself, so they are never sent (`src/noise.rs:1`). The controls are in
Settings > Noise > **Stuck pixels** (calm page) or Settings > Filters
(classic page):

- **Mute stuck pixels** (on by default). On: the sensor stops sending the
  saved pixels, recordings skip them, and each recording lists them. Off:
  every pixel sends.
- **Learn noise.** Keep the scene still. Studio switches the sensor mask
  off, waits 1 second, counts every pixel for 10 seconds of sensor time,
  and mutes each pixel above 50 events per second (`src/noise.rs:27`). The
  pixels found are **added** to the saved ones. It reports a line in the
  form "721 noisy pixels muted, noise 211,113 to 74,416 events/s." When
  pixels were muted before, it adds how many are new, as "(N new)". If more
  than 5 % of the sensor would be muted, it asks "was the scene still?"
  (`src/noise.rs:756`).
- **Cancel** stops Learn noise. The mask stays as it was. Cancel is never
  refused.
- **Undo** goes back one step. Pressing it again goes forward again: Undo
  swaps the current mask with the one before (`src/main.rs:743`).
- **Forget** clears every muted pixel. Undo brings them back.

Learn noise needs the live camera, streaming. It stops with nothing changed
when the camera stream ends, the sensor stops responding, frames go missing
while it counts, or the sensor clock restarts.
While it runs, Mute, Undo and Forget are refused with "Learn noise is
running: wait for it or cancel it first."

On the first live start with an empty data folder, Studio imports the old
viewer's mask from `genx/masks/hot_gt50.npy` in the home folder, if that file exists
(`src/noise.rs:572`). Studio keeps the 8 newest learned masks, plus the one
in force, the Undo mask and the old viewer's (`src/noise.rs:771`).

Show everything does not touch the sensor mask. Muted pixels stay off at
the sensor until you turn off Mute stuck pixels or press Forget.

Recorded on the Pi with a still lab scene (an earlier
build). That build replaced the mask with the learned one; the current
build adds the learned pixels to the old mask, so the last two rows would
differ:

| Picture | Sensor sends | Picture shows |
|---|---|---|
| Show everything, nothing muted | 207,644 ev/s | 207,644 ev/s |
| Clean, old viewer's mask (1,332 pixels) | 65,970 ev/s | 12,044 ev/s |
| Max clean, old mask | 67,253 ev/s | 2,227 ev/s |
| Clean, after Learn noise (721 pixels) | 75,340 ev/s | 12,704 ev/s |
| Max clean, after Learn noise | 75,184 ev/s | 1,175 ev/s |

## Recording clips

Recordings need the live camera. Studio writes them with the SDK's lossless
archive writer, on a thread of its own (`src/clips.rs:1`). A recording
captures every packet the camera sent. When the writer falls behind or
buffer segments disappear, packets are dropped and the clip ledger records
those losses (`src/clips.rs:826`). The picture's noise choice never applies
to it. Pixels muted at the sensor are absent, because the sensor never sent
them, and the recording lists them.

| How | What it saves |
|---|---|
| **Record** (R) | From the live display timestamp, which advances even during replay. One manual recording at a time |
| **Save last N s** | The last N seconds of the replay buffer, at once. N is the replay buffer length, 1 to 60 seconds |
| **Motion recording** (M) | A clip each time the event rate in an area rises above its learned background, with 3 s before and 5 s after by default, then an 8 s rest (`src/trigger.rs:140`) |

At most 3 recordings are written or finished at once; a fourth is refused
with "Studio is busy with other recordings." (`src/clips.rs:665`).

If the camera stops sending, a recording ends 3 seconds after the last
packet, is saved, and is marked "ended because the camera was lost"
(`src/clips.rs:850`).

### What a recording holds

Each recording is a set of files in `<data>/clips/` (`src/clips.rs:993`):

- `<id>.p001.mcap`, `<id>.p002.mcap` and so on: the archive, rotated at
  64 MiB of wire bytes (`src/clips.rs:30`). A part can exceed that threshold
  because the last packet is not split. The format is on
  [Archive and XDC1 format](../reference/formats/archive-xdc1.md).
- `<id>.json`: the metadata. It holds the ledger (packets, bytes, a hash over
  every packet, events, losses and a one-line summary), the sensor state in
  force at the first packet with each change during the clip, and the
  event-rate graph (`src/clips.rs:1103`).
- `<id>.png`: the thumbnail.

A manual recording that reaches 256 archive parts (16 GiB of wire data, about
4 hours at 1 MB/s) goes on in a new clip, so that one clip's metadata never
grows past the 256 KiB the library reads. The new clip is named
`<name>_2` (then `_3`, and so on), starts with the next segment so that no
packet falls between the two, and is linked to the first: `chain.next_clip`
in the first clip's metadata, `chain.prev_clip` and `chain.index` in the next
one. The first clip's `end` is `rolled_over`. Studio says "the recording goes
on in ..." in a notice. Record stops the running clip of the chain, whichever
it is; the loss line of each clip counts only its own span.

In Recordings, a recording's export menu offers the lossless archive, the
metadata JSON, and **Check the archive**. The check reads the parts back from
the disk and compares packets, events, bytes and hash with the ledger stored
when it was recorded (`src/clips.rs:1163`). The page shows "Archive matches
its counts" or "Archive does NOT match".

The independent check (`?independent=1`) compares the archive with the
session's ledger lane, packet by packet (`src/clips.rs:1191`). The lane
holds the newest 120,000 packets of the running session.

### Disk limits

Recording is refused when free space falls under the floor: 5 GiB, or 10 %
of the disk if that is less (`src/clips.rs:635`). Motion recordings are
deleted oldest first when all recordings pass the cap, 40 GiB or half the
disk, or when free space is under the floor (`src/clips.rs:1145`). Manual
recordings
and Save last are never deleted by Studio. These limits are fixed in this
build. On a system other than Linux, Studio cannot read free space and does
not check the floor.

## Snapshots

**Snapshot** (S) saves the picture shown as a PNG, in the page's colours,
at three times the picture size, with a JSON sidecar (`src/snap.rs:258`).
The sidecar holds the source, the sensor time, the picture settings, the
events in the frame and the event rate. The PNG carries the same JSON in a
text chunk named `studio:json`.

- Studio keeps the last 120 frames, about 2 seconds at 60 frames per
  second (`src/state.rs:16`). A snapshot taken of an older frame uses the
  newest one, and the page adds "(the newest frame)".
- On the Views page, Snapshot saves the whole sheet of tiles as the browser
  drew it.
- Studio refuses a new snapshot past 2,000 snapshots, or under the disk
  floor. Snapshots that motion recordings make do not count
  (`src/snap.rs:21`).
- Files are kept in `<data>/snapshots/` as `<id>.png` and `<id>.json`.

## When Studio cannot confirm a state

Studio's rule is to claim only what the camera or the disk confirmed. When
it cannot confirm a state, the page says what it does not know.

### Stuck pixels

A mask is "applied" only after the sensor confirmed the write in the current
camera start (`src/noise.rs:513`). Until then the page says one of these
(`web/real.js:693`):

| State | The page says |
|---|---|
| waiting | "…off at the sensor when the camera starts." |
| writing | "…being written to the sensor." |
| applied | "1,332 pixels off at the sensor (…). Recordings skip them and list them." |
| cleared | "…not muted at the sensor (Mute stuck pixels is off): recordings hold every pixel." |
| not_responding | The sensor is not responding and its contents are unknown. Preserved for the current camera generation |
| failed | "The sensor write failed (…), so what the sensor holds is not known. Studio tries again." |
| none | A file has no sensor: Clean and Max clean hide stuck pixels in the picture only |

A failed write is tried again every 5 seconds, 3 times
(`src/sensor.rs:499`). Each recording names the mask state at its first
packet. If Studio no longer holds that state, the recording says
"Studio no longer holds the sensor state this clip started in."
(`src/state.rs:463`).

### The sensor stops responding

One thread does all sensor work. If one operation runs past 10 seconds,
Studio gives up on it: every waiting command gets "The sensor is not
responding. Studio is restarting the camera.", Learn noise stops, and the
camera restarts (`src/sensor.rs:772`). The light flicker line in Settings
shows "Sensor not responding". The stuck-pixel line preserves
`not_responding` for the current camera generation, and the page says the
sensor is not responding and its contents are unknown (`src/noise.rs:522`).
Either way nothing is claimed as applied. A thread stuck in a call that never
returns cannot be stopped, so every give-up leaves one blocked thread until the
process ends. Studio counts them (`sensor.owners_retired` in the state, never
reset while Studio runs) and writes a journal line for each. At the fourth
give-up within 300 seconds, or when a sensor thread cannot be started, Studio
ends its recordings and exits with status 1, so that the service manager (the
Pi's `studio.service` has `Restart=on-failure`) starts a clean Studio. Started
with `pi/start.sh`, Studio stays stopped until you start it again
(`src/sensor.rs:793`).

### Busy

Studio answers some requests "Studio is busy. Try again in a moment." or "The
sensor is busy. Try again in a moment." at once, instead of making them
wait. The page shows "Busy, try again" for the generic Studio busy message;
sensor-busy and sensor-pending replies keep their own error title. It
happens, for example, when a snapshot comes while Studio is opening a file,
or when 8 sensor commands are already waiting. A sensor command whose answer
takes more than 6 seconds answers "The sensor has not answered yet. Studio
goes on applying the change.": the admitted change may still land.

### The connection

The page reconnects every second when the connection drops, and shows the
disconnected state meanwhile. Meters arrive 10 times a second, so a
connection silent for 3 seconds is treated as dropped
(`web/real.js:45`). A command unanswered after 8 seconds reports "Studio did
not answer in 8 s." (`web/real.js:63`). The server ends a connection whose
messages have not left within 5 seconds (`src/main.rs:1126`).

### The loss line

Before the camera starts and delivers data, the loss line reads "Waiting for
the camera to start and deliver data." (`src/state.rs:116`). During a
restart, the same waiting state appears.

Once streaming, the loss line reads "Nothing lost: every event the camera
sent was received." until a counter rises (`src/state.rs:98`). It counts
frames missing at the receiver, packets lost before the session, packets not
stored, packets the recorder branch missed and uncertain stream ends. It
does not count holes in decoder time. Each rise of the count puts a mark on
the timeline; a page keeps the newest 200 marks of the last 10 minutes, which
is more than any timeline shows. It cannot see:

- events the camera's data rate limit drops before sending, which the driver
  does not report (the calm page adds a note when the limit is on);
- frames the receiver discards before it numbers them.

## Example: Studio on a file

This runs Studio on the GenX320 test file in the crate, on the loopback
address, with a fresh data folder. Run it from the tree root after the
build above.

This example uses the Studio workspace member and its bundled test file.

```bash
target/release/event-vision-sdk-studio apps/studio/tests/fixtures/hand_wave2_6chunks.raw --data studio_demo &
curl -s http://127.0.0.1:8070/healthz
curl -s -X POST -H "Content-Type: application/json" -d '{"op":"snapshot"}' http://127.0.0.1:8070/api/v1/cmd | cut -c1-110
ls studio_demo studio_demo/snapshots
```

**Output** (Linux x86-64):

```text
Studio on http://127.0.0.1:8070/ (file apps/studio/tests/fixtures/hand_wave2_6chunks.raw)
ok
{"ok":true,"result":{"clip_id":null,"drawn_from":"file","events_in_frame":19201,"file":"s_20261021T212508Z_000
studio_demo:
clips
imports
snapshots
studio.json

studio_demo/snapshots:
s_20261021T212508Z_0000000000000001.json
s_20261021T212508Z_0000000000000001.png
```

The snapshot id holds the UTC time it was taken, so yours differs. The event
count in the snapshot depends on which frame is newest when the request
runs. Open `http://127.0.0.1:8070/` in a browser on the same machine to see
the file play. Stop Studio with Ctrl-C, or `kill -INT` on its process:

```text
stopping: 0 recordings saved, 0 recordings not saved (0 still running or finalizing, 0 cancelled or failed)
```
