# Unattended operation

An unattended capture runs with nobody watching. It has to restart a camera
that drops out, keep a slow viewer from holding up the capture, report every
failure where a program can read it, stop within a known time, and leave
evidence of each restart. This page shows the session settings for each of
these, in Rust. The Python `event_vision_sdk.live` module has no supervision.

## Restart a lost source

`Builder::supervise(policy)` makes the session restart its backend after the
source:

- failed (a poll returned an error),
- sent nothing for `silent`, or
- ended and `Backend::finished()` is false (the source did not exhaust
  its finite input on its own).

It never restarts after a `finished()` End (natural finite exhaustion, even
with an uncertain tail), and never once `Session::stop` was called. Without
`supervise`, the first such end ends the session.

| `Supervise` field | Default | Meaning |
|---|---|---|
| `attempts` | `u32::MAX` | Restarts in a row with no packet admitted before the session gives up with the last reason |
| `backoff` | 100 ms | The wait before the first restart |
| `max_backoff` | 5 s | The wait doubles after each restart that brought no packet, up to this; a boot that admits a packet resets it |
| `silent` | `Some(10 s)` | A source silent this long is restarted |

The GenX320 backend has its own, shorter silence rule: no frame for 500 ms
(`Options::silence`) ends the source with an uncertain End, and the session
restarts it then.

Each restart is a new boot of the source. The lanes stay open. Between two
boots every lane receives one source-loss position for that seq: what the lost
boot published after its last admitted packet is not known. A non-recorder
dropping lane whose control budget is full can omit the source-loss
declaration, including those positions in its lane omissions instead. Session
source loss is independently counted in `Health::source_lost`.

Session seqs follow on across boots; `Delivery::packet()` still carries the
boot's own seq.

The GenX320 backend retains every accepted configuration request across
restarts. After a restart it replays its saved target and original requested
values in acceptance order, including failed and pending requests. New requests
return `Busy` while replay is pending or active. See
[Operating a live camera](live-camera.md).

### The watchdog

A watchdog thread watches the capture thread itself:

- **Unsupervised:** if the capture thread does not beat for `Config::dead`
  (2 s), the watchdog ends every lane with an uncertain suffix and
  `Reason::CaptureSilent`.
- **Supervised:** a stall past `dead` is only counted in `Health::stalls`. The
  session gives up only past `Builder::give_up_after(d)`, by default 10 ×
  `dead` = 20 s. So a slow restart does not end supervision.

## Keep viewers from holding up the capture

The capture thread never waits on a consumer. A lane that falls behind loses
packets by its own policy, and only that lane loses them:

| Lane | Policy |
|---|---|
| The data you must keep | `Required { fail: false }`: a miss is recorded as a gap, and the lane goes on |
| A display | `DropOldest` or `DropNewest` |

A viewer that comes and goes subscribes to the running session.
`Builder::spare(slots)` sets slots aside before the start, and
`Session::subscribe(name, lane)` takes the lane's credits from them.
`Session::subscribe` refuses with `Refused::Reserve` while earlier viewers
still hold the spare slots. The slots come back once the subscription is
dropped and nothing it was given is still referenced.

A lane that joins late first receives one `Item::Lost { first: 1, last, by:
LostBy::Lane }` for every seq before it joined. That loss counts in its
`LaneHealth::lost`. So a viewer's `lost` grows with the session's age; in the
1-hour run below, the last viewer's lane counted 827,074 seqs it never asked
for.

## Report every failure

`Session::health()` returns a snapshot at any time. It allocates its result and
locks each dynamic-lane table entry to clone its reference; capture's adoption
path uses those same entry locks, so the two can briefly wait for each other.
Allocations and callbacks run outside the entry locks, and health never
acquires a lane queue lock.

| Field | What to alert on |
|---|---|
| `live` | `false`: the capture thread has not beaten for `Config::stall` (500 ms), or the session has ended |
| `restarts`, `stalls` | a rise: the source was restarted, or capture stalled past `dead` |
| `source_lost` | seqs admission found missing, one for each restart included |
| `starved`, `oversize` | above 0: packets no lane received (no free slot, or larger than `Config::max_bytes`) |
| `bytes_missing`, `overlaps` | above 0: source bytes in no admitted packet, or counted twice |
| `lanes[i].lost`, `.ended`, `.cause` | a lane's misses, and why it ended |
| `branches[i].failed` | a recorder branch's error (see [Recording](record.md)) |
| `tail`, `stored` | `Complete` only after a complete End; for a GenX320 never, see [Completion](../concepts/completion.md) |

## Respond to a full disk

A recorder branch whose write fails ends alone. The capture and every other
lane go on, and `Health::branches` names the error. A recorder cannot be
added to a running session, so the response is to stop this session and start
a new one with a new archive on another disk.

A recorder branch in a supervised session forwards each boot's declaration
before its packets, writes packet-local sequence numbers and translates loss
frontiers to the active boot. This allows recording across restarts.

The CLI stops capturing at the first write error: it records the unwritten
remainder, requests `session.stop()` and ends packet reception. It does not
continue to the requested capture duration. Its ledger records the unwritten
bytes as `Io / WriteError`.

## Stop within a deadline

```rust,ignore
session.stop();                                   // an orderly stop
match session.finish(Duration::from_secs(5)) {    // the shutdown deadline
    Ok(health) => { /* final health */ }
    Err(StillRunning(health)) => { /* threads still running, detached */ }
}
```

- `stop()` asks the source to stop in order. The GenX320 backend takes the
  frames the receiver filled before the stop, concludes any transaction, and
  publishes End. The source has `Config::drain` (1 s) for that; past it, the
  lanes end `Reason::Stopped`.
- `finish(timeout)` waits for the capture thread, every recorder branch and
  the watchdog. Past `timeout` it returns `Err(StillRunning(health))` with the
  health it has, and the threads run on detached.
- Dropping a `Session` also asks the source to stop, but waits for nothing.
- A dropped GenX320 backend waits up to 1 s (`TX_TIMEOUT`) for its control
  thread, then leaves it. A `SessionRecorder` call waits at most
  `Settings::sync_stall` (5 s).

The SDK installs no signal handler. Catch `SIGTERM` in your program, call
`stop()`, then `finish()`.

## Keep the evidence of each restart

`Genx320::boot_accounts()` keeps the decoder and accounting of each of the
latest 64 boots (`BOOT_ACCOUNTS`). Build each boot's loss ledger from them
with `unievent_capture::build_ledger`. Older boots are folded into totals
(`BootAccounts::folded`): their counts stay, their detail goes.
`Genx320::accounts()` holds only the last boot's.

## Full example

The example runs the fake camera of [Operating a live camera](live-camera.md)
under supervision. It fails with `EIO` after 60 frames of each of its first
three boots. A ledger lane reads everything; a viewer connects for 150 ms,
leaves for 50 ms, and connects again. The program stops the session during the
fourth boot.

Source: `docs/examples/src/unattended_1.rs`

```rust,ignore
{{#include ../../examples/src/unattended_1.rs}}
```

```bash
cargo run --manifest-path docs/examples/Cargo.toml --release --bin unattended_1 -- crates/unievent-backend-genx320/fixtures/hand_wave2_slice.raw
```

**Output** (the number of viewer connections, the last boot's frame count and the packet total depend on timing):

```text
boot 1: first seq 1
lost:   seqs 63 to 63, by the source (a restart)
boot 2: first seq 64
lost:   seqs 126 to 126, by the source (a restart)
boot 3: first seq 127
lost:   seqs 189 to 189, by the source (a restart)
boot 4: first seq 190
ledger lane: 309 packets, ended SourceEnded
viewers: 6 connections; each began with the loss of every earlier seq: true; each in order: true
health: restarts 3, source lost 3, stalls 0, tail Uncertain { last_committed: 311 }
boot 1: 60 frames, events lost at least 5, upper bound Some(5), source error None
boot 2: 60 frames, events lost at least 5, upper bound Some(5), source error None
boot 3: 60 frames, events lost at least 5, upper bound Some(5), source error None
boot 4: 121 frames, events lost at least 5, upper bound Some(5), source error None
```

- Each `EIO` ended a boot. The session restarted the source three times, and
  each restart cost one seq, a source loss: seqs 63, 126 and 189.
- The ledger lane received every packet and every loss, in order, and ended
  `SourceEnded` after the stop.
- Every viewer connection began with the loss of every seq before it joined.
- Each boot has its own ledger. Each names 5 events lost: the fake device
  restarts at the first frame, whose first words come before a TIME_HIGH.
  The `source error` is `None`, because `EIO` counts as the device leaving,
  which ends the source; it does not fail it.

## On the real sensor

The crate's own `unattended` example
(`crates/unievent-backend-genx320/examples/linux/unattended.rs`) ran for one
hour on a GenX320 on a Raspberry Pi 5, from 05:31 to 06:31 CDT on
2026-10-21, on a pre-release tree with clearing on. It forced an
`EIO` at 20 and 40 minutes, read the receiver's counters, and connected a
viewer every 5 minutes:

```bash
unattended --secs 3600 --fail-at 1200,2400 --viewer-secs 300 --receiver
```

| Measure | Result |
|---|---|
| Exit status | 0 |
| Restarts | 2 |
| Packets admitted | 899,570 |
| Source losses | 2, one per restart |
| Ledger lane | 899,570 packets, 0 lane losses, 0 out of order, 3 boots |
| Viewer connections | 12, each about 75,000 packets, in order |
| Starved packets | 0 |
| Final tail | `Uncertain { last_committed: 899571 }` |

## A service template

The repository ships one service file, Studio's
`apps/studio/pi/studio.service`, for the Pi. For your own capture program,
this systemd unit is a starting point; it was not run for this page. `capture-service` stands for your program, which
calls `stop()` and `finish()` on `SIGTERM`.

```ini
[Unit]
Description=Event camera capture
After=local-fs.target

[Service]
ExecStart=/usr/local/bin/capture-service --out /data/capture
Restart=on-failure
RestartSec=5
# stop(): up to 1 s of drain; finish(): up to the deadline your program sets
TimeoutStopSec=30
KillSignal=SIGTERM

[Install]
WantedBy=multi-user.target
```

The user the service runs as needs read and write access to `/dev/video0`, the
DMA-BUF heap and, for configuration, the I2C bus. See
[Linux live capture](../platforms/linux-live.md).
