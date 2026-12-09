# Events from a video file or an image folder

The `video:` source generates events from a video file or a folder of images with the ESIM and v2e pixel model. It
is a source like a camera: its events pass through the same session, lane, recorder, loss ledger, writers, Studio and
Python reader.

The examples on this page use `Big_Buck_Bunny_360_10s_1MB.mp4` (Big Buck Bunny, (c) Blender Foundation, CC BY 3.0;
https://test-videos.co.uk/vids/bigbuckbunny/mp4/h264/360/Big_Buck_Bunny_360_10s_1MB.mp4, sha256
`77145c94c11f3754207499158df22406e1fe7635553c1c86dc5e881dfeb32016`): H.264, 640 x 360, 30 fps, 10.0 s, 300 frames.

```bash
event-vision-sdk capture --source "video:Big_Buck_Bunny_360_10s_1MB.mp4?preset=davis346,seed=1" --out Big_Buck_Bunny_davis346.raw
event-vision-sdk convert Big_Buck_Bunny_360_10s_1MB.mp4 Big_Buck_Bunny_davis346.npz --sim preset=davis346,seed=1
event-vision-sdk-studio --dev "video:Big_Buck_Bunny_360_10s_1MB.mp4?seed=1"
```

## Inputs

- **A video file** (`.mp4`, `.avi`, `.mov`, `.mkv`, `.webm` and other formats `ffmpeg` decodes). The `ffmpeg`
  program on `PATH` decodes it; `EVENT_VISION_SDK_FFMPEG` selects another binary. Each frame keeps its presentation time from
  the file (time stamp times time base, rounded to 1 us, counted from the first frame), so a variable frame rate
  video keeps its true frame intervals. `fps=` replaces them with frame k at k / fps. `ffprobe` (beside `ffmpeg`, or
  `EVENT_VISION_SDK_FFPROBE`) reads the frame count the file declares; a decode that ends short of it is recorded in the loss
  ledger, and when `ffprobe` cannot run or its count cannot be read the ledger records that the frame count could not
  be verified. An `ffmpeg` without the `showinfo` filter cannot report presentation times: without `fps=` the frames
  are then timed at the declared frame rate and the ledger records it. A frame without a presentation time, or one
  whose time does not increase past the previous frame's, stops the source with an error; `fps=` avoids both.
- **A folder of images** (PNG, PGM and PPM are read in-process; JPEG and BMP are decoded by `ffmpeg`), in file-name
  order. Frame times are read from `timestamps.txt` in the folder (one time in seconds per line, one line per
  image); without that file they follow from `fps=` (default 30).
- Colour frames are reduced to luma with the BT.601 weights that OpenCV uses, so the grey levels equal those v2e
  reads.

## The pixel model

Each pixel follows the ESIM and v2e model. The pixel compares its log brightness with the level at which it last
fired. When the difference reaches the contrast threshold, the pixel emits one event and moves its level by one
threshold. A contrast step C across threshold θ therefore produces floor(|ln C| / θ) events of one polarity.

| Part | Behaviour | Parameter (default) |
|---|---|---|
| Lin-log brightness | log of the grey level, linear below `lin_log_dn` | `lin_log_dn` (20) |
| Contrast thresholds | per pixel, drawn once from N(θ, σ), at least 0.01 | `pos_thres`, `neg_thres` (0.2), `sigma_thres` (0.03) |
| Finite bandwidth | first-order low-pass with a cutoff that scales with brightness | `cutoff_hz` (300; 0 disables it) |
| Leak events | the stored level drifts down at a per-pixel rate spread over `rate_cov_decades` decades, so a static scene produces sparse ON events, each at the time the drift crosses the threshold | `leak_rate_hz` (0.01), `leak_jitter` (0.1), `rate_cov_decades` (0.1) |
| Shot noise | random ON and OFF events, drawn independently, more frequent in dark pixels; not subject to the refractory period | `shot_noise_rate_hz` (0.001) |
| Refractory period | `refractory=esim`: an event fires when at least `refractory_us` has passed since the pixel's last event, and a blocked level is dropped. `refractory=v2e`: v2e 1.7.0's rule, with its event times (next row): the period is applied only in a frame step whose slot spacing is shorter than it; there an event fires when more than `refractory_us` has passed since the last event remembered by such a step, and a blocked level stays in the brightness difference for the next step | `refractory_us` (500, at most 2^63 - 1), `refractory` (`esim`) |
| Event times | `refractory=esim`: each event at the time its level is crossed, with the brightness interpolated between two frames and the leak drift included. `refractory=v2e`: as v2e 1.7.0, the step is cut into N evenly spaced slots, N the largest event count of any pixel in that step, and a pixel's k-th event is at slot k; the leak is subtracted before the count | none |
| Frame interpolation | linear blend of brightness between two frames | `interpolate` (1) |

`noise=clean` disables the threshold spread, the low-pass filter, leak events, shot noise and the refractory period.
`seed=` fixes every random draw: two runs with the same seed and inputs produce identical bytes at any thread count
(`threads=`). The noise and threshold defaults are v2e 1.7.0's. `seed=1` and `interpolate=1` are this library's
defaults: v2e leaves its seed unfixed by default and interpolates frames with SuperSloMo at an adaptive rate.

Sensor presets set the output size (frames are scaled to it) and the nominal thresholds:

| Preset | Size | ON / OFF threshold (ln units) |
|---|---|---|
| `davis346` | 346 x 260 | 0.134 / 0.203 |
| `gen4`, `imx636` | 1280 x 720 | 0.25 / 0.25 |
| `genx320` | 320 x 320 | 0.25 / 0.25 |

Parameters follow `?` in the source string (`video:Big_Buck_Bunny_360_10s_1MB.mp4?preset=gen4,seed=2`), the `--sim`
option on the command line, or keyword arguments in Python. An unknown name or an invalid value is rejected before
decoding starts.

## Stream format

The source publishes EVT 2.1 words, as a GenX320 sensor does, and emits one TIME_HIGH word per 64 microseconds, so a
reader sees no gap in sensor time. Events are in time order. The stream ends with a complete End record, or an
uncertain one when fewer frames were decoded than the file declares.

A capture writes its RAW file under a temporary name beside the output and renames it into place only when the
capture is clean: every frame the file declares was decoded, the frame count and the frame times could be checked,
`ffmpeg` reported no decode damage (an error, a corrupt or concealed frame, a missing reference, a truncated packet),
every packet reached the lane, and the source ended complete. Other `ffmpeg` warnings, such as a pixel-format notice,
are listed in the report and do not affect it. Otherwise the output and its `.ledger.txt` are left as they were.
An output path that names the input file is refused. The ledger records each loss once, by origin: packets missing
at the source (`Capture`, `SequenceGap`), packets the session or the lane could not keep (`Transport`,
`QueueOverflow`), frames short of the declared count (`Decode`, `TruncatedStream`), and a decoder failure
(`Capture`, `SourceError`).

## Example

Source: `docs/examples/src/simulate_1.rs`. The program simulates a video with the `davis346` preset, the default
noise model and seed 1, records it to a RAW file, and prints the capture report.

```rust,ignore
{{#include ../examples/src/simulate_1.rs}}
```

The repository carries a 1 s cut of the clip, `crates/unievent-backend-video/fixtures/big_buck_bunny_1s_320x180.mp4`
(frames 90 to 119, 320 x 180, H.264, 30 frames; source, licence and sha256 in `fixtures/README.md` beside it):

```bash
cargo run --manifest-path docs/examples/Cargo.toml --release --bin simulate_1 -- crates/unievent-backend-video/fixtures/big_buck_bunny_1s_320x180.mp4
```

```text
geometry:       346x260
events:         58375 (ON 40145, OFF 18230)
time range:     12875 .. 966667 us
backward steps: 0
lane lost:      0
ledger clean:   true
```

On the whole 10 s clip:

```bash
cargo run --manifest-path docs/examples/Cargo.toml --release --bin simulate_1 -- Big_Buck_Bunny_360_10s_1MB.mp4
```

```text
geometry:       346x260
events:         1143110 (ON 695270, OFF 447840)
time range:     15210 .. 9966667 us
backward steps: 0
lane lost:      0
ledger clean:   true
```

The 300 frames give 299 frame steps of 33.3 ms, so the last event lies within the last step (9,966,667 us). ON events
outnumber OFF events because the DAVIS346 ON threshold (0.134) is lower than the OFF threshold (0.203). The command
line `capture` above produces the same 1,143,110 events (ON 695,270, OFF 447,840) and writes its report to
`Big_Buck_Bunny_davis346.raw.ledger.txt`.

## From Python

```python
import event_vision_sdk as evs

report = evs.simulate("Big_Buck_Bunny_360_10s_1MB.mp4", "Big_Buck_Bunny_davis346.raw", preset="davis346", seed=1)
print(report["events"], report["on"], report["off"], report["clean"])

events = evs.open("video:Big_Buck_Bunny_360_10s_1MB.mp4", preset="davis346", seed=1).read()
print(len(events), events.geometry)
```

```text
1143110 695270 447840 True
1143110 (346, 260)
```

`evs.simulate` returns the capture report: event counts, packets, losses by origin, backward time steps, declared and
decoded frames, the frame count check, how frames were timed, `ffmpeg` messages and the decode damage among them, the tail, the ledger, `clean` and `published`. It raises `ReadError` when the capture is not clean. `evs.open` simulates into a temporary RAW
file and opens it.

## Verification

- Analytic counts: `crates/unievent-backend-video/tests/analytic.rs` steps every pair of 16 grey levels from 25 to
  250 DN at thresholds 0.1, 0.2 and 0.35 with `noise=clean`; all 768 pixels emit floor(|ln C| / θ) events of the
  correct polarity, the k-th at floor(k θ / |ln C| · Δt). The same file checks both refractory modes, shot noise and
  static-pixel leak events against exact expected times; the `refractory=v2e` cases assert the times v2e 1.7.0's
  slot rule gives.
- Against v2e 1.7.0 on a 2 s, 346 x 260 grey cut of the clip above (seconds 3 to 5, 60 frames; θ = 0.2, noise terms
  off): 133,935 events against v2e's 132,974 (+0.72%). `scripts/compare_v2e.py` compares every frame interval,
  pixel and polarity: v2e equals a float32 version of its own update in every cell, and this simulator equals the
  float64 version except for events at an exact frame-boundary time and 5 of 89,960 pixels whose brightness step is
  within 4e-15 of a threshold multiple; each of the 5 is reproduced by resolving its own tie the other way, and the
  script exits with an error on any difference it cannot explain this way. The float64 version gives 133,932 events,
  the float32 version 132,974.

## Limits

- Frames between two input frames are a linear blend of brightness, not optical flow. Fast motion requires a higher
  input frame rate or a larger `interpolate`.
- Studio displays 320 x 320, so a video opened in Studio is scaled to that size.
- Video files and JPEG or BMP images require the `ffmpeg` program.
