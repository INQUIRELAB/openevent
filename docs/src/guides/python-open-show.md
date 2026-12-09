# Open and show any source

`openevent.open` opens every source the SDK supports through one call, as `cv2.VideoCapture` does for frames. It accepts:

| Argument | Result |
|---|---|
| a file path such as `"sparklers.raw"` or `"file:///data/sparklers.hdf5"`, or a directory holding one ROS 2 bag | a finite `Recording` read through the format registry |
| `"camera:0"`, `"genx320:/dev/video0"` | the live GenX320 `Camera` |
| `"replay:hand_wave2_6chunks.raw"` | an EVT 2.1 file served through the live camera session (`Camera`) |
| `"synthetic:?windows=24&window=1000&rate=40&seed=1"` | seeded generated events, finite |
| `"video:clip.mp4"`, or a directory of PNG or JPEG frames | events simulated from the video, finite |
| a scheme from a plug-in manifest on `EVENT_VISION_SDK_SOURCE_PATH` | the events that plug-in's command emits |

Every result is a `openevent.Source`. `is_live` separates a camera from a file, and `duration` is the span in microseconds
when it is known (`None` for a live source). `openevent.sources()` lists every scheme with `available` and, for an unavailable
scheme, `why_not`. An unknown scheme raises `ReadError`, and the message names every scheme this install opens.

`openevent.show(x)` renders Studio's polarity picture (last event wins, Studio's colour tables) for a file name, an opened
source or `Events`. `openevent.to_frames(x, fps=30)` returns the same frames as an `(n, 320, 320, 3)` `uint8` array. A sensor
larger than 320 pixels is reduced by a whole factor and centred, as in Studio.

- The window is 33,000 µs, Studio's default, unless `window=` is given. With the afterglow on, a window shorter than
  the frame period fades out over the rest of the period.
- Frames fall at the first event plus whole frame periods (`1_000_000 // fps` µs), and the last frame is drawn at the
  last event. Studio's playback with the file loop off stops at the same place and shows the same final frame.
- The frames equal Studio's only when the settings match. Studio plays at 60 frames per second by default and
  `openevent.show` at 30, so pass `fps=60` or set Studio to 30. The window, polarity, afterglow, colour theme and orientation
  must also match. Studio filters noise in its picture by default (`clean`) and `openevent.show` shows every event, so set
  Studio's noise filter to `all`. With these settings every frame of Studio's playback equals `openevent.to_frames` byte for
  byte.
- Nanosecond recordings (`timestamp_unit="ns"`) are drawn on the same schedule, and frame times keep the
  recording's unit.

In Jupyter the picture appears with the first frame and is updated in place, so a live source shows frames as they
arrive. Outside Jupyter `openevent.show` opens an OpenCV window when OpenCV has window support and a display is available;
`backend="terminal"` draws in the terminal. Otherwise it writes numbered PNG files and prints the folder and the
reason no window was opened. Without `out_dir` the folder is a new temporary directory. A non-empty `out_dir` is
refused unless `exist_ok=True`, and an existing file is never replaced.

`docs/examples/py/open_show.py`:

```python
{{#include ../../examples/py/open_show.py}}
```

Run from the repository root with no argument, it reads the EVT 2.1 fixture `apps/studio/tests/fixtures/hand_wave2_6chunks.raw`
and prints:

```text
source: Recording finite (320, 320) duration_us 213176
events: 189605
frames: (7, 320, 320, 3) uint8
png frames: 7
converted: 189605 equal
event_count: (2, 320, 320) 189605
schemes: file camera genx320 replay synthetic video udp tcp ros2 aestream ros2-dvs
```

`openevent.sources()` also reports which schemes this machine can open. `camera` and `genx320` require a GenX320 on V4L2.
`udp`, `tcp`, `aestream` and `ros2-dvs` are the network sources that `event-vision-sdk capture --source` and Studio stream on
Linux (see [Live sources over a network](network-sources.md)); `openevent.open` refuses them with a message that names those
two routes. `video` is built in: `openevent.open("video:clip.mp4")`, a directory of frames and `file://` to that directory
all reach the simulator. `ros2:` is reserved for a ROS 2 node backend and reports `the ROS 2 live backend is not part of this build`;
it is a different scheme from the implemented `ros2-dvs:`, which receives `dvs_msgs/msg/EventArray` messages over UDP.

A plug-in source is one JSON file in a directory on `EVENT_VISION_SDK_SOURCE_PATH`. Its command writes one JSON line
(`events`, `width`, `height`) followed by that many 16-byte records (x u16, y u16, p i16, 2 padding bytes, t i64,
little endian), the same protocol as format plug-ins. This manifest reads files that already hold that stream:

```json
{"scheme": "evpipe", "description": "event-vision-sdk pipe files (JSON header line, 16-byte records)", "read": ["cat", "{path}"]}
```

`openevent.open("evpipe:/data/sparklers.evpipe")`, `event-vision-sdk convert evpipe:/data/sparklers.evpipe sparklers.raw --to evt21` and
`event-vision-sdk-studio --source evpipe:/data/sparklers.evpipe` then all run `cat /data/sparklers.evpipe`. A manifest cannot
replace a built-in scheme. The manifest, its directory and every parent directory must belong to you or to root and
must not be writable by your group or by other users (a sticky directory such as `/tmp` is accepted); otherwise the
manifest is ignored with a message naming the path. On Windows only you, SYSTEM, Administrators and TrustedInstaller
may hold write access to them.
