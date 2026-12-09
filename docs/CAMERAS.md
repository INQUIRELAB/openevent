# Cameras in the Studio: GenX320 and IMX636

The Studio drives two event cameras. The GenX320 is small and low-power, on a Raspberry Pi 5. The IMX636 has 9 times the pixels and a much higher output ceiling, on a Jetson over USB. When a camera is connected, the Studio's **Camera** panel shows what it is, every setting it has, and its presets. The panel's words come from this file, and a test checks this file against each camera's settings table (`crates/unievent-profile/src/genx320.rs`, `imx636.rs`).

"Measured" numbers come from Jetson hardware characterization runs (noise, latency and control), on a still scene in a lit room with the hot-pixel mask on. "Unverified" means a public spec that could not be checked at its source.

## Side by side

| | GenX320 | IMX636 |
|---|---|---|
| Sensor | Prophesee GenX320 | Sony IMX636 (Prophesee design), inside the IDS uEye EVS XCP-E |
| Board | Raspberry Pi 5 | Jetson Orin |
| Resolution | 320 x 320 | 1280 x 720 |
| Pixel pitch | 6.3 µm (unverified) | 4.86 µm (unverified) |
| Interface | MIPI CSI-2 into the Pi, V4L2 driver | USB 3 at 5 Gb/s, the Studio's own USB backend |
| How settings reach the sensor | driver controls, read back from the driver | register writes over USB, each one read back |
| Contrast settings | absolute codes, 6 biases | offsets from the camera's own values, 6 biases |
| On-sensor filters | STC/trail, anti-flicker, rate limiter, pixel mask | STC/trail, anti-flicker, rate limiter, region of interest, 64-pixel mask |
| Still-scene noise at factory settings | not measured | 1.4-2.0 M events/s with the 9-pixel mask (9.1 M without it) |
| Output ceiling | 96 MB/s of EVT 2.1 (measured on the Pi) | about 40-47 MB/s, 9-18 M events/s (measured) |
| Camera batching | 4 ms frames from the driver | 4 ms at factory (the firmware's), 2 ms, or 1 ms (Low latency) |
| Better at | low power, small scenes, simple wiring | detail and range: hands, people, a whole room, fast scenes |

## IMX636 settings

Contrast settings are offsets: 0 is the camera's own factory value.

| Key | Setting | Range | What it does | Example | Cost | Drops events |
|---|---|---|---|---|---|---|
| sensor.bias_fo | Low-pass (fo) | -35..55 offset | How fast a light change can be seen. Lower filters noise and flicker. | -20 cut the still-scene rate from 1.5 M to 0.78 M events/s. | Lower adds pixel latency (Prophesee). | no |
| sensor.bias_hpf | High-pass (hpf) | 0..120 offset | Ignores slow drifts in light. | +30 raised the still-scene rate to 2.0 M events/s. | Raising it doubled the noise on this camera. Leave it at 0. | no |
| sensor.bias_diff_on | ON threshold | -85..140 offset | How much brighter a pixel must get to fire. | +20 cut the still-scene rate to 0.54 M events/s. | Too high misses faint edges. | no |
| sensor.bias_diff | Reference (diff) | -25..23 offset | The level both thresholds are measured from. | Not changed in any test. | Prophesee advises not to change it. | no |
| sensor.bias_diff_off | OFF threshold | -35..190 offset | How much darker a pixel must get to fire. | +20 cut the still-scene rate to about 0.2 M events/s. | Too high misses faint edges. | no |
| sensor.bias_refr | Refractory (refr) | -20..235 offset | Dead time after each event. Higher means a shorter dead time. | +50 left the still-scene rate at 1.5 M events/s. | No effect on still-scene noise. | no |
| sensor.mask | Hot-pixel mask | mask file, or none | Silences stuck pixels in the sensor's 64 slots. Set it with Noise, Mute stuck pixels. | 9 masked pixels cut 9.1 M to 1.4 M events/s. | The masked pixels are blind: their events are dropped on the sensor. | yes |
| sensor.stc | STC / trail filter | off, stc_cut_trail, stc_keep_trail, trail | Drops isolated events or the tail of a burst. | stc_keep_trail at 20 ms cut the still-scene rate to 21 k events/s. | Lost 20-30% of a real light signal. Never the default. | yes |
| sensor.stc_ms | STC time | 1..100 ms | How close in time two events must be to count as real. | 20 ms is the Clean view preset. | Longer keeps more noise. | no |
| sensor.afk | Anti-flicker | on, off | Removes 50-520 Hz light flicker in 4 x 4 pixel blocks. | Under the room lights it changed the rate by 0.5%. | Removes real flicker, and motion at those rates, too. | yes |
| sensor.afk_low_hz | Anti-flicker lowest | 50..520 Hz | The lowest flicker frequency removed. | 100 Hz for 50 Hz mains lights. | A wider band removes more real motion. | no |
| sensor.afk_high_hz | Anti-flicker highest | 50..520 Hz | The highest flicker frequency removed. | 520 Hz is the widest band. | A wider band removes more real motion. | no |
| sensor.afk_duty_pct | Anti-flicker duty | 1..100 % | How much of each flicker period must be lit to count as flicker. | 50% is the default. | Other values are not yet characterized. | no |
| sensor.afk_start | Anti-flicker start | 0..7 | How many flicker cycles before a block is filtered. | 6 is the default. | Not yet characterized. | no |
| sensor.afk_stop | Anti-flicker stop | 0..7 | How many quiet cycles before a block is let through again. | 4 is the default. | Not yet characterized. | no |
| sensor.afk_band_stop | Anti-flicker band | on, off | On removes the band. Off keeps only the band. | On is the default. | Not yet characterized. | no |
| sensor.erc | Rate limiter | on, off | Caps the events per second leaving the sensor. | At 20 M events/s it did not change a still scene. | Drops real events above the cap, by design. | yes |
| sensor.erc_kev_s | Rate cap | 0..100000 kev/s | The cap, in thousands of events per second, in steps of 5. | 20000 is 20 M events/s. | Lower drops more. | no |
| sensor.roi | Region of interest | on, off | Keeps only a rectangle of the picture. | The left half alone gave 0.72 M of 1.45 M events/s. | Pixels outside make no events. | yes |
| sensor.roi_x | Region left | 0..1279 px | Left edge of the rectangle. | 0 is the left of the picture. | none | no |
| sensor.roi_y | Region top | 0..719 px | Top edge of the rectangle. | 0 is the top of the picture. | none | no |
| sensor.roi_width | Region width | 1..1280 px | Width of the rectangle. | 640 is the left half. | none | no |
| sensor.roi_height | Region height | 1..720 px | Height of the rectangle. | 720 is the full height. | none | no |
| transport.batch_ms | Camera batching | 1, 2, 4 | How often the camera sends what it has. | 1 ms sends 1000 packets a second, with the same events as 4 ms. | Under a flood, 1 ms lowered the ceiling by 11%. | no |

## IMX636 presets

Every preset starts from Factory: it writes all six offsets, the STC filter, anti-flicker, the rate limiter, the region and the batching. A filter, region or offset set by hand before is cleared. The hot-pixel mask stays as it is.

| Key | Preset | What it sets | Measured, still scene | Earlier | Status |
|---|---|---|---|---|---|
| factory | Factory | every offset 0, every filter off, the region off, 4 ms batching | 1.50 M events/s | 1.4-2.0 M events/s (earlier runs) | the default |
| low_noise | Low noise | ON and OFF thresholds +15, every other setting as Factory | 0.16 M events/s | 0.14-0.17 M events/s; 94% of a real light signal kept (noise run) | experimental (still-scene characterized) |
| balanced | Balanced | ON and OFF thresholds +10, every other setting as Factory | 0.41 M events/s | 0.30 M events/s; 103% of a real light signal kept (noise run) | experimental (still-scene characterized) |
| low_latency | Low latency | Factory, with 1 ms batching | 1.49 M events/s; the camera sends every 1 ms instead of 4 ms | as Factory (earlier runs) | experimental (still-scene characterized) |
| clean_view | Clean view | Balanced, with STC keep 20 ms | 6.4 k events/s | 0.02 M events/s; lost about 20% of real light events (noise run) | experimental (still-scene characterized); drops events |

## GenX320 settings

Contrast settings are absolute codes for this sensor's driver.

| Key | Setting | Range | What it does | Example | Cost | Drops events |
|---|---|---|---|---|---|---|
| sensor.bias_diff | Reference (diff) | 41..51 | The level both thresholds are measured from. | 51 is the standard value. | Prophesee advises leaving it. | no |
| sensor.bias_diff_on | ON threshold | 24..78 | How much brighter a pixel must get to fire. | 25 is standard; higher gives fewer ON events. | Too high misses faint edges. | no |
| sensor.bias_diff_off | OFF threshold | 19..127 | How much darker a pixel must get to fire. | 28 is standard; higher gives fewer OFF events. | Too high misses faint edges. | no |
| sensor.bias_fo | Low-pass (fo) | 19..50 | How fast a light change can be seen. | 34 is standard; the Far preset uses 31. | Lower adds pixel latency (Prophesee). | no |
| sensor.bias_hpf | High-pass (hpf) | 0..127 | Ignores slow drifts in light. | 40 is the standard value. | Too high hides slow motion. | no |
| sensor.bias_refr | Refractory (refr) | 0..127 | Dead time after each event. | 10 is standard; the Far preset uses 0. | A shorter dead time gives more events per edge. | no |
| sensor.mask | Pixel mask | mask file, or none | Silences stuck pixels. Set it with Noise, Mute stuck pixels. | The mask learned by Learn noise. | The masked pixels are blind: their events are dropped on the sensor. | yes |
| sensor.stc | STC / trail filter | off, stc_cut_trail, stc_keep_trail, trail | Drops isolated events or the tail of a burst. | stc_keep_trail keeps the second event of a burst. | Drops real events too. Off by default. | yes |
| sensor.stc_ms | STC time | 1..100 ms | How close in time two events must be to count as real. | 10 ms is the default. | Longer keeps more noise. | no |
| sensor.afk | Anti-flicker | on, off | Removes 50-520 Hz light flicker. | Under flickering lamps or screens. | Removes the flicker GenX View measures, and motion at those rates. Off by default. | yes |
| sensor.afk_low_hz | Anti-flicker lowest | 50..520 Hz | The lowest flicker frequency removed. | 100 Hz for 50 Hz mains lights. | A wider band removes more real motion. | no |
| sensor.afk_high_hz | Anti-flicker highest | 50..520 Hz | The highest flicker frequency removed. | 520 Hz is the widest band. | A wider band removes more real motion. | no |
| sensor.afk_duty_pct | Anti-flicker duty | 1..100 % | How much of each flicker period must be lit to count as flicker. | 50% is the default. | Other values are not yet characterized. | no |
| sensor.afk_start | Anti-flicker start | 0..7 | How many flicker cycles before a block is filtered. | 6 is the default. | Not yet characterized. | no |
| sensor.afk_stop | Anti-flicker stop | 0..7 | How many quiet cycles before a block is let through again. | 4 is the default. | Not yet characterized. | no |
| sensor.afk_band_stop | Anti-flicker band | on, off | On removes the band. Off keeps only the band. | On is the default. | Not yet characterized. | no |
| sensor.erc | Rate limiter | on, off | Caps the events per second leaving the sensor. Set it in its row when the driver lists it. | 10000 kev/s is the default cap. | Drops real events above the cap, by design. | yes |
| sensor.erc_kev_s | Rate cap | 0..200000 kev/s | The cap, in thousands of events per second. | 10000 is 10 M events/s. | Lower drops more. | no |
| transport.v4l2_heap | Capture memory | set at camera start | Where the Pi keeps capture buffers. Set when the Studio starts. | vidbuf_cached is the default. | none | no |

## GenX320 presets

Factory restores the driver's default biases only. The STC filter, anti-flicker and the rate limiter stay as they are: set them off in their own rows. The pixel mask stays too: change it with Noise, then Mute stuck pixels. Standard and Far set the six biases only. A preset that needs a bias the driver does not list cannot be used.

| Key | Preset | What it sets | Measured, still scene | Earlier | Status |
|---|---|---|---|---|---|
| factory | Factory | the driver's default biases | not measured | none | the default |
| standard | Standard | diff 51, diff_on 25, diff_off 28, fo 34, hpf 40, refr 10 (Prophesee's default biases) | not measured | none | from the Pi Studio |
| far | Far | diff 45, diff_on 24, diff_off 28, fo 31, hpf 40, refr 0 | not measured | scored 615 against 340 on a far fan (Pi Studio) | from the Pi Studio |

## How to use the panel

- Open **Camera** in the left rail. The top shows the camera, its resolution and interface, and the events per second it sends now. Keep the scene still to read the still-scene noise.
- Click a preset to set several values at once. On the IMX636 every preset starts from Factory and clears the filters and the region; the mask stays. On the GenX320 Factory restores the biases only.
- Change one setting in its row and press Set. A refused value shows the reason, and nothing is written.
- "Now" shows what the sensor confirmed. A change it has not confirmed yet shows "pending"; a change whose write failed shows "unknown" and the reason.
- Each change adds a line to the history at the bottom. On the IMX636: the time, the sensor time, the value the camera read back, and whether it drops events. On the GenX320: the mask and anti-flicker state the sensor confirmed, and the packet it holds from. So every event can be traced to the settings it was made under.
- A setting marked **drops events** removes events on the sensor. They are never seen by the Studio or saved in a recording.
- **Compare cameras** shows the two cameras side by side.
