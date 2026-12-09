# Configuration

A **profile** is a TOML file that names a backend and the settings you want
for it. The `unievent-profile` crate checks it against the device's table of
settings and turns it into one validated configuration, a `Resolved`, with a
record of where each value came from and a hash of the values. This page
specifies the file, every GenX320 setting with its range and default, and what
in the SDK actually applies each setting.

Read this first: **resolving a profile applies nothing.** `unievent-profile`
validates and records. It opens no device.

| Consumer | What it takes from a profile |
|---|---|
| `event-vision-sdk capture` / `bench --secs` / `latency --profile FILE` | Only `transport.v4l2_heap`, the DMA heap behind the capture buffers. Any other setting supplied explicitly by the profile is rejected |
| The GenX320 backend | Nothing from a profile. A running backend changes `sensor.stc` and `sensor.stc_ms` only, when you call `Control::configure` yourself |
| `Resolved::filter_chain` | Builds the ROI, mask and background-activity filter description for `unievent-filter-k`. You run the filters |
| The Python package | Does not use profiles |

Biases, anti-flicker (AFK), event-rate control (ERC) and the sensor mask are in
the table so a profile can record them, but no SDK code writes them to the
sensor.

## The file

```toml
schema_version = 1          # required; the only supported value is the integer 1
name = "lab"                # optional text, default ""

[device]
backend = "genx320"         # required; must equal the table's backend

[sensor]                    # optional settings, each `key = value`
preset = "far"              # optional: a named set of bias values
preset_version = 1          # optional: needs `preset`; default is the highest version
bias_fo = 33
stc = "trail"
stc_ms = 20

[transport]
v4l2_heap = "vidbuf_cached"

[[pipeline]]                # optional software stages, in this order: roi, mask, baf
stage = "roi"
x = 40
width = 200
```

Rules the resolver applies, in this order:

1. The text must parse as TOML (`Error::Parse`).
2. `schema_version` must be the integer 1 (`Schema`; `Missing` when absent).
3. `[device]` must exist with `backend` equal to the table's (`Backend`), and
   no other key (`Absent`).
4. Every other top-level table is a settings section. Each `section.key` must
   be a row of the table (`Absent`), with the right TOML type (`Type`): no
   conversion between integers, strings and booleans.
5. Each setting's value comes from the profile if given, else from the preset,
   else from the table's default. The origin is kept: `profile`, `preset` or
   `default`.
6. Integers must be in range (`Range`), choices must match exactly, case
   included (`Choice`).
7. Declared pairs must be ordered: `sensor.afk_low_hz` at most
   `sensor.afk_high_hz` (`Order`).
8. Stages must be known (`Absent`), in `roi`, `mask`, `baf` order, each at most
   once (`StageOrder`). Their parameters follow the same type and range rules.
   Omitted parameters take their defaults.
9. The ROI must fit the sensor (`RoiOutside`), and the BAF parameters must pass
   the filter's own check (`Filter`).

An empty unknown table, such as `[extra]` with nothing in it, is ignored. A
non-table top-level key, such as `foo = 1`, is refused `Absent`.

## GenX320 settings

The table is `unievent_profile::genx320()`: backend `genx320`, geometry
320 x 320, defaults revision 1. This table is generated from it by
`configuration_1` below. "Takes effect" and "Confirmed by" are what the table
declares; they describe intent and do not make anything happen. "Backend
facility" says whether the running GenX320 backend can change the setting.

| Key | Accepts | Default | Takes effect | Confirmed by | Backend facility |
|---|---|---|---|---|---|
| `sensor.bias_diff` | 41..=51 | 51 | live | readback | no |
| `sensor.bias_diff_on` | 24..=78 | 25 | live | readback | no |
| `sensor.bias_diff_off` | 19..=127 | 28 | live | readback | no |
| `sensor.bias_fo` | 19..=50 | 34 | live | readback | no |
| `sensor.bias_hpf` | 0..=127 | 40 | live | readback | no |
| `sensor.bias_refr` | 0..=127 | 10 | live | readback | no |
| `sensor.mask` | mask, or "" for none | "" | live | unconfirmed | no |
| `sensor.stc` | off, stc_cut_trail, stc_keep_trail, trail | "off" | live | readback | yes |
| `sensor.stc_ms` | 1..=100 ms | 10 | live | readback | yes |
| `sensor.afk` | bool | false | live | readback | no |
| `sensor.afk_low_hz` | 50..=520 Hz | 50 | live | readback | no |
| `sensor.afk_high_hz` | 50..=520 Hz | 520 | live | readback | no |
| `sensor.afk_duty_pct` | 1..=100 % | 50 | live | readback | no |
| `sensor.afk_start` | 0..=7 | 6 | live | readback | no |
| `sensor.afk_stop` | 0..=7 | 4 | live | readback | no |
| `sensor.afk_band_stop` | bool | true | live | readback | no |
| `sensor.erc` | bool | false | live | readback | no |
| `sensor.erc_kev_s` | 0..=200000 kev/s | 10000 | live | readback | no |
| `transport.v4l2_heap` | name under /dev/dma_heap, or a path | "vidbuf_cached" | device restart | unconfirmed | no |
| `pipeline.roi.x` | 0..=319 px | 0 | stage restart | unconfirmed | no |
| `pipeline.roi.y` | 0..=319 px | 0 | stage restart | unconfirmed | no |
| `pipeline.roi.width` | 1..=320 px | 320 | stage restart | unconfirmed | no |
| `pipeline.roi.height` | 1..=320 px | 320 | stage restart | unconfirmed | no |
| `pipeline.mask.file` | mask | "hot_gt50" | live | unconfirmed | no |
| `pipeline.baf.neighbourhood` | cross, block | "block" | live | unconfirmed | no |
| `pipeline.baf.min_support` | 1..=8 | 1 | live | unconfirmed | no |
| `pipeline.baf.window` | fixed, adaptive | "adaptive" | live | unconfirmed | no |
| `pipeline.baf.dt_us` | 0..=1073741823 us | 50000 | live | unconfirmed | no |
| `pipeline.baf.period_us` | 1..=4294967295 us | 1000000 | live | unconfirmed | no |
| `pipeline.baf.history` | 1..=16 | 10 | live | unconfirmed | no |
| `pipeline.baf.k_us` | 1..=4294967295 us | 50000 | live | unconfirmed | no |
| `pipeline.baf.dt_min_us` | 0..=1073741823 us | 5000 | live | unconfirmed | no |
| `pipeline.baf.dt_max_us` | 0..=1073741823 us | 50000 | live | unconfirmed | no |

Notes on the table:

- Bias values and AFK thresholds are dimensionless control codes. `kev/s` is
  thousands of events per second.
- `sensor.erc_kev_s` accepts every integer in range. The device conversion its
  source describes (steps of 10 kev/s) is not performed here.
- An off switch does not skip the checks on its numbers: `afk = false` with
  `afk_low_hz = 600` is still refused.
- `pipeline.baf.min_support` allows 1 to 8, but with `neighbourhood = "cross"`
  only 1 to 4 pass the filter's check (`Filter(Support { .. })`).
- Every BAF parameter is checked even when the chosen window does not use it.
  `dt_min_us` at most `dt_max_us` is checked only for the adaptive window.
- `transport.v4l2_heap`: a name is joined to `/dev/dma_heap`; a path starting
  with `/` is kept. Empty segments and `.` are removed, `..` and empty
  names are refused. A full path under the default directory is reduced to
  its name. The heap's existence is not checked.
- A mask value is a name. `resolve` cannot read files: a nonempty mask name
  needs `resolve_with` and a callback that returns the file's bytes, which are
  hashed with SHA-256 and dropped. A recorded `{ name, sha256 }` table is
  accepted without the bytes. `pipeline.mask.file` has a default name, so a
  `mask` stage with no `file` still needs the bytes of `hot_gt50`.

**Presets.** `standard` and `far`, both version 1, set the six biases:

| Preset | `bias_diff` | `bias_diff_on` | `bias_diff_off` | `bias_fo` | `bias_hpf` | `bias_refr` |
|---|---|---|---|---|---|---|
| `standard` | 51 | 25 | 28 | 34 | 40 | 10 |
| `far` | 45 | 24 | 28 | 31 | 40 | 0 |

A value you set explicitly wins over the preset. Presets enable no stages.

**Recorder ceilings.** The table also carries rate ceilings for recording:
250 frames/s and 96,000,000 bytes/s. The JSON evidence ceiling has no value.
They are copied into every `Resolved` and are outside its hash and canonical
text.

## What a running backend can change

The GenX320 backend declares two facilities, both confirmed by reading the
registers back (`Exact`) and applied over an interval (`Interval`):

| Facility | Value bytes | Accepted |
|---|---|---|
| `sensor.stc` | the mode's UTF-8 name, such as `b"trail"` | `off`, `stc_cut_trail`, `stc_keep_trail`, `trail` |
| `sensor.stc_ms` | a u32 little-endian | 1 to 100 |

The constants are `unievent_backend_genx320::tx::STC` and `tx::STC_MS`. A
request runs as one transaction, and its Config record reports the requested
and effective values and the outcome; see
[Runtime errors](errors-runtime.md#configuration-requests). Nothing is
confirmed at the start of a boot: data carry `Transition(0)` until a
transaction concludes. The sensor forgets its registers between streams, so
after a restart the backend replays all accepted configuration requests from
the previous boot's history. The backend's request state starts at `off`
and 10 ms (`tx::Stc::default`), the table's defaults.

## Canonical text and the hash

`Resolved::to_toml()` writes every setting and stage parameter explicitly,
with the preset's name and version, a `[provenance]` table with the defaults
revision, the preset's source text, the hash, and the origin of every value.
Reading that text back gives the same `Resolved` and the same hash. If a
setting in it is edited by hand, the recorded hash no longer matches and the
read fails with `Error::Hash`.

`Resolved::hash()` is a SHA-256 over the backend name, every setting key and
typed value in table order, and the stages with their parameters in profile
order. A mask contributes its digest, not its name. These are **not** in the
hash: the profile name, origins, the preset's name and metadata, the defaults
revision, the geometry and the ceilings. Two profiles that reach the same
values by different routes (a preset, or the same numbers typed out) have the
same hash. The hash identifies values. It is not a signature.

Reading a canonical file still checks it against the current table. A later
table with other ranges, rows or stages can refuse an old file, and a changed
row order changes the hash.

## Requested against effective

`unievent_profile::Session` keeps a request beside what was observed:
`Session::new(requested, &device, read)` calls `read(key)` for each setting the
table declares confirmable (`readback` or `effect probe`). A `None` makes the
setting unconfirmed. `disagreements()` lists the settings whose observed value
differs from the request, with no tolerance. `to_toml()` appends an
`[effective]` table, and `Session::parse` reads it back and checks the lists.
The caller supplies the observations: this type reads no device.

## Examples

### The settings table

```rust,ignore
{{#include ../../examples/src/configuration_1.rs}}
```

Source: `docs/examples/src/configuration_1.rs`. It prints the table above, then:

```bash
cargo run --manifest-path docs/examples/Cargo.toml --release --bin configuration_1
```

```text
backend "genx320", geometry (320, 320), defaults_version 1

| Key | Accepts | Default | Takes effect | Confirmed by | Backend facility |
|---|---|---|---|---|---|
...the 33 rows above...

ordered pairs (low <= high): [("sensor.afk_low_hz", "sensor.afk_high_hz")]
preset "standard" version 1: ["sensor.bias_diff=51", "sensor.bias_diff_on=25", "sensor.bias_diff_off=28", "sensor.bias_fo=34", "sensor.bias_hpf=40", "sensor.bias_refr=10"]
preset "far" version 1: ["sensor.bias_diff=45", "sensor.bias_diff_on=24", "sensor.bias_diff_off=28", "sensor.bias_fo=31", "sensor.bias_hpf=40", "sensor.bias_refr=0"]
ceilings: frame Some(250) frames/s, byte Some(96000000) bytes/s, evidence None JSON bytes/s
backend facilities: [("sensor.stc", Exact, Interval), ("sensor.stc_ms", Exact, Interval)]
```

### A minimal profile, a round trip, a disagreement and the refusals

```rust,ignore
{{#include ../../examples/src/configuration_2.rs}}
```

Source: `docs/examples/src/configuration_2.rs`.

```bash
cargo run --manifest-path docs/examples/Cargo.toml --release --bin configuration_2
```

Output (the canonical text's 32 origin lines are shortened to 3 here):

```text
1. The minimal profile:
  name "", preset None, pipeline stages 0
  sensor.stc = Some(Text("off")), sensor.stc_ms = Some(Int(10)), heap = "vidbuf_cached"
  equal to Resolved::defaults: true
  hash d1b87d7296e7e85c356cba8f85c43cce13de6fd88e16211fe987916e753cf079
2. A profile with a preset, an explicit value and two stages:
  sensor.bias_diff = Int(45) from the preset
  sensor.bias_fo = Int(33) from the profile
  sensor.stc_ms = Int(20) from the profile
  sensor.afk = Bool(false) from the default
  filter chain: roi Roi { x: 40, y: 0, width: 200, height: 320 }, mask None, baf Some(Baf { neighbourhood: Block, min_support: 1, window: Fixed { dt: 2000 } })
3. The canonical text, and reading it back:
  | schema_version = 1
  | name = "lab"
  |
  | [device]
  | backend = "genx320"
  |
  | [sensor]
  | preset = "far"
  | preset_version = 1
  | bias_diff = 45
  | bias_diff_on = 24
  | bias_diff_off = 28
  | bias_fo = 33
  | bias_hpf = 40
  | bias_refr = 0
  | mask = ""
  | stc = "trail"
  | stc_ms = 20
  | afk = false
  | afk_low_hz = 50
  | afk_high_hz = 520
  | afk_duty_pct = 50
  | afk_start = 6
  | afk_stop = 4
  | afk_band_stop = true
  | erc = false
  | erc_kev_s = 10000
  |
  | [transport]
  | v4l2_heap = "vidbuf_cached"
  |
  | [[pipeline]]
  | stage = "roi"
  | x = 40
  | y = 0
  | width = 200
  | height = 320
  |
  | [[pipeline]]
  | stage = "baf"
  | neighbourhood = "block"
  | min_support = 1
  | window = "fixed"
  | dt_us = 2000
  | period_us = 1000000
  | history = 10
  | k_us = 50000
  | dt_min_us = 5000
  | dt_max_us = 50000
  |
  | [provenance]
  | defaults_version = 1
  | preset_source = 'server.py SENS["far"]: fan_clear from the limits run (far-fan score 615 vs 340 at default)'
  | hash = "834e1d61565833c7aebb53effcb793b5cfac640148a1473788ac3ad8a535f556"
  |
  | [provenance.origins]
  | "sensor.bias_diff" = "preset"
  | "sensor.bias_diff_on" = "preset"
  | "sensor.bias_diff_off" = "preset"
  | ...29 more origin lines...
  read back equal: true, same hash: true
  one value edited by hand: Some(Hash { recorded: "834e1d61565833c7aebb53effcb793b5cfac640148a1473788ac3ad8a535f556", computed: "ebce957690bfab7495b4911b4c4856cfbda4a08af898897a2e6dd253cb782b12" })
4. Requested against effective (a caller-supplied reading):
  sensor.stc: requested Text("trail"), observed Value(Text("trail"))
  sensor.stc_ms: requested Int(20), observed Value(Int(19))
  disagreements: ["sensor.stc_ms"]
  unconfirmed: 17 of 19
  | [effective]
  | unconfirmed = ["sensor.bias_diff", "sensor.bias_diff_on", "sensor.bias_diff_off", "sensor.bias_fo", "sensor.bias_hpf", "sensor.bias_refr", "sensor.mask", "sensor.afk", "sensor.afk_low_hz", "sensor.afk_high_hz", "sensor.afk_duty_pct", "sensor.afk_start", "sensor.afk_stop", "sensor.afk_band_stop", "sensor.erc", "sensor.erc_kev_s", "transport.v4l2_heap"]
  | disagree = ["sensor.stc_ms"]
  |
  | [effective.values]
  | "sensor.stc" = "trail"
  | "sensor.stc_ms" = 19
  parsed back equal: true
5. What resolution refuses:
  schema_version = 2       Some(Schema { found: "2" })
  no [device]              Some(Missing { key: "device.backend" })
  other backend            Some(Backend { requested: "imx636", device: "genx320" })
  unknown key              Some(Absent { key: "sensor.gain" })
  string for an integer    Some(Type { key: "sensor.stc_ms", expected: "integer" })
  out of range             Some(Range { key: "sensor.stc_ms", value: 101, min: 1, max: 100 })
  unknown choice           Some(Choice { key: "sensor.stc", value: "Trail", choices: ["off", "stc_cut_trail", "stc_keep_trail", "trail"] })
  unknown preset           Some(Preset { name: "night" })
  version without preset   Some(Missing { key: "sensor.preset" })
  low above high           Some(Order { low: "sensor.afk_low_hz", high: "sensor.afk_high_hz" })
  stages out of order      Some(StageOrder { stage: "roi" })
  unknown stage            Some(Absent { key: "pipeline.median" })
  roi past the edge        Some(RoiOutside { roi: Roi { x: 300, y: 0, width: 40, height: 320 }, geometry: (320, 320) })
  cross support 5          Some(Filter(Support { min_support: 5, neighbours: 4 }))
  mask without bytes       Some(MaskUnbound { key: "pipeline.mask.file", name: "hot_gt50" })
  heap path with ..        Some(Type { key: "transport.v4l2_heap", expected: "a device name or path, without `..`" })
  not TOML                 Some(Parse("string values must be quoted, expected literal string"))
  mask with bytes          Ok: true
  ignored: an empty unknown table [extra] -> Ok(true)
```

How to read it:

- Part 2: `bias_diff` came from the `far` preset, `bias_fo` from the profile,
  which overrode the preset's 31, and `afk` from the table's default.
- Part 3 is the record of the request. It lists all 19 settings, even the ones
  the profile never named.
- Part 4 is the requested/effective disagreement: the request said 20 ms, the
  reading said 19 ms, and the session lists `sensor.stc_ms` under `disagree`.
  The 17 settings the reader did not return stay `unconfirmed`, and are never
  counted as agreeing.
- `Error` implements `Display` and `std::error::Error`. `Display` prints
  a human-readable message; `source()` forwards the inner error for the
  `Filter` variant.

## Errors

Every variant of `unievent_profile::Error`. A key names the setting
(`sensor.stc_ms`), the stage parameter (`pipeline.baf.history`) or, before a
stage has a name, its index (`pipeline.0.stage`).

| Variant | When |
|---|---|
| `Parse(msg)` | The text is not TOML, or serialization failed |
| `Missing { key }` | A required field is absent: `schema_version`, `device.backend`, a stage's `stage`, `sensor.preset` when `preset_version` is given, a nonoptional mask, or a provenance field of a canonical file |
| `Schema { found }` | `schema_version` is not the integer 1 |
| `Backend { requested, device }` | `device.backend` differs from the table's |
| `Absent { key }` | An unknown setting, `[device]` field, stage, stage parameter or provenance field |
| `Type { key, expected }` | Wrong TOML type, a heap path with `..` or empty, or a malformed mask value |
| `Range { key, value, min, max }` | An integer outside its inclusive range |
| `Choice { key, value, choices }` | Text not among the choices (case-sensitive) |
| `Preset { name }` | No preset of that name |
| `PresetVersion { name, version }` | The preset exists, but not in that version, or the version is outside `u32` |
| `StageOrder { stage }` | A stage repeated or out of `roi`, `mask`, `baf` order; names the later stage of the first bad pair |
| `Hash { recorded, computed }` | A canonical file's recorded hash differs from the hash of its values |
| `Unverified { key }` | A nondefault value for a row marked unverified (no GenX320 row is), or `Ceilings::require` on a ceiling with no value (`ceiling.evidence` for the GenX320) |
| `Order { low, high }` | `low` is greater than `high` |
| `MaskUnbound { key, name }` | A mask name with no recorded digest, and the callback returned no bytes |
| `MaskDigest { key, name }` | The callback's bytes do not match the recorded digest |
| `RoiOutside { roi, geometry }` | The ROI is empty or extends past the sensor |
| `Filter(e)` | The BAF parameters fail `unievent-filter-k`'s check |
| `Evidence { key }` | `Session::parse`: an effective value for an unknown or unconfirmable setting, or `disagree` / `unconfirmed` lists that do not match the values |

## See also

- [Command line](cli.md) for `--profile`.
- [Filtering events](../guides/filters.md) for running the chain a profile
  describes.
- [Live camera](../guides/live-camera.md) for configuration requests on a
  running backend.
