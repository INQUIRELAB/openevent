# The test gate

`PYO3_PYTHON=/usr/bin/python3 cargo xtask ci` is the acceptance gate. It runs every step, prints one
table, and exits with 1 when any step failed. This page says what each step
proves, what it does not prove, and how to read a run. The gate's code is
`xtask/src/main.rs`.

```bash
PYO3_PYTHON=/usr/bin/python3 cargo xtask ci [--quick] [--host-only] [--data-root <dir>] [--milestone <M>]
```

| Option | Effect |
|---|---|
| `--quick` | skip the mutation step; its row reads `NOT RUN` |
| `--host-only` | skip the cross-target builds and Miri; their rows read `NOT RUN` |
| `--data-root <dir>` | where the reference recordings are; with an explicit root, every declared external file must exist or the `fixtures` row fails. Without it, comparisons are labelled `NOT RUN` and pass |
| `--milestone <M>` | the obligations row fails unless milestone `M` is complete; default: milestone `A` |

An unknown option, or a missing value, stops the gate before any step with
exit code 2.

The gate runs on Linux only. On another system its first row fails with
"acceptance needs Linux". Use plain `cargo test` there while you develop.

## The steps

There are 13 rows, including one for each of the two T0 targets.

| Row | What it proves | What it does not prove |
|---|---|---|
| `host tests` | Every non-ignored Rust test of the workspace, including `apps/studio`, passes, each run alone in its own process with its own 120 s deadline, plus the AEDAT 4 reader's tests without its default features (its pure-Rust LZ4 path). Doctests pass within 300 s. A freshly built wheel is installed and its pytest suite runs (with its own deadline). | Ignored tests (the camera tests among them). A comparison whose reference file is missing: it skips itself and passes. Release-profile builds. Studio browser suites when a browser is absent (`NOT RUN`). OpenEB's Python bindings tests when OpenEB is not installed. |
| `T0 build <target>` | The seven portable crates (`clock`, `core`, `stream`, `evidence`, `evt`, `contract`, `filter-k`) build with no default features for `thumbv7em-none-eabihf` (a Cortex-M4F microcontroller) and `wasm32-unknown-unknown`. | That they run there: nothing is executed on either target. |
| `Miri soa_sink, Slot/term, EVT2` | The `soa_sink` test of `unievent-stream`, the `slot_miri` and `term_miri` tests of `unievent-session`, and one EVT2 decode through the plain loop of `unievent-evt` run clean under Miri, which detects undefined behaviour in unsafe code. Each has its own deadline (900 s). A missing or failed Miri produces a failure with installation guidance. | Any other unsafe code. |
| `examples` | All 61 classified binaries in the separate `docs/examples` crate build in debug mode. Every offline case runs and matches the current book transcript; external recordings run only with `--data-root`. | Hardware probes (`install_pi5_1`, `linux_live_1`) are compiled but reported `NOT RUN`. External cases are `NOT RUN` without a data root. |
| `fixtures` | Every file under `required` in `fixtures.toml` exists, and how many `external` reference files exist under the data root. | That the external comparisons ran, unless the row shows all of them present. |
| `I10 env reads` | Library and test code reads only the environment variables declared in `ENV_ALLOW`, each in its declared files, each with "no count effect". A stale declaration fails too. | Behavior a variable read by a dependency could change. |
| `I10 no OpenEB` | No package named like Metavision or OpenEB in the resolved dependency graph, native-link directives only from the build scripts listed in `LINK_ALLOW`, no `#[link]` attribute, no runtime library loading. | Builds with non-default features, or for other targets: the link check reads one host build with default features. |
| `I10 licences` | Every resolved dependency's licence is in the allowed set, including workspace packages. A workspace package with `publish = false` and no declared licence is reported as having no redistribution grant, but accepted. The row also checks the workspace `rust-version` against every locked dependency's declared minimum. | That the code runs on the declared minimum compiler: only the declarations are compared. |
| `speed` | Six decode paths (native whole file, native chunks, borrowed-payload chunks, Python whole file, Python chunks, whole file on 4 threads) are each at least 0.9x as fast as the baselines in `xtask/perf/baselines.toml`, relative to a fixed reference loop timed beside them in the same process. Every path delivers the same event count. | Speed on other hosts, Python versions or NumPy versions than the baselines name: the row passes and says `NOT RUN`. Slowdowns under 10%. Paths and files outside the fixed set. |
| `red registry` | Every ignored test of the conformance crate that fails is listed in `RED.toml` and fails at an assertion, and every listed test still fails. | Ignored tests outside the conformance crate. |
| `mutations` | Every planted defect in `MUTATIONS.toml` is caught by its test, at its registered assertion. | Defects nobody planted. |
| `obligations` | Every obligation in `OBLIGATIONS.toml` is well formed and bound to tests that exist and pass, and the chosen milestone is complete. | Obligations not written down yet. |

### Host tests

The step builds the test binaries with `cargo test --no-run`, lists each
binary's tests, and runs every non-ignored test on its own with
`--exact <name> --test-threads=1`. A hang therefore fails one test at its
deadline and cannot hide another one. Each test's output goes to
`target/gate-tests/test-<n>.log`, and a failure row names that file.

The step sets `EVENT_VISION_SDK_OPENEB_REF` to the data root for every test. That is
how the reference comparisons find the recordings.

Studio's Rust tests are included through workspace membership. The gate also
runs the file-mode browser suites when a supported browser is present.
Without one, it prints `NOT RUN` and the reason; that result is distinct
from a passing browser suite.

### Optional sanitizers

`cargo xtask sanitize` is a separate opt-in check; `ci` keeps its 13 rows.
It runs the unit and integration tests of `unievent-codec`, `unievent-lz4`,
`unievent-core`, `unievent-stream` and `unievent-session`, using nightly
Rust AddressSanitizer. Linux GNU x86_64 and aarch64 hosts need `gcc`, `g++`
and GCC's `libubsan` in addition to the nightly toolchain:

```bash
rustup toolchain install nightly
cargo xtask sanitize
```

The command uses an explicit host `--target` and a separate
`target/sanitize` directory (under `CARGO_TARGET_DIR` when set).
Rust builds use `-Zsanitizer=address`; GCC builds the bundled zstd and LZ4
with `-fsanitize=address,undefined -fno-sanitize-recover=all`. Linking
`libubsan` supplies the native undefined-behaviour checks. Both runtimes
stop on an error, and ASan also checks leaks. Each crate has a 900 s
deadline, every crate runs after another fails, and any failure exits 1.
Per-crate compiler and test output is saved in `target/sanitize/logs/`.

Rust nightly has no `-Zsanitizer=undefined`: UBSan covers the bundled C,
while ASan covers the selected Rust crates and their Rust dependencies.
This command uses the distributed standard library without
`-Zbuild-std`, so it checks accesses compiled in those crates; it does
not instrument the standard library itself. Rebuilding the standard library
is unnecessary for this SDK and FFI check. Miri remains the separate check
for aliasing, initialization and the session terminal pointer's lifetime.

ASan reserves terabytes of virtual address space for its shadow map.
A 16 GiB `ulimit -v` prevents even an empty ASan program from starting.
Launch this check from a shell without a hard virtual-memory limit; use a
resident-memory/process-tree monitor to limit physical memory instead.
The check exercises host tests and bundled codecs; camera drivers, Python
buffers, ignored hardware tests and the aarch64 NEON path require their
own runs on the relevant target.

### Book examples

The examples crate declares its own workspace, so the host workspace's
`cargo test` does not build it. The `examples` row always runs
`cargo build --manifest-path docs/examples/Cargo.toml --bins`, including
with `--quick` and `--host-only`. It uses debug artifacts in the workspace's
`target` directory to share the host gate's compiled dependencies.

For a focused check, use the same checker on its own:

```bash
cargo xtask examples
cargo xtask examples --data-root <data-root>
```

`docs/examples/CHECKS.toml` classifies every binary declared by Cargo. An
unclassified new binary, a stale classification or a duplicate case fails
the check. Add its offline invocation and the book page's text-block
indices when adding an example. The gate never replays shell snippets.

Every runnable case must exit **0**, the successful exits checked in the
book command inventory. A nonzero exit or a 120 s deadline is a failure.
Each case runs in its own process from the repository root, writes only
its designated output folder, and saves the captured output and expected
book text under `target/gate-examples/<case>/`. Unexpected stderr joins
the captured output and therefore fails the transcript comparison. The
Cargo build log is `target/gate-examples/build.log`.

Repository fixtures and inputs constructed by an example run without
external data. `read_dat` needs an external DAT recording: there is no DAT
file in the repository; `read_dat_2` constructs its own small DAT inputs.
External cases require `--data-root`, and every requested case must
succeed when it is supplied. Without it, each omitted case is printed
`NOT RUN`. `install_pi5_1` and `linux_live_1` open camera, heap or I2C nodes;
the gate builds them but never runs them, so it records no exit result for
either hardware probe.

Expected output comes from the **current book**, never from an output
snapshot recorded by the checker. Text compares literally, including
counts, losses, ordering, tails and verdicts, with these specific rules:

- `completion_3`: replace only the path-and-metadata-derived 16-digit
  acquisition identity named by the book.
- `replay_1`: replace only the two elapsed millisecond fields.
- `record_1`: replace only the measured disk rate and recovered file byte
  lengths. `read_archive_2`: replace only the archive length, strict-mode
  cut offset, salvage byte-range endpoints and decode-budget byte need.
  `rust_api_12`: replace only the archive length. These fields depend on
  the disk rate persisted in the archive. Record counts, recovered packet
  counts, losses and recovery verdicts still compare literally.
- `live_camera_1`: replace the sequence where each transaction becomes
  `Confirmed(1)`. The second boot stops as soon as confirmation arrives,
  so its acquired frame count also varies with that timing. Before replacing
  that count, its stopping-byte bound and its final committed sequence,
  require 1 to 30 acquired frames (the fake device fails after 30),
  exactly 8 withheld bytes per acquired frame and final seq
  `36 + frames`. Event losses, restart losses and the first boot's 30 frames
  still compare literally.
- `unattended_1`: the book identifies viewer connections, the final boot's
  frame count and the packet total as dependent on timing. Before replacing
  them and the final committed sequence, require 119 to 199 final-boot
  frames (the stop follows packet 120; the finite fixture has 199 frames),
  packet total `188 + frames` and final seq `190 + frames`. Require a
  positive viewer count bounded by the 120 s deadline and 200 ms connect
  cycle. The three failed boots' 60 frames each, all event losses, three
  restart losses, and the viewers' ordering checks still compare literally.
- `configuration_1`: expand its explicit 33-row abbreviation from the
  complete settings table on the same book page. `configuration_2`:
  require exactly 29 syntactically valid origin lines where the book
  abbreviates them, and ignore the single trailing space on otherwise
  empty canonical-text lines (`  | `).
- `contract_wire_1` on `raw.bin`: compare the contiguous excerpt that the
  book identifies as the output from offset 80 through the CRC lines.

`record_1` budgets one display credit per frame of the finite fixture,
clamped to 64 through 256 credits so the display, recorder and capture
reserve fit the 1024-slot session. This lets its zero-loss transcript hold
when the display thread is scheduled late; the checker does not normalize
away display losses.

Its archive summary reports `unrecorded` as the sum of the recorder branch's
unwritten packets and the archive lane's lost packets. A write failure can
change that split with scheduling. The example uses checked arithmetic and
requires `written + unrecorded == Health.admitted`; the transcript compares
these archive-wide counts, the real archive-lane ending reason, display
losses and recovered-prefix verdicts literally.

Every replaced numeric field must still contain decimal digits. A changed
stable field fails; any new normalization requires a code change in
`xtask/src/examples.rs` and an explanation here.

### Speed

The row times six paths on up to four small recordings: the GenX320
backend's `hand_wave2_slice.raw` fixture (EVT 2.1, 96 KiB, always), and
with `--data-root`
`data/sparklers.raw` and `data/200_jets_at_200hz.raw` (EVT 2.0) and
`out_extra/dat/sparklers_cd.dat` (DAT). The borrowed-payload path is RAW
only. It builds `unievent-perf` and the wheel in the release profile, into
`target/release` and a separate `target/perf-python` environment, so the
wheel-test environment keeps its debug wheel.

A busy box slows everything, so the row never judges an absolute time.
Each path is timed between two runs of a fixed reference loop, written in
`crates/unievent-perf` and `xtask/perf/py_perf.py` and never calling the
SDK, on the same bytes in the same process: a scalar word loop for the
native paths (on 4 threads for the 4-thread path), a NumPy loop for the
Python ones, which run pinned to one core. A round's ratio is the mean
reference time over the path's time. Each timed sample repeats its call
for at least 0.1 s. Each of the 15 rounds is a fresh process (a refresh takes
the median of 9), because a process can land in a slower or faster state
(memory placement, page-cache node) that holds for its whole life.

A path fails when the median of its 15 ratios, divided by its baseline, is
under 0.9, or when more than half of its rounds are. A path that passes with
some rounds under 0.9 is printed `dips`. A path with no baseline, or a
baseline with no measurement while the data root is given, fails.

The measurement takes about a minute and a half on a Linux x86-64 workstation; the release builds
dominate the row's time on a cold `target`. Run the row alone with:

```bash
PYO3_PYTHON=/usr/bin/python3 cargo xtask perf --data-root <data-root>
```

#### Refreshing the baselines

The ratios depend on the CPU, the Python version and the NumPy version,
which `baselines.toml` names with the commit it was measured on. On any
other host the row is reported as `NOT RUN`, a state of its own that is not a
pass (`cargo xtask perf` exits 2). To record new baselines, on an idle
box, from a clean checkout of the commit whose speed is the reference
(`--refresh` refuses a commit that is not `HEAD`):

```bash
PYO3_PYTHON=/usr/bin/python3 cargo xtask perf --data-root <data-root> --refresh <commit>
```

This rewrites `xtask/perf/baselines.toml`. Commit it on its own, with the
measured commit in the message. Refresh only after a speed change you mean
to keep, never to make a slowdown pass. A refresh keeps the NumPy version
the file pins; to move it, edit `numpy` in the file before the refresh.

### Fixtures

`fixtures.toml` has two lists:

- `required`: files in the repository. A missing one always fails.
- `external`: reference data under one root, outside the repository: the
  OpenEB decodes of the Prophesee samples, the iniVation AEDAT 4 samples, the
  HDF5 copies and others. A missing one is listed as `NOT RUN`. With an
  explicit `--data-root`, every declared external file must exist or the row
  fails. Without `--data-root`, all comparisons are labelled `NOT RUN` and
  pass.

The `required` list includes Studio's bundled RAW fixture. Duplicate entries
are rejected.

### Red registry

A red test is a `today_*` test you expect to fail on today's code, written
before the fix. It carries `#[ignore = "red until ..."]` and an entry in
`crates/unievent-conformance/RED.toml`. The gate runs the ignored tests and
fails when:

- a listed test passes: drop its `#[ignore]` and its entry;
- an unlisted ignored test fails;
- a listed test fails anywhere but at an `assert*!` macro in the
  conformance crate, for example at an `unwrap`.

An empty registry is written `red = []`; the gate still checks for
unregistered failing ignored tests.

### Mutations

Each entry of `crates/unievent-conformance/MUTATIONS.toml` plants one defect
and names the test that must catch it. This one is from the backend harness
tests:

```toml
{ test = "source_harness::today_b2_sources_pass_the_harness", file = "crates/unievent-backend-replay/src/lib.rs", old = "ticks, Some(start as u64))", new = "ticks, Some(start as u64 + 1))", at = "\"replay {mode:?}, {name}: {r:?}\"" },
```

It moves every replay packet's source offset one byte on, and
`today_b2_sources_pass_the_harness` must fail at the assertion whose line
holds the `at` text.

The step copies the workspace to `target/mutants/ws`, so your tree is never
edited, and builds the copy into its own target directory. Then:

1. It runs every `plant_*` test and every passing `today_*` test on the
   unchanged copy. Each must pass. Without `--data-root`, the runner
   excludes the fixture-dependent comparison test and reports its omitted
   plants as `PARTIAL … NOT RUN`. An entry with `isa = "avx2"` or
   `isa = "avx512"` plants code that runs only with that instruction set;
   on a host without it the entry is neither caught nor missed but listed,
   with its count, as `NOT RUN`. The gate of record runs on an AVX-512 host.
2. Each of those tests needs at least one entry, and each entry must name
   one of those tests.
3. For each entry alone, it replaces `old`, which must occur exactly once in
   `file` (by default the test's own file), with `new`, rebuilds, and runs
   the one test. The test must fail by a panic at the registered assertion:
   the last `assert*!` macro at or before the line that holds the `at` text.
   That text must appear on exactly one line of the test file.
4. It puts the file back before the next entry.

An entry is refused when `old` lies inside a `#[test]` function body. A
`today_*` entry is also refused when it plants in the test's own file or in
a `src/truth.rs` or `src/fake.rs`. A defect in a code test goes into the
code, never into the oracle that judges it. A test that runs past 300 s
counts as failed. An entry can use `test_file` to name a specific source
file and `python_test` for a Python check.

Most entries test the conformance crate. An entry with `package = "..."`
can name another workspace package, including the AEDAT 4 reader, the
Python bindings and the gate's own tests.

Two registrations cover the example checker itself. Removing
`VerifiedEmptyTail` from the known causes in `cause_codes_1` must make its
focused run exit with the "unknown cause VerifiedEmptyTail" message
(`Cause` is `#[non_exhaustive]`, so the example cannot list its variants
without a fallback arm). Changing the
`events_aos_1` printed label must make its focused run disagree with the
current book. Both probes call the same checker used by the public command
and the `examples` row. Each plant must fail at its own registered test
assertion; an unrelated build or infrastructure error fails a separate
assertion and does not count as a catch.

### Obligations

`OBLIGATIONS.toml` registers the invariant obligations, one entry per
part, with their class (red, green, missing interface, xtask, not modeled,
acceptance), invariant, due milestone and the tests that prove them. The
row fails when an id repeats, when a test is bound to two parts or cannot
prove its part, or when a part due at the chosen milestone has a test that
is missing, ignored or failing.

Milestones run `A`, `B0` to `B7`, then `C`, `D`, `E`, `F1` to `F4`. A
milestone is complete when every part due at it, and at each milestone it
requires, has passing tests. The row lists which milestones are complete.

## Four kinds of run

### 1. The portable gate

Run on any Linux machine, with no lab data and no mutations. The walkthrough
in [Contributing](index.md#3-the-gate) gives its command. It proves the code
and the registries, minus the reference comparisons and the mutations.

### 2. The full fixture run

With reference recordings under `--data-root`, a missing reference
file fails the gate:

```bash
PYO3_PYTHON=/usr/bin/python3 cargo xtask ci --quick --data-root <data-root>
```

The `fixtures` detail reports the number of required repository fixtures
and external files found under that root. Read the current host-test and
wheel summaries for the actual test and skip counts. A missing required
external file makes the `fixtures` row fail and the gate exit 1. The
camera opt-in remains a separate hardware check.

### 3. The mutation run

The full gate, without `--quick`. This is the run that accepts a change,
together with a complete fixture root. Omitting `--data-root` can pass
while reporting comparisons `NOT RUN` and mutation coverage `PARTIAL`. The
full-fixture command is:

```bash
PYO3_PYTHON=/usr/bin/python3 cargo xtask ci --data-root <data-root>
```

The `mutations` detail reports how many runnable plants were caught and
which registered assertions caught them. Check that the caught count
equals the runnable count and that no coverage is marked `PARTIAL`.

The mutation step prints one `caught <test> at <at text>` line per entry as
it goes, so a long run shows its progress.

Read the obligations row too. A milestone can have every baseline
obligation met while its acceptance checks remain pending. A green gate at
milestone `A` does not certify later milestones.

### 4. The hardware run

The gate never touches a camera. The tests that need the GenX320 are
`#[ignore]`d in `crates/unievent-backend-genx320/tests/live.rs`, so neither
the host-test row nor the red registry runs them. Run them on the board,
one at a time:

```bash
cargo test --release -p unievent-backend-genx320 --test live -- --ignored --test-threads=1 --nocapture live_harness
```

| Test | Needs |
|---|---|
| `live_harness` | the GenX320 |
| `live_partial_apply` | the GenX320 |
| `live_stimulus_count` | the GenX320 |
| `live_quiet_cadence` | the GenX320 with its lens covered |
| `live_cable_pull` | the GenX320 and a person to pull its cable |

Each needs Linux, the sensor driver loaded, `/dev/video0`, `/dev/i2c-10` and
a usable `vidbuf_cached` DMA heap. `scripts/live_checks_pi.sh` runs the
command-line live checks (`event-vision-sdk bench` and `event-vision-sdk capture`, with
injected stalls and drops). If another camera viewer service is running on the
board, stop it before running live checks so `/dev/video0` is free.

A hardware run is evidence for the tree it ran on, so record that tree with
the result. The recorded Pi runs nearest this head ran on 2026-10-21 on a
pre-release tree, before the final fixes were merged. They are:

- **Clearing proof** (01:57 to 05:30 CDT): 1,000,000 frames with host
  clearing on, in five segments of 200,000, each with 0 violations; and a
  control run of 100,000 frames without the end-of-access cache sync, which
  the same check caught with 279,052 violations.
- **One hour unattended** (05:31 to 06:31 CDT): 3,601 s with 2 forced
  device errors and a viewer reconnecting every 5 minutes. 2
  restarts, 899,570 packets admitted, 2 source losses (one per restart),
  0 losses on the ledger lane, 0 out of order, 3 boots.

Those measurements describe that earlier tree. They have not been
rerun for the current workspace; they do not verify its hardware behavior.
