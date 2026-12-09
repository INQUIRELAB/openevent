# Contributing

This page takes you from a fresh checkout to a change the gate accepts. It
covers the toolchain, the fast test loop, the gate, and what a review checks.
The gate itself is on [The test gate](test-gate.md). A new data source has
its own rules on [Adding a backend](backend.md). Shipping is on
[Release](release.md).

OpenEvent is licensed under the Apache License 2.0. Contributions are
accepted under the same license. [Release](release.md) is the runbook for
publishing to crates.io and PyPI.

## What you need

| Tool | Why |
|---|---|
| Rust stable, 1.91 or newer | build and test; the workspace declares `rust-version = "1.91.0"`, and the gate checks the declaration against every locked dependency |
| Rust nightly with the `miri` component | the gate's Miri step |
| Targets `thumbv7em-none-eabihf` and `wasm32-unknown-unknown` | the gate builds the portable crates for both; install with `rustup target add` |
| Linux | the gate's host-test step refuses any other OS |
| Python 3.9 or later | the gate builds a wheel and runs pytest; also needed for the Python package |

Pin the Python interpreter when running the gate. On Linux,
`PYO3_PYTHON=/usr/bin/python3` makes the PyO3 build and wheel checks use the
intended interpreter.

Install the extras once:

```bash
rustup toolchain install nightly --component miri
rustup target add thumbv7em-none-eabihf wasm32-unknown-unknown
```

## Walkthrough: a fresh checkout to a passing gate

These steps were run from a fresh copy made with `git archive`, on an
x86-64 Linux machine with no reference data. A `git clone` works the same.

### 1. Get the tree

```bash
mkdir work && cd work
git clone https://github.com/INQUIRELAB/openevent.git && cd openevent
```

### 2. The fast loop: test the crate you change

Test one crate while you work. Keep the thread count low on a shared
machine.

```bash
cargo test -p unievent-contract -- --test-threads=2
```

**Output** (the result lines):

```text
     Running unittests src/lib.rs
test result: ok. 2 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.02s
     Running tests/admit.rs
test result: ok. 16 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s
     Running tests/fixtures.rs
test result: ok. 3 passed; 0 failed; 1 ignored; 0 measured; 0 filtered out; finished in 0.01s
     Running tests/wire.rs
test result: ok. 12 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.46s
```

The ignored test in `fixtures.rs` rewrites the contract's binary fixtures.
Run it only when you mean to change them.

Most invariant tests live in the conformance crate, one file per subject.
For example, the backend harness tests:

```bash
cargo test -p unievent-conformance --test source_harness -- --test-threads=2
```

```text
test result: ok. 31 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 22.69s
```

### 3. The gate

Before you hand a change over, run the gate from the repository root:

```bash
PYO3_PYTHON=/usr/bin/python3 cargo xtask ci --quick
```

`--quick` skips the mutation step, which takes much longer. The full gate,
without `--quick`, is what accepts a change. [The test gate](test-gate.md)
explains each step. Studio (`apps/studio`) is a workspace member, so its
Rust tests run in the host-test step. Its file-mode browser suites run when
a supported browser is available; otherwise the gate reports `NOT RUN` for
those suites. A skipped browser suite does not count as a pass.

Supply `--data-root <dir>` to point the gate at the reference recordings.
With an explicit root, every declared external file must exist or the
`fixtures` row fails. Without `--data-root`, those comparisons are labelled
`NOT RUN`; a passing host-test row does not prove they ran.

The `examples` row also builds every binary in the separate book examples
crate and checks its offline output against this book. Run just that row
with `cargo xtask examples [--data-root <dir>]`. New binaries need an entry
in `docs/examples/CHECKS.toml`; an unclassified binary fails the gate.

The closing table gives each step's result and detail, then the number of
failed and skipped steps. `--quick` reports `mutations` as `NOT RUN`.
Host-case counts, fixture counts and timings depend on the current tree
and machine. Read the `fixtures` detail and the Studio browser result as
well as the closing failure count.

## What a change must carry

The gate enforces most of this. A reviewer checks the rest.

1. **A test that failed first.** A fix comes with a test that fails on the
   code before the fix and passes after it. Keep the failing output for the
   review.
2. **A planted defect for every checked test.** Every `plant_*` test and
   every passing `today_*` test of the conformance crate needs at least one
   entry in `crates/unievent-conformance/MUTATIONS.toml`. The gate plants
   each one and requires the test to fail at its registered assertion.
   Without `--data-root`, the mutation runner excludes the fixture-dependent
   comparison test and reports `PARTIAL` for its omitted plants. See
   [The test gate](test-gate.md#mutations).
3. **The registries agree.** A new obligation goes into `OBLIGATIONS.toml`
   with its id, class, invariant, due milestone and the tests that prove it. A test you expect to fail goes into `RED.toml` with
   `#[ignore]`.
4. **No hidden switches.** Library code reads no environment variable that
   could change an event count. Every environment read must be declared in
   `ENV_ALLOW` in `xtask/src/main.rs`, with "no count effect".
5. **No OpenEB or Metavision code** in the build, and every dependency under
   an allowed licence: Apache-2.0, MIT, BSD-2-Clause, BSD-3-Clause, ISC,
   Unicode-3.0, Unicode-DFS-2016, Zlib or MPL-2.0.
6. **The portable crates stay portable.** `unievent-clock`, `-core`,
   `-stream`, `-evidence`, `-evt`, `-contract` and `-filter-k` build with
   no default features for a microcontroller and for WebAssembly.
7. **Documentation matches the code.** A public change updates its crate
   docs and this book. Every book example is a complete program under
   `docs/examples/`, and its stated output is the output it prints.

## Compatibility

The workspace version is `1.0.0` (matching the Python package version).
When a public API changes in a future major release:

- say so in the crate's own documentation. The session and GenX320 crates
  do this today, in a "Migration from" paragraph that lists each change, for
  example a struct that gained a field;
- say which callers break: a struct literal that names every field, an
  exhaustive `match`, an array of a fixed length.

Each release lists these changes in
[CHANGELOG.md](https://github.com/INQUIRELAB/openevent/blob/main/CHANGELOG.md)
(see [Release](release.md)).

## Where things live

| Path | What it holds |
|---|---|
| `crates/` | the 40 crates ([Crate map](../architecture/crate-map.md)) |
| `apps/studio/` | the Studio viewer, web assets, tests and Pi scripts |
| `xtask/` | the gate, `PYO3_PYTHON=/usr/bin/python3 cargo xtask ci` |
| `crates/unievent-conformance/` | invariant tests, the registries `OBLIGATIONS.toml`, `RED.toml`, `MUTATIONS.toml`, benches |
| `fixtures.toml` | the fixture files the gate checks for |
| `scripts/` | shell and Python helpers for the reference comparison and the Pi checks |
| `docs/` | this book and its examples |
