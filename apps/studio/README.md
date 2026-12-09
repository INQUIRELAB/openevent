# OpenEvent Studio

OpenEvent Studio is the calm browser viewer. In this workspace its crate and binary are named
`event-vision-sdk-studio` (the package name used by the commands below).
The default page is calm; `/classic` serves the classic layout and `/basic` the minimal viewer.

```sh
cargo run --release -p event-vision-sdk-studio -- path/to/recording.raw
```

Without a file argument, Studio opens the local GenX320. It binds to loopback by default.
Its existing Pi launch scripts are included in `pi/`.

Each archive part measures the actual filesystem beside that archive with OpenEvent's
64 MiB synced write probe on the writer thread. Admission keeps OpenEvent's declared
storage envelope; a failed admission removes its new archive and reports the error.

`cargo test -p event-vision-sdk-studio` runs the Rust tests. Test scratch directories live
under the system temporary directory (`event-vision-sdk-studio-tests`).

`cargo xtask ci` includes Studio in workspace host tests. Its existing host-tests
row also reports the Node JavaScript checks and three browser file suites
(calm, classic, calm reachability). The row says `NOT RUN` when an optional runtime
is unavailable, and fails if an available runtime's suite fails.

Optional browser setup:

```sh
python3 -m pip install 'playwright>=1.51,<2'
python3 -m playwright install chromium
python3 apps/studio/tests/browser/run.py --check
```

The browser driver uses a fresh loopback server and data directory for each file
suite; it never starts the camera or accesses a Pi. Detailed logs and JSON results
go under `target/gate-tests/studio-browser`.
