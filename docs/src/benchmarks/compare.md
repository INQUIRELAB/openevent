# Compare readers on your own file

Run a comparison from a release build:

```bash
cargo build --release -p unievent-cli
target/release/event-vision-sdk bench --compare rec.raw
target/release/event-vision-sdk bench --compare rec.raw --reps 7 --json > comparison.json
```

The command discovers Metavision/OpenEB Python, EventCV, evlib,
expelliarmus, AEStream, tonic, evutils, faery, and dv-processing in the
selected Python interpreter. Use `--python /path/to/venv/bin/python` to
select an environment. It installs nothing and makes no network requests.
If that interpreter cannot import EventCV or faery, the command checks their
verified console scripts on PATH and follows the script's Python shebang.
An importable selected interpreter keeps priority. JSON records the executable
and interpreter used for a PATH bridge. A native AEStream executable, or a
console launcher whose Python interpreter cannot be verified, is listed as
`unavailable` with its path and reason.
Missing readers appear as `not installed`, with their pip installation line.
OpenEB uses a vendor build or OS packages; its row links to those instructions
because no pip distribution was verified in the vendor source.

Each installed reader uses its documented whole-file path. An unsupported
format is listed separately. The adapter table beside the implementation
records each call and its upstream source link. A reader error is printed
as an error with its message; it does not produce a speed measurement.

The warm measurement is the median of the requested number of complete
reads after a warm-up. It includes opening the file and materializing its
events, and excludes imports, subprocess startup, and output checking.
Peak resident memory is the high-water RSS of a fresh timing worker,
including imports and warm-up. Native RSS is available on Linux; Python
RSS uses the platform's `resource` API. An unavailable memory measurement
is explicit. Output checking runs separately. The command reports cold
reads as unavailable because it does not establish a cold OS cache.

NumPy accelerates digest sorting when installed. The native comparison
also works without NumPy, using a bounded external merge sort under the
system temporary directory. The integration tests for rival array
normalization require NumPy in the test interpreter.

Output checking uses the event count and an order-independent digest of
`x,y,p,t`. Event times are integer microseconds. The report records its time
convention. `same` means the counts and digests agree; it permits a change
in event order. A differing result says `differs` and gives the first
differing event index, starting at zero. The index compares the original
reader sequences. It points to a difference without assigning a cause.

The gate runs `bench_compare_1`, which creates a one-event RAW input,
invokes the real comparison command with JSON output, and prints these
stable fields. Timing and installed-reader results depend on the machine.

```text
reader: event-vision-sdk
events: 1
same output: same
rival discovery: 9 adapters
```
