#!/usr/bin/env bash
set -euo pipefail
if [ $# -lt 1 ]; then
  echo "usage: release/build_wheels.sh <output directory> [extra maturin arguments]" >&2
  exit 2
fi
out=$(mkdir -p "$1" && cd "$1" && pwd)
shift
root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"
export PATH="$HOME/.cargo/bin:$HOME/.local/bin:$PATH"
flags="--remap-path-prefix=$root=. --remap-path-prefix=$HOME/.cargo/registry/src=cargo-src --remap-path-prefix=$HOME/.cargo/git/checkouts=cargo-git"
for d in crates/unievent-*; do
  short=${d#crates/unievent-}
  flags="$flags --remap-path-prefix=$d=crates/$short --remap-path-prefix=$root/$d=crates/$short"
done
export RUSTFLAGS="$flags"
zigargs=()
if python3 -m ziglang version >/dev/null 2>&1 || command -v zig >/dev/null; then
  zigargs=(--zig --compatibility "${COMPAT:-manylinux_2_28}")
fi
for t in ${TARGETS:-x86_64-unknown-linux-gnu}; do
  case $t in aarch64-*) export RUSTFLAGS="$flags -C target-feature=+crc" ;; *) export RUSTFLAGS="$flags" ;; esac
  maturin build --release --locked -m crates/unievent-py/Cargo.toml "${zigargs[@]}" --target "$t" -o "$out" "$@"
done
python3 - "$out" <<'PY'
import pathlib, re, sys, zipfile
bad = 0
for w in sorted(pathlib.Path(sys.argv[1]).glob("*.whl")):
    z = zipfile.ZipFile(w)
    names = z.namelist()
    hits = [n for n in names if re.search(r"uni[_-]?event", n, re.I)]
    text = 0
    native = 0
    for n in names:
        data = z.read(n)
        c = len(re.findall(rb"uni[_-]?event", data, re.I))
        if n.endswith(".so"):
            native += c
        else:
            text += c
    print(w.name, "paths", len(hits), "text", text, "native", native)
    bad += len(hits) + text + native
sys.exit(1 if bad else 0)
PY
