#!/usr/bin/env bash
set -euo pipefail
if [ $# -ne 3 ]; then
  echo "usage: release/rehearse.sh <name> apache|mit|dual <empty output directory>" >&2
  exit 2
fi
name=$1 licence=$2 out=$(mkdir -p "$3" && cd "$3" && pwd)
src=$(cd "$(dirname "$0")/.." && pwd)
tree="$out/tree"
rm -rf "$tree" && mkdir -p "$tree" "$out/dist" "$out/crates"
git -C "$src" archive HEAD | tar -x -C "$tree"
cd "$tree"
sed -i "s/^name = \"[^\"]*\"/name = \"$name\"/" release/name.toml
python3 release/apply_name.py . > "$out/name.json"
bash release/set_licence.sh "$licence"
cargo publish --dry-run --workspace --locked --allow-dirty 2>&1 | tee "$out/cargo_dry_run.log"
grep -oE "Packaging $name-[a-z0-9-]+ v[^ ]+" "$out/cargo_dry_run.log" | while read -r _ crate ver; do
  cp "$(find target/package -name "$crate-${ver#v}.crate" | head -n 1)" "$out/crates/"
done
zig=()
if command -v zig >/dev/null; then zig=(--zig --compatibility manylinux_2_28); fi
for t in ${TARGETS:-x86_64-unknown-linux-gnu}; do
  maturin build --release --locked -m crates/unievent-py/Cargo.toml "${zig[@]}" --target "$t" -o "$out/dist" 2>&1 | tee -a "$out/wheels.log"
done
maturin sdist -m crates/unievent-py/Cargo.toml -o "$out/dist" 2>&1 | tee -a "$out/wheels.log"
python3 -m twine check --strict "$out"/dist/* 2>&1 | tee "$out/twine.log"
import=$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1]))["import"])' "$out/name.json")
python3 -m venv "$out/venv"
"$out/venv/bin/python" -m pip install -q --only-binary :all: --find-links "$out/dist" "$import[pyarrow,polars]" 2>&1 | tee "$out/install.log"
"$out/venv/bin/python" release/smoke.py --arrow "$import" crates/unievent-backend-genx320/fixtures/hand_wave2_slice.raw \
  crates/unievent-aedat/fixtures/sample_small.aedat4 crates/unievent-hdf5/fixtures/tiny_1.hdf5 2>&1 | tee -a "$out/install.log"
python3 release/release_check.py --require-licence "$out/crates" "$out/dist" 2>&1 | tee "$out/release_check.log"
