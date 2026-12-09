#!/bin/sh
# Installs the C interface under a prefix: lib/libevent_vision_sdk.so.<ABI> (the SONAME file), the lib/libevent_vision_sdk.so link for
# the linker, include/event_vision_sdk.h and event_vision_sdk.hpp, and lib/pkgconfig/event_vision_sdk.pc.
# Usage: install.sh PREFIX [LIBRARY]; without LIBRARY it builds the release library first.
set -eu
prefix=$1
here=$(cd "$(dirname "$0")" && pwd)
ws=$(cd "$here/../.." && pwd)
lib=${2:-}
if [ -z "$lib" ]; then
    cargo build --release --locked -p unievent-c --lib --manifest-path "$ws/Cargo.toml"
    lib="${CARGO_TARGET_DIR:-$ws/target}/release/libevent_vision_sdk.so"
fi
abi=$(sed -n 's/^pub const UE_ABI_VERSION: u32 = \([0-9][0-9]*\);$/\1/p' "$here/src/lib.rs")
version=$(awk '/^\[workspace\.package\]/ { f = 1; next } /^\[/ { f = 0 } f && $1 == "version" { gsub(/"/, "", $3); print $3; exit }' "$ws/Cargo.toml")
[ -n "$abi" ] && [ -n "$version" ] || { echo "install.sh: ABI or version not found" >&2; exit 1; }
soname=$(readelf -d "$lib" | sed -n 's/.*(SONAME).*\[\(.*\)\].*/\1/p')
[ "$soname" = "libevent_vision_sdk.so.$abi" ] || { echo "install.sh: $lib has SONAME '$soname', not libevent_vision_sdk.so.$abi" >&2; exit 1; }
mkdir -p "$prefix/lib/pkgconfig" "$prefix/include"
cp "$lib" "$prefix/lib/libevent_vision_sdk.so.$abi"
chmod 755 "$prefix/lib/libevent_vision_sdk.so.$abi"
ln -sf "libevent_vision_sdk.so.$abi" "$prefix/lib/libevent_vision_sdk.so"
cp "$here/include/event_vision_sdk.h" "$here/include/event_vision_sdk.hpp" "$prefix/include/"
sed -e "s|@PREFIX@|$prefix|" -e "s|@VERSION@|$version|" -e "s|@ABI@|$abi|" "$here/event_vision_sdk.pc.in" > "$prefix/lib/pkgconfig/event_vision_sdk.pc"
echo "installed event_vision_sdk $version (ABI $abi) under $prefix"
