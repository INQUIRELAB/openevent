# Third-party notices

Ship this file with OpenEvent source and binary distributions, including the
CLI, Python wheel and Studio package. OpenEvent itself is licensed under the
Apache License, Version 2.0 (see [LICENSE](LICENSE)); the components below keep
their own licenses.

## Native libraries and license texts

The vendored LZ4 block decoder is version 1.10.0, from
`crates/unievent-lz4/csrc/`. Its local wrapper counts zero-offset matches.
The vendored h5py LZF HDF5 filter is in `crates/unievent-datasets/third_party/lzf/`
(BSD-3-Clause; `LICENSE-h5py-lzf.txt`, Copyright (c) 2008-2009 Andrew Collette).
The `zstd-sys` dependency bundles Zstandard 1.5.7. The BSD option is used
for that bundled source. The following texts are copied from the actual
source files used by the locked build, including the zstd-sys wrapper notice.

### LZ4 1.10.0 (BSD-2-Clause)

Source: `crates/unievent-lz4/csrc/LICENSE`.

```text
LZ4 Library
Copyright (c) 2011-2020, Yann Collet
All rights reserved.

Redistribution and use in source and binary forms, with or without modification,
are permitted provided that the following conditions are met:

* Redistributions of source code must retain the above copyright notice, this
  list of conditions and the following disclaimer.

* Redistributions in binary form must reproduce the above copyright notice, this
  list of conditions and the following disclaimer in the documentation and/or
  other materials provided with the distribution.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND
ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR
ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES
(INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON
ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
(INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

```

### LZ4 source copyright and BSD notice

Source: `crates/unievent-lz4/csrc/lz4.c (opening notice; copyright also in lz4.h)`.

```text
/*
   LZ4 - Fast LZ compression algorithm
   Copyright (C) 2011-2023, Yann Collet.

   BSD 2-Clause License (http://www.opensource.org/licenses/bsd-license.php)

   Redistribution and use in source and binary forms, with or without
   modification, are permitted provided that the following conditions are
   met:

       * Redistributions of source code must retain the above copyright
   notice, this list of conditions and the following disclaimer.
       * Redistributions in binary form must reproduce the above
   copyright notice, this list of conditions and the following disclaimer
   in the documentation and/or other materials provided with the
   distribution.

   THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
   "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
   LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
   A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT
   OWNER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
   SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT
   LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
   DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
   THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
   (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
   OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

   You can contact the author at :
    - LZ4 homepage : http://www.lz4.org
    - LZ4 source repository : https://github.com/lz4/lz4
*/

```

### Zstandard 1.5.7 (BSD-3-Clause)

Source: `zstd-sys 2.1.0+zstd.1.5.7/zstd/LICENSE`.

```text
BSD License

For Zstandard software

Copyright (c) Meta Platforms, Inc. and affiliates. All rights reserved.

Redistribution and use in source and binary forms, with or without modification,
are permitted provided that the following conditions are met:

 * Redistributions of source code must retain the above copyright notice, this
   list of conditions and the following disclaimer.

 * Redistributions in binary form must reproduce the above copyright notice,
   this list of conditions and the following disclaimer in the documentation
   and/or other materials provided with the distribution.

 * Neither the name Facebook, nor Meta, nor the names of its contributors may
   be used to endorse or promote products derived from this software without
   specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND
ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR
ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES
(INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON
ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
(INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

```

### zstd-sys Rust wrapper (BSD-3-Clause)

Source: `zstd-sys 2.1.0+zstd.1.5.7/LICENSE`.

```text
BSD 3-Clause License

Copyright (c) 2026, Alexandre Bury

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice, this
   list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright notice,
   this list of conditions and the following disclaimer in the documentation
   and/or other materials provided with the distribution.

3. Neither the name of the copyright holder nor the names of its
   contributors may be used to endorse or promote products derived from
   this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

```

## Rust dependency licenses

This inventory comes from `cargo metadata --locked --all-features --format-version 1`
at the workspace root with `Cargo.lock` unchanged. Each expression is copied
from the package's `license` field; `OR` and `AND` retain their SPDX meanings.
This is the complete resolved external package inventory, including build,
test, optional and target-specific dependencies, so an individual binary may
use a subset. It records declarations rather than a source-level license audit.
When distributing dependency sources, preserve their original notices and
license files alongside them. Refresh this table whenever `Cargo.lock` changes.

| Package | Locked version | Declared SPDX license expression |
|---|---|---|
| `adler2` | `2.0.1` | `0BSD OR MIT OR Apache-2.0` |
| `aho-corasick` | `1.1.5` | `Unlicense OR MIT` |
| `anes` | `0.1.6` | `MIT OR Apache-2.0` |
| `anstyle` | `1.0.14` | `MIT OR Apache-2.0` |
| `atomic-waker` | `1.1.2` | `Apache-2.0 OR MIT` |
| `autocfg` | `1.5.1` | `Apache-2.0 OR MIT` |
| `axum` | `0.8.9` | `MIT` |
| `axum-core` | `0.5.6` | `MIT` |
| `base64` | `0.22.1` | `MIT OR Apache-2.0` |
| `bitflags` | `2.13.2` | `MIT OR Apache-2.0` |
| `block-buffer` | `0.10.4` | `MIT OR Apache-2.0` |
| `bumpalo` | `3.20.3` | `MIT OR Apache-2.0` |
| `bytes` | `1.12.1` | `MIT` |
| `camino` | `1.2.6` | `MIT OR Apache-2.0` |
| `cargo-platform` | `0.3.3` | `MIT OR Apache-2.0` |
| `cargo_metadata` | `0.23.1` | `MIT` |
| `cast` | `0.3.0` | `MIT OR Apache-2.0` |
| `cc` | `1.6.0` | `MIT OR Apache-2.0` |
| `cfg-if` | `1.0.5` | `MIT OR Apache-2.0` |
| `ciborium` | `0.2.2` | `Apache-2.0` |
| `ciborium-io` | `0.2.2` | `Apache-2.0` |
| `ciborium-ll` | `0.2.2` | `Apache-2.0` |
| `clap` | `4.6.7` | `MIT OR Apache-2.0` |
| `clap_builder` | `4.6.7` | `MIT OR Apache-2.0` |
| `clap_lex` | `1.1.1` | `MIT OR Apache-2.0` |
| `cpufeatures` | `0.2.17` | `MIT OR Apache-2.0` |
| `crc32fast` | `1.5.3` | `MIT OR Apache-2.0` |
| `criterion` | `0.5.1` | `Apache-2.0 OR MIT` |
| `criterion-plot` | `0.5.0` | `MIT/Apache-2.0` |
| `crossbeam-deque` | `0.8.8` | `MIT OR Apache-2.0` |
| `crossbeam-epoch` | `0.9.21` | `MIT OR Apache-2.0` |
| `crossbeam-utils` | `0.8.23` | `MIT OR Apache-2.0` |
| `crunchy` | `0.2.4` | `MIT` |
| `crypto-common` | `0.1.7` | `MIT OR Apache-2.0` |
| `data-encoding` | `2.11.1` | `MIT` |
| `digest` | `0.10.7` | `MIT OR Apache-2.0` |
| `either` | `1.19.0` | `MIT OR Apache-2.0` |
| `equivalent` | `1.0.2` | `Apache-2.0 OR MIT` |
| `errno` | `0.3.14` | `MIT OR Apache-2.0` |
| `fastrand` | `2.5.0` | `Apache-2.0 OR MIT` |
| `fdeflate` | `0.3.7` | `MIT OR Apache-2.0` |
| `find-msvc-tools` | `0.1.14` | `MIT OR Apache-2.0` |
| `flate2` | `1.1.10` | `MIT OR Apache-2.0` |
| `form_urlencoded` | `1.2.2` | `MIT OR Apache-2.0` |
| `futures-core` | `0.3.34` | `MIT OR Apache-2.0` |
| `futures-sink` | `0.3.34` | `MIT OR Apache-2.0` |
| `futures-task` | `0.3.34` | `MIT OR Apache-2.0` |
| `futures-util` | `0.3.34` | `MIT OR Apache-2.0` |
| `generic-array` | `0.14.7` | `MIT` |
| `getrandom` | `0.3.4` | `MIT OR Apache-2.0` |
| `getrandom` | `0.4.3` | `MIT OR Apache-2.0` |
| `half` | `2.7.1` | `MIT OR Apache-2.0` |
| `hashbrown` | `0.17.1` | `MIT OR Apache-2.0` |
| `heck` | `0.5.0` | `MIT OR Apache-2.0` |
| `hermit-abi` | `0.5.3` | `MIT OR Apache-2.0` |
| `http` | `1.5.0` | `MIT OR Apache-2.0` |
| `http-body` | `1.1.0` | `MIT` |
| `http-body-util` | `0.1.5` | `MIT` |
| `httparse` | `1.10.1` | `MIT OR Apache-2.0` |
| `httpdate` | `1.0.3` | `MIT OR Apache-2.0` |
| `hyper` | `1.12.0` | `MIT` |
| `hyper-util` | `0.1.21` | `MIT` |
| `indexmap` | `2.14.2` | `Apache-2.0 OR MIT` |
| `is-terminal` | `0.4.17` | `MIT` |
| `itertools` | `0.10.5` | `MIT/Apache-2.0` |
| `itoa` | `1.0.18` | `MIT OR Apache-2.0` |
| `jobserver` | `0.1.35` | `MIT OR Apache-2.0` |
| `js-sys` | `0.3.106` | `MIT OR Apache-2.0` |
| `libc` | `0.2.190` | `MIT OR Apache-2.0` |
| `linux-raw-sys` | `0.12.1` | `Apache-2.0 WITH LLVM-exception OR Apache-2.0 OR MIT` |
| `log` | `0.4.34` | `MIT OR Apache-2.0` |
| `lz4_flex` | `0.11.6` | `MIT` |
| `matchit` | `0.8.4` | `MIT AND BSD-3-Clause` |
| `matrixmultiply` | `0.3.11` | `MIT/Apache-2.0` |
| `memchr` | `2.8.3` | `Unlicense OR MIT` |
| `mime` | `0.3.17` | `MIT OR Apache-2.0` |
| `miniz_oxide` | `0.8.9` | `MIT OR Zlib OR Apache-2.0` |
| `miniz_oxide` | `0.9.1` | `MIT OR Zlib OR Apache-2.0` |
| `mio` | `1.2.4` | `MIT` |
| `ndarray` | `0.17.2` | `MIT OR Apache-2.0` |
| `num-complex` | `0.4.6` | `MIT OR Apache-2.0` |
| `num-integer` | `0.1.47` | `MIT OR Apache-2.0` |
| `num-traits` | `0.2.19` | `MIT OR Apache-2.0` |
| `numpy` | `0.30.0` | `BSD-2-Clause` |
| `once_cell` | `1.21.4` | `MIT OR Apache-2.0` |
| `oorandom` | `11.1.5` | `MIT` |
| `percent-encoding` | `2.3.2` | `MIT OR Apache-2.0` |
| `pin-project-lite` | `0.2.17` | `Apache-2.0 OR MIT` |
| `pkg-config` | `0.3.34` | `MIT OR Apache-2.0` |
| `plotters` | `0.3.7` | `MIT` |
| `plotters-backend` | `0.3.7` | `MIT` |
| `plotters-svg` | `0.3.7` | `MIT` |
| `png` | `0.18.1` | `MIT OR Apache-2.0` |
| `portable-atomic` | `1.15.0` | `Apache-2.0 OR MIT` |
| `portable-atomic-util` | `0.2.8` | `Apache-2.0 OR MIT` |
| `ppv-lite86` | `0.2.21` | `MIT OR Apache-2.0` |
| `proc-macro2` | `1.0.107` | `MIT OR Apache-2.0` |
| `pyo3` | `0.30.1` | `MIT OR Apache-2.0` |
| `pyo3-build-config` | `0.30.1` | `MIT OR Apache-2.0` |
| `pyo3-ffi` | `0.30.1` | `MIT OR Apache-2.0` |
| `pyo3-macros` | `0.30.1` | `MIT OR Apache-2.0` |
| `pyo3-macros-backend` | `0.30.1` | `MIT OR Apache-2.0` |
| `quote` | `1.0.47` | `MIT OR Apache-2.0` |
| `r-efi` | `5.3.0` | `MIT OR Apache-2.0 OR LGPL-2.1-or-later` |
| `r-efi` | `6.0.0` | `MIT OR Apache-2.0 OR LGPL-2.1-or-later` |
| `rand` | `0.9.5` | `MIT OR Apache-2.0` |
| `rand_chacha` | `0.9.0` | `MIT OR Apache-2.0` |
| `rand_core` | `0.9.5` | `MIT OR Apache-2.0` |
| `rawpointer` | `0.2.1` | `MIT/Apache-2.0` |
| `rayon` | `1.12.0` | `MIT OR Apache-2.0` |
| `rayon-core` | `1.13.0` | `MIT OR Apache-2.0` |
| `regex` | `1.13.1` | `MIT OR Apache-2.0` |
| `regex-automata` | `0.4.18` | `MIT OR Apache-2.0` |
| `regex-syntax` | `0.8.11` | `MIT OR Apache-2.0` |
| `rustc-hash` | `2.1.3` | `Apache-2.0 OR MIT` |
| `rustix` | `1.1.5` | `Apache-2.0 WITH LLVM-exception OR Apache-2.0 OR MIT` |
| `rustversion` | `1.0.23` | `MIT OR Apache-2.0` |
| `ryu` | `1.0.23` | `Apache-2.0 OR BSL-1.0` |
| `same-file` | `1.0.6` | `Unlicense/MIT` |
| `semver` | `1.0.28` | `MIT OR Apache-2.0` |
| `serde` | `1.0.229` | `MIT OR Apache-2.0` |
| `serde_core` | `1.0.229` | `MIT OR Apache-2.0` |
| `serde_derive` | `1.0.229` | `MIT OR Apache-2.0` |
| `serde_json` | `1.0.151` | `MIT OR Apache-2.0` |
| `serde_path_to_error` | `0.1.20` | `MIT OR Apache-2.0` |
| `serde_spanned` | `1.1.2` | `MIT OR Apache-2.0` |
| `serde_urlencoded` | `0.7.1` | `MIT/Apache-2.0` |
| `sha1` | `0.10.7` | `MIT OR Apache-2.0` |
| `sha2` | `0.10.9` | `MIT OR Apache-2.0` |
| `shlex` | `2.0.1` | `MIT OR Apache-2.0` |
| `signal-hook-registry` | `1.4.8` | `MIT OR Apache-2.0` |
| `simd-adler32` | `0.3.10` | `MIT` |
| `slab` | `0.4.12` | `MIT` |
| `smallvec` | `1.16.3` | `MIT OR Apache-2.0` |
| `socket2` | `0.6.5` | `MIT OR Apache-2.0` |
| `syn` | `2.0.119` | `MIT OR Apache-2.0` |
| `syn` | `3.0.6` | `MIT OR Apache-2.0` |
| `sync_wrapper` | `1.0.2` | `Apache-2.0` |
| `target-lexicon` | `0.13.5` | `Apache-2.0 WITH LLVM-exception` |
| `tempfile` | `3.27.0` | `MIT OR Apache-2.0` |
| `thiserror` | `2.0.21` | `MIT OR Apache-2.0` |
| `thiserror-impl` | `2.0.21` | `MIT OR Apache-2.0` |
| `tinytemplate` | `1.2.1` | `Apache-2.0 OR MIT` |
| `tokio` | `1.54.1` | `MIT` |
| `tokio-macros` | `2.7.2` | `MIT` |
| `tokio-tungstenite` | `0.29.0` | `MIT` |
| `toml` | `1.1.8+spec-1.1.0` | `MIT OR Apache-2.0` |
| `toml_datetime` | `1.1.2+spec-1.1.0` | `MIT OR Apache-2.0` |
| `toml_parser` | `1.1.5+spec-1.1.0` | `MIT OR Apache-2.0` |
| `toml_writer` | `1.1.3+spec-1.1.0` | `MIT OR Apache-2.0` |
| `tower` | `0.5.3` | `MIT` |
| `tower-layer` | `0.3.3` | `MIT` |
| `tower-service` | `0.3.3` | `MIT` |
| `tungstenite` | `0.29.0` | `MIT OR Apache-2.0` |
| `twox-hash` | `2.1.5` | `MIT` |
| `typenum` | `1.20.1` | `MIT OR Apache-2.0` |
| `unicode-ident` | `1.0.26` | `(MIT OR Apache-2.0) AND Unicode-3.0` |
| `version_check` | `0.9.5` | `MIT/Apache-2.0` |
| `walkdir` | `2.5.0` | `Unlicense/MIT` |
| `wasi` | `0.11.1+wasi-snapshot-preview1` | `Apache-2.0 WITH LLVM-exception OR Apache-2.0 OR MIT` |
| `wasip2` | `1.0.4+wasi-0.2.12` | `Apache-2.0 WITH LLVM-exception OR Apache-2.0 OR MIT` |
| `wasm-bindgen` | `0.2.129` | `MIT OR Apache-2.0` |
| `wasm-bindgen-macro` | `0.2.129` | `MIT OR Apache-2.0` |
| `wasm-bindgen-macro-support` | `0.2.129` | `MIT OR Apache-2.0` |
| `wasm-bindgen-shared` | `0.2.129` | `MIT OR Apache-2.0` |
| `web-sys` | `0.3.106` | `MIT OR Apache-2.0` |
| `winapi-util` | `0.1.11` | `Unlicense OR MIT` |
| `windows-link` | `0.2.1` | `MIT OR Apache-2.0` |
| `windows-sys` | `0.61.2` | `MIT OR Apache-2.0` |
| `winnow` | `1.0.4` | `MIT` |
| `wit-bindgen` | `0.57.1` | `Apache-2.0 WITH LLVM-exception OR Apache-2.0 OR MIT` |
| `zerocopy` | `0.8.61` | `BSD-2-Clause OR Apache-2.0 OR MIT` |
| `zerocopy-derive` | `0.8.61` | `BSD-2-Clause OR Apache-2.0 OR MIT` |
| `zlib-rs` | `0.6.8` | `Zlib` |
| `zmij` | `1.0.23` | `MIT` |
| `zstd` | `0.13.3` | `MIT` |
| `zstd-safe` | `7.3.0` | `BSD-3-Clause` |
| `zstd-sys` | `2.1.0+zstd.1.5.7` | `BSD-3-Clause` |

## Workspace license status

Every OpenEvent workspace package declares `Apache-2.0` in its Cargo metadata
(`license.workspace = true`), matching [LICENSE](LICENSE).
