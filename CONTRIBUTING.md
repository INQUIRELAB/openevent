# Contributing to OpenEvent

Thank you for helping. Bug reports, format samples, benchmarks and pull requests are all welcome.

## Build

You need Rust 1.91.0 or newer (with Cargo), a C compiler and Python 3.9 or newer.

```sh
git clone https://github.com/INQUIRELAB/openevent.git
cd openevent
cargo build --workspace --locked
```

The Python package builds with maturin into the active virtual environment:

```sh
python -m venv .venv && . .venv/bin/activate
pip install "maturin>=1.9,<2" "pytest>=7"
cd crates/unievent-py
maturin develop --release
python -c "import openevent; print(openevent.open(openevent.sample_evt3_path()).read().__len__())"
```

The last line prints `28300`. Platform notes are in [the install guides](docs/src/getting-started/index.md).

## Test

```sh
cargo test --workspace --locked          # Rust, fixture-free host tests
cd crates/unievent-py && pytest          # Python
```

Tests that need large recordings, a live camera or OpenEB are marked (`slow`, `pi`, `openeb`) and skip when their inputs are absent. Run `cargo fmt --all` and `cargo clippy --workspace` before opening a pull request.

## Issues

Open an issue with the OpenEvent version (`openevent --version`), your operating system and architecture, the smallest input or steps that reproduce the problem, and what you expected. For a file that does not open, `openevent info FILE` output helps most; attach a short sample when you can share it.

## Pull requests

1. Fork the repository and branch from `main`.
2. Keep each pull request to one change, with a test that fails before it and passes after.
3. Keep decoders exact: a reader change must keep event counts and checksums identical on the existing fixtures.
4. Update the docs under `docs/` and `CHANGELOG.md` when behavior changes.

By contributing, you agree that your contributions are licensed under the [Apache License 2.0](LICENSE).

Security problems go through private reporting, not public issues: see [SECURITY.md](SECURITY.md).
