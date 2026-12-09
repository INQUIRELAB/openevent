# Release

OpenEvent is licensed under the Apache License 2.0 ([LICENSE](https://github.com/INQUIRELAB/openevent/blob/main/LICENSE)).
Publishing is one command per channel. Until a registry release is made, every
crate says `publish = false` and nothing goes to crates.io or PyPI; the wheel
and the paper reproduction bundle are attached to GitHub Releases.

## What publishes

| Channel | Packages |
|---|---|
| crates.io | the 31 crates whose manifest sets `[package.metadata.release] publish = true`: aedat, backend, backend-genx320, backend-imx636, backend-net, backend-replay, backend-synthetic, backend-video, capture, cli, clock, codec, contract, core, datasets, evidence, evt, filter-k, gpu, hdf5, lz4, open, parallel, profile, raw, record, repr, session, show, stream, usb-host |
| PyPI | one abi3 wheel per platform (Linux x86_64 and aarch64, macOS x86_64 and arm64, Windows x86_64) and the sdist |
| neither | the Python crate source, the C interface crate, Studio, the conformance suite, the speed bench, `xtask` |

Each published crate is named `<name>-<suffix>` and the CLI is `<name>`, where
`<name>` is the distribution name in `release/name.toml`. The wheel installs
both `import openevent` and `import event_vision_sdk`. The internal crate paths
stay as they are. `cargo publish --workspace` orders the crates by dependency
itself.

## 1. Prepare the manifests

Check that the name in `release/name.toml` is free on both registries
(`https://pypi.org/pypi/<name>/json` and `https://crates.io/api/v1/crates/<name>`
return 404). Then write the license into every published manifest, review the
diff and commit it:

```bash
release/set_licence.sh apache
git diff
git commit -am "Prepare the registry release"
```

`set_licence.sh` sets `license` on the workspace and every published crate,
`license` and `license-files` in the wheel metadata, copies the license text
from `release/licences/` next to each manifest, fills the README license
sections, and lifts `publish = false` on the crates marked
`[package.metadata.release] publish = true`.

## 2. Rehearse on a copy

```bash
TARGETS="x86_64-unknown-linux-gnu aarch64-unknown-linux-gnu" \
  release/rehearse.sh <name> apache /tmp/rehearsal
python3 release/plant_check.py /tmp/rehearsal/crates /tmp/rehearsal/dist
```

It renders the name onto a `git archive` copy, runs
`cargo publish --dry-run --workspace`, builds the wheels (with
`--zig` when zig is on the path) and the sdist, then `twine check --strict` and
`release/release_check.py --require-licence`. The gate fails a package that
shows the internal name in a user-facing field, holds a file over 5 MB or a test
fixture, or lacks a declared license file. The plant check proves each of the
four is caught. Run the full gate on the same commit as well
([The test gate](test-gate.md)).

## 3. Tag; CI builds

Add the repository secrets `PYPI_API_TOKEN` and `CARGO_REGISTRY_TOKEN`, and an
environment named `release`, then push a tag:

```bash
git tag -a v1.0.0 -m v1.0.0 && git push origin v1.0.0
```

`.github/workflows/release.yml` repeats step 2 on GitHub runners for all five
wheel targets, smoke-tests the native wheels in a clean venv, and runs the
gate on every artifact. Its two publish jobs run only when their secret
exists; without one, the tag builds and checks but publishes nothing.

## 4. Publish by hand instead of CI

From the rendered rehearsal tree, after reading its logs:

```bash
cd /tmp/rehearsal/tree && cargo publish --workspace --locked --allow-dirty
python3 -m twine upload /tmp/rehearsal/dist/*
```

Publishing is permanent: crates.io allows only yanking, PyPI never reuses a
file name. Bump the workspace version in `Cargo.toml` and add a section to
[CHANGELOG.md](https://github.com/INQUIRELAB/openevent/blob/main/CHANGELOG.md)
for every later release.
