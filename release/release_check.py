#!/usr/bin/env python3
import argparse
import email.parser
import re
import sys
import tarfile
import zipfile
try:
    import tomllib
except ImportError:
    import tomli as tomllib
from pathlib import Path

INTERNAL = re.compile(r"uni[_-]?event", re.I)
MAX_BYTES = 5 * 1024 * 1024
MAX_NATIVE_BYTES = 10 * 1024 * 1024
NATIVE_EXT = (".so", ".pyd", ".dylib")
FIXTURE_DIRS = {"fixtures", "fixture", "tests", "testdata", "test_data", "benches"}
FIXTURE_EXT = {".raw", ".dat", ".hdf5", ".h5", ".aedat", ".aedat4", ".mcap", ".evcd", ".bag", ".db3", ".npy", ".npz", ".es", ".bin", ".dump"}
ALLOWED_SHIPPED_SAMPLES = {"fixtures/sample_moving_box.raw"}
LICENCE_FILES = {"Apache-2.0": ("LICENSE-APACHE", "LICENSE"), "MIT": ("LICENSE-MIT",)}


def members(path):
    if path.suffix == ".whl":
        z = zipfile.ZipFile(path)
        return {i.filename: (i.file_size, lambda n=i.filename: z.read(n).decode("utf-8", "replace")) for i in z.infolist() if not i.is_dir()}, z
    t = tarfile.open(path)
    return {m.name: (m.size, lambda m=m: t.extractfile(m).read().decode("utf-8", "replace")) for m in t.getmembers() if m.isfile()}, t


def heading(text):
    for line in text.splitlines():
        if line.startswith("# "):
            return line[2:].strip()
    return ""


def common(kind, files, bad, strip):
    for name, (size, _) in files.items():
        rel = name.split("/", strip)[-1]
        parts = rel.split("/")
        if kind == "wheel" and name.endswith(NATIVE_EXT):
            if size > MAX_NATIVE_BYTES:
                bad.append(f"compiled module over 10 MB: {name} ({size} bytes)")
        elif size > MAX_BYTES:
            bad.append(f"file over 5 MB: {name} ({size} bytes)")
        if any(rel.endswith(s) for s in ALLOWED_SHIPPED_SAMPLES):
            continue
        if FIXTURE_DIRS & set(parts[:-1]) or Path(rel).suffix.lower() in FIXTURE_EXT:
            bad.append(f"test fixture shipped: {name}")


def licence_files(expr, present, where, bad, require):
    if not expr:
        if require:
            bad.append(f"{where}: no licence declared")
        return
    for spdx, candidates in LICENCE_FILES.items():
        if re.search(rf"(?<![\w.-]){re.escape(spdx)}(?![\w.-])", expr) and not any(f in present for f in candidates):
            bad.append(f"{where}: licence {expr!r} declared but {' or '.join(candidates)} is missing")


def check_crate(path, files, bad, require):
    root = next(iter(files)).split("/")[0]
    manifest = tomllib.loads(files[f"{root}/Cargo.toml"][1]())
    pkg = manifest["package"]
    fields = {"package name": pkg.get("name", ""), "description": pkg.get("description", ""),
              "keywords": " ".join(pkg.get("keywords", [])), "homepage": pkg.get("homepage", ""),
              "repository": pkg.get("repository", ""), "documentation": pkg.get("documentation", ""),
              "lib name": manifest.get("lib", {}).get("name", "")}
    for b in manifest.get("bin", []):
        fields[f"bin name {b.get('name')}"] = b.get("name", "")
    readme = pkg.get("readme")
    if readme and f"{root}/{readme}" in files:
        text = files[f"{root}/{readme}"][1]()
        fields["README title"] = heading(text)
        fields["README text"] = text
    for k, v in fields.items():
        if INTERNAL.search(v or ""):
            bad.append(f"internal name in {k}: {INTERNAL.search(v)[0]!r}")
    if INTERNAL.search(path.name):
        bad.append(f"internal name in archive name {path.name}")
    present = {n.split("/", 1)[1] for n in files}
    licence_files(pkg.get("license", ""), present, "crate", bad, require)
    if pkg.get("license-file") and pkg["license-file"] not in present:
        bad.append(f"crate: license-file {pkg['license-file']} missing")
    common("crate", files, bad, 1)


def metadata_fields(text, bad, kind):
    msg = email.parser.Parser().parsestr(text)
    body = msg.get_payload() or ""
    fields = {"Name": msg.get("Name", ""), "Summary": msg.get("Summary", ""), "Keywords": msg.get("Keywords", ""),
              "README title": heading(body), "README text": body}
    for i, u in enumerate(msg.get_all("Project-URL") or []):
        fields[f"Project-URL {i}"] = u
    for k, v in fields.items():
        if INTERNAL.search(v):
            bad.append(f"{kind} {k}: internal name {INTERNAL.search(v)[0]!r}")
    return msg


def check_wheel(path, files, bad, require):
    meta = next(n for n in files if n.endswith(".dist-info/METADATA"))
    msg = metadata_fields(files[meta][1](), bad, "wheel")
    for name in files:
        if INTERNAL.search(name):
            bad.append(f"internal name in installed path: {name}")
        if name.endswith("entry_points.txt") and INTERNAL.search(files[name][1]()):
            bad.append("internal name in entry points")
    if INTERNAL.search(path.name):
        bad.append(f"internal name in wheel file name {path.name}")
    present = {n.rsplit("/", 1)[-1] for n in files if "/licenses/" in n}
    licence_files(msg.get("License-Expression") or msg.get("License") or "", present, "wheel", bad, require)
    if require and any(c.startswith("Private ::") for c in (msg.get_all("Classifier") or [])):
        bad.append("wheel: still carries a Private classifier")
    common("wheel", files, bad, 0)


def check_sdist(path, files, bad, require):
    root = next(iter(files)).split("/")[0]
    msg = metadata_fields(files[f"{root}/PKG-INFO"][1](), bad, "sdist")
    if INTERNAL.search(path.name):
        bad.append(f"internal name in sdist file name {path.name}")
    present = {n.rsplit("/", 1)[-1] for n in files}
    licence_files(msg.get("License-Expression") or msg.get("License") or "", present, "sdist", bad, require)
    common("sdist", files, bad, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+", type=Path)
    ap.add_argument("--require-licence", action="store_true")
    a = ap.parse_args()
    artifacts = []
    for p in a.paths:
        artifacts += sorted(p.glob("*.crate")) + sorted(p.glob("*.whl")) + sorted(p.glob("*.tar.gz")) if p.is_dir() else [p]
    if not artifacts:
        sys.exit("release_check: no .crate, .whl or .tar.gz found")
    failed = 0
    for art in artifacts:
        bad = []
        try:
            files, handle = members(art)
        except (OSError, tarfile.TarError, zipfile.BadZipFile) as exc:
            files, handle, bad = {}, None, [f"unreadable archive: {exc}"]
        if handle and not files:
            bad.append("empty archive")
        if files:
            with handle:
                {".crate": check_crate, ".whl": check_wheel}.get(art.suffix, check_sdist)(art, files, bad, a.require_licence)
        for b in bad:
            print(f"FAIL {art.name}: {b}")
        if not bad:
            print(f"ok   {art.name}")
        failed += bool(bad)
    print(f"release_check: {len(artifacts)} artifacts, {failed} failed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
