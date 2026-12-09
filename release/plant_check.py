#!/usr/bin/env python3
import io
import subprocess
import sys
import tarfile
import tempfile
import zipfile
from pathlib import Path

CHECK = Path(__file__).with_name("release_check.py")
NATIVE_EXT = (".so", ".pyd", ".dylib")


def rewrite_crate(src, dst, drop=(), add=()):
    with tarfile.open(src) as t, tarfile.open(dst, "w:gz") as o:
        root = t.getmembers()[0].name.split("/")[0]
        for m in t.getmembers():
            if m.name.split("/", 1)[-1] in drop:
                continue
            o.addfile(m, t.extractfile(m) if m.isfile() else None)
        for name, data in add:
            info = tarfile.TarInfo(f"{root}/{name}")
            info.size = len(data)
            o.addfile(info, io.BytesIO(data))


def rewrite_wheel(src, dst, edit=lambda m: m, add=()):
    with zipfile.ZipFile(src) as z, zipfile.ZipFile(dst, "w", zipfile.ZIP_DEFLATED) as o:
        for i in z.infolist():
            data = z.read(i.filename)
            if i.filename.endswith(".dist-info/METADATA"):
                data = edit(data.decode()).encode()
            o.writestr(i, data)
        for name, data in add:
            o.writestr(name, data)


def run(path):
    r = subprocess.run([sys.executable, str(CHECK), "--require-licence", str(path)], capture_output=True, text=True)
    return r.returncode, r.stdout


def main():
    crates, dist = Path(sys.argv[1]), Path(sys.argv[2])
    crate = sorted(crates.glob("*-core-*.crate"))[0]
    wheel = sorted(dist.glob("*x86_64.whl"))[0]
    tmp = Path(tempfile.mkdtemp())
    plants = []
    p = tmp / "big" / crate.name
    p.parent.mkdir()
    rewrite_crate(crate, p, add=[("src/blob.bin.rs", b"\0" * (6 * 1024 * 1024))])
    plants.append(("file over 5 MB", p, "file over 5 MB"))
    p = tmp / "fixture" / crate.name; p.parent.mkdir()
    rewrite_crate(crate, p, add=[("fixtures/tiny_1.hdf5", b"\x89HDF\r\n\x1a\n")])
    plants.append(("test fixture", p, "test fixture shipped"))
    p = tmp / "licence" / crate.name; p.parent.mkdir()
    with tarfile.open(crate) as t:
        crate_files = {m.name.split("/", 1)[-1] for m in t.getmembers() if m.isfile()}
    drop_lic = tuple(f for f in ("LICENSE-MIT", "LICENSE-APACHE", "LICENSE") if f in crate_files) or ("LICENSE-APACHE",)
    rewrite_crate(crate, p, drop=drop_lic)
    plants.append(("missing licence file", p, "is missing"))
    p = tmp / "name" / wheel.name; p.parent.mkdir()
    rewrite_wheel(wheel, p, lambda m: m.replace("\nSummary: ", "\nSummary: unievent "))
    plants.append(("internal name in a user-facing field", p, "internal name"))
    package = next(n.split("/")[0] for n in zipfile.ZipFile(wheel).namelist() if n.endswith(NATIVE_EXT))
    p = tmp / "module" / wheel.name; p.parent.mkdir()
    rewrite_wheel(wheel, p, add=[(f"{package}/_plant.abi3.so", b"\0" * (10 * 1024 * 1024 + 1))])
    plants.append(("compiled module over 10 MB", p, "compiled module over 10 MB"))
    p = tmp / "wheeldata" / wheel.name; p.parent.mkdir()
    rewrite_wheel(wheel, p, add=[(f"{package}/blob.json", b"\0" * (5 * 1024 * 1024 + 1))])
    plants.append(("data file over 5 MB in a wheel", p, "file over 5 MB"))
    edge = tmp / "edge" / wheel.name; edge.parent.mkdir()
    rewrite_wheel(wheel, edge, add=[(f"{package}/_edge.abi3.so", b"\0" * (10 * 1024 * 1024))])
    controls = (("control crate", crate), ("control wheel", wheel), ("control wheel, 10 MB module", edge))
    controls_bad = caught = 0
    for label, path in controls:
        code, out = run(path)
        print(f"{'ok  ' if code == 0 else 'FAIL'} {label}: exit {code}")
        controls_bad += code != 0
    for label, path, expect in plants:
        code, out = run(path)
        hit = code == 1 and expect in out
        line = next((l for l in out.splitlines() if l.startswith("FAIL")), "")
        print(f"{'caught' if hit else 'MISSED'} {label}: exit {code}: {line}")
        caught += hit
    print(f"plant_check: {caught} of {len(plants)} plants caught, {len(controls) - controls_bad} of {len(controls)} controls pass")
    sys.exit(0 if caught == len(plants) and not controls_bad else 1)


if __name__ == "__main__":
    main()
