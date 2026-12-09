#!/usr/bin/env python3
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else Path(__file__).resolve().parents[1]
DIST = "event-vision-sdk"
IMP = "event_vision_sdk"
TITLE = "Event Vision SDK"
SKIP = {"release/apply_name.py", "release/build_wheels.sh", "release/release_check.py", "release/plant_check.py", "release/public_name.py",
        "Cargo.lock", "docs/examples/Cargo.lock", "fuzz/Cargo.lock"}
SKIP_SUFFIX = {".raw", ".dat", ".hdf5", ".h5", ".aedat", ".aedat4", ".mcap", ".evcd", ".bag", ".db3", ".npy", ".npz",
               ".es", ".bin", ".dump", ".png", ".jpg", ".jpeg", ".gif", ".webp", ".mp4", ".pdf", ".zip", ".gz", ".whl", ".so"}
TEMPLATE_TOOLS = {"docs/tools/build_site.py", "docs/tools/export_markdown.py"}
ALIAS_ROOTS = ("docs/", "examples/", "README.md", "crates/unievent-py/README.md", "crates/event-vision-sdk-py/README.md")


def git(*a):
    return subprocess.run(["git", "-C", str(ROOT), *a], check=True, capture_output=True, text=True).stdout


def crates():
    names = set()
    for f in git("ls-files", "*Cargo.toml").split():
        m = re.search(r'(?m)^\[package\]\s*\n(?:.*\n)*?name\s*=\s*"(unievent-[a-z0-9-]+)"', (ROOT / f).read_text(encoding="utf-8"))
        if m:
            names.add(m[1])
    names.discard("unievent-studio")
    return names | {n.replace("-", "_") for n in names}


def bare(path, tail):
    p = path.as_posix()
    if tail.startswith("::"):
        return IMP
    if p.startswith("crates/unievent-c/") or path.suffix in {".h", ".hpp", ".c", ".cpp", ".pc", ".in"}:
        return IMP
    if p.startswith("crates/unievent-py/src/"):
        return IMP
    if path.suffix in {".py", ".pyi", ".ipynb"}:
        return IMP
    return DIST


def common(text):
    text = text.replace("unievent._unievent", f"{IMP}._native")
    text = re.sub(r"(?<![A-Za-z0-9])_unievent\b", "_native", text)
    text = text.replace("CARGO_BIN_EXE_unievent", f"CARGO_BIN_EXE_{DIST}")
    text = re.sub(r"python/unievent\b", f"python/{IMP}", text)
    text = re.sub(r"(pip3? install(?: -[-a-zA-Z]+)*\s+[\"'\\]*)unievent\b", rf"\g<1>{DIST}", text)
    text = re.sub(r"([\"'`\s])unievent\[", rf"\g<1>{DIST}[", text)
    text = re.sub(r"\b(import|from)\s+unievent\b", rf"\1 {IMP}", text)
    text = re.sub(r"(-m\s+)unievent\b", rf"\1{IMP}", text)
    text = re.sub(r"\bunievent(?=\.[A-Za-z_])", IMP, text)
    text = re.sub(r"\bunievent(?=/)", IMP, text)
    text = re.sub(r"\bUNIEVENT-", "EVENT-VISION-SDK-", text)
    text = text.replace("UNIEVENT", "EVENT_VISION_SDK")
    text = re.sub(r"\bUNI_EVENT\b", TITLE, text)
    text = re.sub(r"\bUniEvent\b", TITLE, text)
    text = text.replace("uni_event_rs", DIST)
    text = text.replace('concat!("unievent-record ",', 'concat!("event-vision-sdk-record ",')
    text = re.sub(r"UNI_EVENT", TITLE, text)
    text = re.sub(r"UniEvent", TITLE, text)
    return text


def fill(text, path):
    if path.as_posix() in TEMPLATE_TOOLS:
        return text
    return text.replace("{{SDK_NAME}}", DIST).replace("{{SDK_IMPORT}}", IMP)


def tokens(text, path, keep):
    def rep(m):
        w = m[0]
        if w in keep:
            return w
        if w == "unievent":
            return bare(path, text[m.end():m.end() + 2])
        if w[8] == "-":
            return DIST + w[8:]
        return IMP + w[8:]
    return re.sub(r"unievent[A-Za-z0-9_-]*", rep, text)


def markdown(text):
    out, fence = [], None
    for line in text.split("\n"):
        s = line.lstrip()
        if s.startswith("```"):
            fence = None if fence is not None else (s[3:].strip() or "text")
            out.append(line)
            continue
        if fence is not None:
            out.append(line)
            continue
        parts = re.split(r"(`[^`]*`)", line)
        for i, part in enumerate(parts):
            if i % 2 == 0:
                part = re.sub(r"(?<![\w/.-])unievent(?![\w/.-])", TITLE, part)
            parts[i] = part
        out.append("".join(parts))
    return "\n".join(out)


def alias(text):
    if not re.search(rf"import {IMP} as ue\b", text):
        return text
    text = text.replace(f"import {IMP} as ue", f"import {IMP} as evs")
    return re.sub(r"(?<![\w.])ue(?=\.[A-Za-z_])", "evs", text)


def pyproject(text):
    text = re.sub(r"(?ms)^\[project\.urls\]\n.*?(?=^\[)", "", text)
    text = re.sub(r'(?m)^name = "unievent"', f'name = "{DIST}"', text)
    return text


def cargo_toml(path, text):
    if path.as_posix() == "Cargo.toml":
        text = re.sub(r'(?m)^(homepage|repository) = "\{\{SDK_[A-Z]+\}\}"\n', "", text)
    return text


def manifest_refs(path, text):
    if path.name == "Cargo.toml" and path.as_posix() != "Cargo.toml":
        text = re.sub(r"(?m)^(homepage|repository)\.workspace = true\n", "", text)
    return text


def rename_paths():
    moves = []
    for f in git("ls-files").split("\n"):
        if not f or "unievent" not in f.lower():
            continue
        parts = f.split("/")
        new = []
        for i, part in enumerate(parts):
            if i == len(parts) - 1:
                stem = part.split(".")[0]
                if stem.replace("_", "-") in CRATE_FILES or part.startswith(("unievent_lz4",)):
                    new.append(part)
                else:
                    part = part.replace("_unievent", "_native")
                    new.append(re.sub(r"unievent", IMP, part))
            elif part == "unievent":
                new.append(IMP)
            else:
                new.append(part)
        target = "/".join(new)
        if target != f:
            moves.append((f, target))
    for src, dst in moves:
        (ROOT / dst).parent.mkdir(parents=True, exist_ok=True)
        git("mv", "-f", src, dst)
    return moves


def main():
    global CRATE_FILES
    keep = crates()
    CRATE_FILES = {k for k in keep if "-" in k}
    moves = rename_paths()
    changed = 0
    for f in git("ls-files").split("\n"):
        path = Path(f)
        full = ROOT / f
        if not f or f in SKIP or path.suffix.lower() in SKIP_SUFFIX or not full.is_file():
            continue
        raw = full.read_bytes()
        try:
            before = raw.decode("utf-8")
        except UnicodeDecodeError:
            continue
        text = before
        if path.name == "pyproject.toml":
            text = pyproject(text)
        text = fill(common(text), path)
        if path.suffix == ".md":
            text = markdown(text)
        text = tokens(text, path, keep)
        if path.name == "Cargo.toml":
            text = cargo_toml(path, text)
            text = manifest_refs(path, text)
        if f.startswith(ALIAS_ROOTS):
            text = alias(text)
        if text != before:
            full.write_bytes(text.encode("utf-8"))
            changed += 1
    lock = ROOT / "Cargo.lock"
    if lock.exists():
        t = lock.read_text(encoding="utf-8")
        t2 = t.replace('"unievent-studio"', f'"{DIST}-studio"')
        if t2 != t:
            lock.write_text(t2, encoding="utf-8", newline="")
    print(f"moved {len(moves)} files, edited {changed} files")


if __name__ == "__main__":
    main()
