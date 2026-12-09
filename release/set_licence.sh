#!/usr/bin/env bash
set -euo pipefail
case "${1:-}" in
  apache) expr="Apache-2.0"; files="LICENSE-APACHE" ;;
  mit) expr="MIT"; files="LICENSE-MIT" ;;
  dual) expr="MIT OR Apache-2.0"; files="LICENSE-APACHE LICENSE-MIT" ;;
  *) echo "usage: release/set_licence.sh apache|mit|dual" >&2; exit 2 ;;
esac
root="$(cd "$(dirname "$0")/.." && pwd)"
PY="$(command -v python3 || command -v python)"
"$PY" - "$root" "$expr" $files <<'EOF'
import re
import shutil
import sys
from pathlib import Path

root, expr, files = Path(sys.argv[1]), sys.argv[2], sys.argv[3:]
names = {"LICENSE-APACHE": "the Apache License, Version 2.0", "LICENSE-MIT": "the MIT licence"}


def edit(path, fn):
    text = path.read_text(encoding="utf-8")
    new = fn(text)
    if new != text:
        path.write_text(new, encoding="utf-8", newline="")


def place(directory):
    for f in ("LICENSE-APACHE", "LICENSE-MIT"):
        target = directory / f
        if f in files:
            shutil.copyfile(root / "release" / "licences" / f, target)
        elif target.exists():
            target.unlink()


def workspace(text):
    text = re.sub(r'(?m)^license = "[^"]*"\n', "", text)
    return re.sub(r'(?m)^(rust-version = "[^"]*"\n)', rf'\1license = "{expr}"\n', text, count=1)


def crate(text):
    if "license.workspace = true" not in text:
        text = re.sub(r"(?m)^(rust-version\.workspace = true\n)", r"\1license.workspace = true\n", text, count=1)
    return re.sub(r"(?m)^publish\.workspace = true\n", 'publish = ["crates-io"]\n', text, count=1)


def pyproject(text):
    text = re.sub(r'(?m)^license(-files)? = .*\n', "", text)
    text = re.sub(r'(?m)^(requires-python = "[^"]*"\n)', rf'\1license = "{expr}"\nlicense-files = ["LICENSE-*"]\n', text, count=1)
    return re.sub(r'(?m)^    "Private :: [^"]*",\n', "", text)


def readme(text):
    if len(files) == 2:
        body = ("Licensed under either of the Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE)) or the MIT "
                "licence ([LICENSE-MIT](LICENSE-MIT)), at your option.\n\nUnless you explicitly state otherwise, any "
                "contribution intentionally submitted for inclusion in the work by you, as defined in the Apache-2.0 "
                "licence, shall be dual licensed as above, without any additional terms or conditions.\n")
    else:
        body = f"Licensed under {names[files[0]]} ([{files[0]}]({files[0]})).\n"
    new, n = re.subn(r"(?ms)^## (Licen[cs]e)\n\n.*?(?=^## |\Z)", lambda m: "## " + m.group(1) + "\n\n" + body + "\n", text)
    if n == 0:
        new = text.rstrip("\n") + "\n\n## License\n\n" + body
    elif n != 1:
        sys.exit("README has more than one '## License' section")
    return new.rstrip("\n") + "\n"


edit(root / "Cargo.toml", workspace)
place(root)
published = []
for manifest in sorted(root.glob("crates/*/Cargo.toml")) + sorted(root.glob("apps/*/Cargo.toml")):
    if re.search(r"(?ms)^\[package\.metadata\.release\]\s*\npublish = true", manifest.read_text(encoding="utf-8")):
        edit(manifest, crate)
        place(manifest.parent)
        published.append(manifest.parent.name)
py = root / "crates" / "unievent-py"
edit(py / "pyproject.toml", pyproject)
place(py)
edit(py / "README.md", readme)
print(f"licence {expr}: {len(published)} crates and the wheel")
EOF
