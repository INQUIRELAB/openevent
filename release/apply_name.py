#!/usr/bin/env python3
import json
import re
import subprocess
import sys
from pathlib import Path

INTERNAL = "unievent"
ROOT = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else Path(__file__).resolve().parents[1]
NAME_RE = re.compile(r"[a-z][a-z0-9]*(-[a-z0-9]+)*")


def fields(path):
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        m = re.match(r'\s*([a-z_]+)\s*=\s*"([^"]*)"\s*$', line)
        if m:
            out[m[1]] = m[2]
    return out


def config():
    v = fields(ROOT / "release" / "name.toml")
    name = v.get("name", "")
    if not NAME_RE.fullmatch(name) or INTERNAL in name or len(name) > 40:
        sys.exit(f"release/name.toml: name {name!r} is not set, not a lowercase package name, or contains the internal name")
    return {
        "name": name,
        "import": name.replace("-", "_"),
        "repository": v.get("repository", "").replace("{name}", name),
        "homepage": v.get("homepage", "").replace("{name}", name),
        "documentation": v.get("documentation", "").replace("{name}", name),
    }


def edit(path, fn):
    text = path.read_text(encoding="utf-8")
    new = fn(text)
    if new != text:
        path.write_text(new, encoding="utf-8", newline="")


def tokens(text, c):
    return (text.replace("{{SDK_NAME}}", c["name"]).replace("{{SDK_IMPORT}}", c["import"])
            .replace("{{SDK_REPOSITORY}}", c["repository"]).replace("{{SDK_HOMEPAGE}}", c["homepage"])
            .replace("{{SDK_DOCUMENTATION}}", c["documentation"]))


def members():
    text = (ROOT / "Cargo.toml").read_text(encoding="utf-8")
    block = re.search(r"members\s*=\s*\[(.*?)\]", text, re.S)[1]
    return [ROOT / m for m in re.findall(r'"([^"]+)"', block)]


def manifest(text, c, version):
    pub = lambda s: c["name"] + s[len(INTERNAL):]
    out, table = [], ""
    for line in text.splitlines(keepends=True):
        h = re.match(r"\s*\[+([^\]]+)\]+", line)
        if h:
            table = h[1].strip()
        m = re.match(r'(\s*name\s*=\s*")(unievent(-[a-z0-9-]+)?)(".*)', line, re.S)
        if m and table in ("package", "bin", "lib"):
            line = m[1] + pub(m[2]) + m[4]
        d = re.match(r'(\s*)(unievent-[a-z0-9-]+)(\s*=\s*\{)(.*)(\}.*)', line, re.S)
        if d and table.endswith("dependencies") and "workspace = true" not in d[4] and "package =" not in d[4]:
            extra = f' package = "{pub(d[2])}",'
            if "dev-dependencies" not in table and "version" not in d[4]:
                extra += f' version = "={version}",'
            line = d[1] + d[2] + d[3] + extra + d[4] + d[5]
        line = re.sub(r'^(\s*name\s*=\s*")_unievent(")', r"\1_native\2", line)
        out.append(line)
    return tokens("".join(out), c)


def lock_externals(text):
    pkgs = re.findall(r'\[\[package\]\]\nname = "([^"]+)"\nversion = "([^"]+)"\n(source = "[^"]+")?', text.replace("\r\n", "\n"))
    return sorted((n, v) for n, v, s in pkgs if s)


def python_package(c):
    crate = ROOT / "crates" / "unievent-py"
    pkg = crate / "python" / INTERNAL
    if pkg.exists():
        pkg.rename(crate / "python" / c["import"])
    pkg = crate / "python" / c["import"]
    stub = pkg / "_unievent.pyi"
    if stub.exists():
        stub.rename(pkg / "_native.pyi")
    imp = c["import"]

    def py(text):
        text = text.replace("unievent._unievent", f"{imp}._native")
        text = re.sub(r"\b_unievent\b", "_native", text)
        return re.sub(r"\bunievent\b", imp, text)

    for f in list(pkg.rglob("*.py")) + list(pkg.rglob("*.pyi")):
        edit(f, py)

    def rs(text):
        text = text.replace('"unievent._unievent"', f'"{imp}._native"').replace("`unievent._unievent`", f"`{imp}._native`")
        text = text.replace("fn _unievent(", "fn _native(").replace("create_exception!(_unievent,", "create_exception!(_native,")
        text = re.sub(r'module = "unievent(\.[a-z_]+)?"', lambda m: f'module = "{imp}{m[1] or ""}"', text)
        text = text.replace('py.import("unievent.', f'py.import("{imp}.').replace('"expected unievent.', f'"expected {imp}.')
        return text

    for f in (crate / "src").rglob("*.rs"):
        edit(f, rs)

    def pyproject(text):
        text = re.sub(r'(?m)^name = "unievent"', f'name = "{c["name"]}"', text)
        text = text.replace('module-name = "unievent._unievent"', f'module-name = "{imp}._native"')
        text = text.replace("python/unievent/", f"python/{imp}/")
        text = re.sub(r"'unievent\[", f"'{c['name']}[", text)
        return tokens(text, c)

    edit(crate / "pyproject.toml", pyproject)
    edit(crate / "README.md", lambda t: tokens(t, c))


def main():
    c = config()
    root_toml = (ROOT / "Cargo.toml").read_text(encoding="utf-8")
    version = re.search(r'\[workspace\.package\][^\[]*?version\s*=\s*"([^"]+)"', root_toml, re.S)[1]

    def root(text):
        def dep(m):
            body = m[3]
            if "package =" not in body:
                body = f' package = "{c["name"]}{m[1][len(INTERNAL):]}", version = "={version}",' + body
            return f"{m[1]}{m[2]}{body}{m[4]}"
        text = re.sub(r'(?m)^(unievent-[a-z0-9-]+)(\s*=\s*\{)(.*)(\})', dep, text)
        return tokens(text, c)

    edit(ROOT / "Cargo.toml", root)
    for m in members():
        edit(m / "Cargo.toml", lambda t: manifest(t, c, version))
    lock = ROOT / "Cargo.lock"
    before = lock_externals(lock.read_text(encoding="utf-8"))
    edit(lock, lambda t: re.sub(r'"unievent(-[a-z0-9-]+)"', lambda m: f'"{c["name"]}{m[1]}"', t))
    subprocess.run(["cargo", "metadata", "--format-version", "1", "--no-deps"], cwd=ROOT, check=True, stdout=subprocess.DEVNULL)
    subprocess.run(["cargo", "metadata", "--format-version", "1"], cwd=ROOT, check=True, stdout=subprocess.DEVNULL)
    after = lock_externals(lock.read_text(encoding="utf-8"))
    if before != after:
        sys.exit("Cargo.lock: renaming changed a third-party dependency version")
    python_package(c)
    for f in [ROOT / "README.md", ROOT / "docs" / "book.toml"] + list((ROOT / "docs" / "src").rglob("*.md")):
        edit(f, lambda t: tokens(t, c))
    print(json.dumps(c))


if __name__ == "__main__":
    main()
