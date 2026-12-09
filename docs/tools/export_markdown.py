import argparse
import os
import re
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.abspath(os.path.join(HERE, "..", "src"))
INCLUDE = re.compile(r"\{\{#include\s+([^}\s]+)\s*\}\}")
ANCHOR = re.compile(r"ANCHOR(?:_END)?:\s*[\w-]+")


def select(text, spec, where):
    lines = text.splitlines()
    if spec is None:
        return "\n".join(l for l in lines if not ANCHOR.search(l))
    if re.fullmatch(r"\d*(:\d*)?", spec):
        a, _, b = spec.partition(":")
        if ":" not in spec:
            start = end = int(a)
        else:
            start, end = int(a) if a else 1, int(b) if b else len(lines)
        return "\n".join(lines[start - 1:end])
    start = end = None
    for i, l in enumerate(lines):
        if re.search(r"ANCHOR:\s*" + re.escape(spec) + r"\b", l):
            start = i + 1
        elif start is not None and re.search(r"ANCHOR_END:\s*" + re.escape(spec) + r"\b", l):
            end = i
            break
    if start is None or end is None:
        sys.exit(f"anchor {spec!r} not found ({where})")
    return "\n".join(l for l in lines[start:end] if not ANCHOR.search(l))


def expand(text, base, depth=0):
    if depth > 10:
        sys.exit(f"include depth over 10 under {base}")

    def sub(m):
        rel, _, spec = m.group(1).partition(":")
        path = os.path.normpath(os.path.join(base, rel))
        if not os.path.isfile(path):
            sys.exit(f"missing include {m.group(1)} from {base}")
        body = select(open(path, encoding="utf-8").read(), spec or None, path)
        return expand(body, os.path.dirname(path), depth + 1)

    return INCLUDE.sub(sub, text)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--name", default="Event Vision SDK")
    ap.add_argument("--import-name", default="event_vision_sdk")
    args = ap.parse_args()
    out = os.path.abspath(args.out)
    if os.path.exists(out):
        shutil.rmtree(out)
    shutil.copytree(SRC, out)
    pages = includes = 0
    for dirpath, _, files in os.walk(out):
        for name in files:
            if not name.endswith(".md"):
                continue
            path = os.path.join(dirpath, name)
            text = open(path, encoding="utf-8").read()
            includes += len(INCLUDE.findall(text))
            src_dir = os.path.join(SRC, os.path.relpath(dirpath, out))
            new = expand(text, src_dir).replace("{{SDK_NAME}}", args.name).replace("{{SDK_IMPORT}}", args.import_name)
            if new != text:
                open(path, "w", encoding="utf-8").write(new)
            pages += 1
    left = []
    for dirpath, _, files in os.walk(out):
        for name in files:
            if name.endswith(".md"):
                text = open(os.path.join(dirpath, name), encoding="utf-8").read()
                for token in ("{{#", "{{SDK_NAME}}", "{{SDK_IMPORT}}"):
                    if token in text:
                        left.append((os.path.relpath(os.path.join(dirpath, name), out), token))
    print(f"pages={pages} includes_expanded={includes} leftover={len(left)}")
    for item in left[:20]:
        print(item)
    return 1 if left else 0


if __name__ == "__main__":
    sys.exit(main())
