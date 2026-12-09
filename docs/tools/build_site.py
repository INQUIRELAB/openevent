import argparse
import html.parser
import json
import os
import shutil
import subprocess
import sys
import urllib.parse

HERE = os.path.dirname(os.path.abspath(__file__))
DOCS = os.path.abspath(os.path.join(HERE, ".."))


class Links(html.parser.HTMLParser):
    def __init__(self):
        super().__init__()
        self.links, self.ids = [], set()

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if a.get("id"):
            self.ids.add(a["id"])
        if tag == "a" and a.get("name"):
            self.ids.add(a["name"])
        for key in ("href", "src"):
            if a.get(key):
                self.links.append(a[key])


def parse(path, cache):
    if path not in cache:
        p = Links()
        p.feed(open(path, encoding="utf-8", errors="replace").read())
        cache[path] = p
    return cache[path]


def check_links(book):
    cache, broken, checked = {}, [], 0
    for dirpath, _, files in os.walk(book):
        for name in files:
            if not name.endswith(".html") or name == "404.html":
                continue
            page = os.path.join(dirpath, name)
            for link in parse(page, cache).links:
                url = urllib.parse.urlparse(link)
                if url.scheme or link.startswith("//") or link.startswith("javascript:"):
                    continue
                checked += 1
                target = page if not url.path else os.path.normpath(os.path.join(os.path.dirname(page), urllib.parse.unquote(url.path)))
                if os.path.isdir(target):
                    target = os.path.join(target, "index.html")
                if not os.path.exists(target):
                    broken.append({"page": os.path.relpath(page, book), "link": link, "why": "missing file"})
                    continue
                if url.fragment and target.endswith(".html") and url.fragment not in parse(target, cache).ids:
                    broken.append({"page": os.path.relpath(page, book), "link": link, "why": "missing anchor"})
    return checked, broken


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mdbook", default=os.environ.get("MDBOOK", "mdbook"))
    ap.add_argument("--name", default="OpenEvent")
    ap.add_argument("--import-name", default="openevent")
    ap.add_argument("--work", required=True)
    ap.add_argument("--report")
    args = ap.parse_args()
    work = os.path.abspath(args.work)
    if os.path.exists(work):
        shutil.rmtree(work)
    shutil.copytree(DOCS, os.path.join(work, "docs"), ignore=shutil.ignore_patterns("book", "tools"))
    for sub in ("examples",):
        src = os.path.join(DOCS, "..", sub)
        if os.path.isdir(src):
            shutil.copytree(src, os.path.join(work, sub))
    root = os.path.join(work, "docs")
    for dirpath, _, files in os.walk(root):
        for name in files:
            if name.endswith((".md", ".toml")):
                path = os.path.join(dirpath, name)
                text = open(path, encoding="utf-8").read()
                new = text.replace("{{SDK_NAME}}", args.name).replace("{{SDK_IMPORT}}", args.import_name)
                if new != text:
                    open(path, "w", encoding="utf-8").write(new)
    p = subprocess.run([args.mdbook, "build", root], capture_output=True, text=True)
    log = p.stdout + p.stderr
    warnings = [l for l in log.splitlines() if any(w in ("WARN", "ERROR") for w in l.split()[:3])]
    book = os.path.join(root, "book")
    checked, broken = check_links(book) if p.returncode == 0 else (0, [])
    report = {"mdbook_exit": p.returncode, "warnings": warnings, "links_checked": checked, "broken": broken,
              "pages": sum(f.endswith(".html") for _, _, fs in os.walk(book) for f in fs) if p.returncode == 0 else 0, "book": book}
    if args.report:
        json.dump(report, open(args.report, "w"), indent=1)
    print(json.dumps({k: v for k, v in report.items() if k != "broken"} | {"broken": len(broken)}))
    for b in broken[:40]:
        print(b)
    return 0 if p.returncode == 0 and not warnings and not broken else 1


if __name__ == "__main__":
    sys.exit(main())
