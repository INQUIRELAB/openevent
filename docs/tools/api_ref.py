import argparse
import ast
import importlib
import inspect
import json
import os
import re
import sys

MODULES = ["event_vision_sdk", "event_vision_sdk.datasets", "event_vision_sdk.models", "event_vision_sdk.metrics", "event_vision_sdk.torch", "event_vision_sdk.transforms",
           "event_vision_sdk.repr", "event_vision_sdk.lightning", "event_vision_sdk.hf", "event_vision_sdk.arrow", "event_vision_sdk.tonic", "event_vision_sdk.openeb",
           "event_vision_sdk.ops", "event_vision_sdk.archive", "event_vision_sdk.live", "event_vision_sdk.evidence", "event_vision_sdk.agent"]

INTRO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "api_intro")


def stub_index(module):
    pkg = os.path.dirname(importlib.import_module("event_vision_sdk").__file__)
    leaf = module.split(".")[-1]
    candidates = [os.path.join(pkg, "__init__.pyi")] if module == "event_vision_sdk" else [os.path.join(pkg, leaf + ".pyi")]
    if module in ("event_vision_sdk", "event_vision_sdk.live"):
        candidates.append(os.path.join(pkg, "_native.pyi"))
    index = {}
    for path in candidates:
        if not os.path.exists(path):
            continue
        tree = ast.parse(open(path, encoding="utf-8").read())
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                index.setdefault(node.name, node)
            if isinstance(node, ast.ClassDef) and path.endswith("_native.pyi") and node.name == "live" and module == "event_vision_sdk.live":
                for sub in node.body:
                    if isinstance(sub, (ast.FunctionDef, ast.ClassDef)):
                        index.setdefault(sub.name, sub)
    return index


def stub_signature(node):
    if node is None or not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        return None
    args = ast.unparse(node.args)
    ret = f" -> {ast.unparse(node.returns)}" if node.returns is not None else ""
    return f"({args}){ret}"


def stub_methods(node):
    if not isinstance(node, ast.ClassDef):
        return {}
    out = {}
    for sub in node.body:
        if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)):
            out.setdefault(sub.name, sub)
    return out


def runtime_signature(obj):
    try:
        return str(inspect.signature(obj))
    except (TypeError, ValueError):
        return None


def own_doc(obj):
    doc = obj.__dict__.get("__doc__") if isinstance(obj, type) else getattr(obj, "__doc__", None)
    if not isinstance(doc, str) or not doc.strip():
        return None
    if not isinstance(obj, type) and not callable(obj):
        return None
    return inspect.cleandoc(doc)


def strip_self(sig):
    if sig is None:
        return None
    return re.sub(r"^\((self|cls)(: [^,)]*)?(, )?", "(", sig)


def escape_outside_code(line):
    parts = re.split(r"(`[^`]*`)", line)
    return "".join(p if i % 2 else p.replace("<", "&lt;").replace(">", "&gt;") for i, p in enumerate(parts))


def doc_block(doc):
    lines = doc.splitlines()
    out, in_code = [], False
    for line in lines:
        if line.lstrip().startswith(">>>") and not in_code:
            out.append("```text")
            in_code = True
        elif in_code and not line.strip():
            out.append("```")
            in_code = False
        out.append(line if in_code else escape_outside_code(line))
    if in_code:
        out.append("```")
    return "\n".join(out)


def describe_class(cls, stub, stats, lines, qual):
    methods = stub_methods(stub)
    names = sorted(n for n in set(dir(cls)) | set(methods) if not n.startswith("_"))
    for name in names:
        try:
            member = inspect.getattr_static(cls, name)
        except AttributeError:
            member = None
        target = getattr(cls, name, None)
        kind = "property" if isinstance(member, property) or type(member).__name__ in ("getset_descriptor", "member_descriptor") else "method"
        if kind == "method" and not callable(target):
            kind = "attribute"
        defined_here = name in cls.__dict__ or name in methods
        if not defined_here:
            continue
        sig = stub_signature(methods.get(name)) or (runtime_signature(target) if callable(target) else None)
        sig = strip_self(sig)
        doc = None
        if member is not None:
            raw = getattr(member, "__doc__", None)
            if isinstance(member, (staticmethod, classmethod)):
                raw = member.__func__.__doc__
            if isinstance(raw, str) and raw.strip() and raw != type(member).__doc__ and raw != getattr(type(target), "__doc__", None):
                doc = inspect.cleandoc(raw)
        stats["members"] += 1
        stats["members_doc" if doc else "members_sig"] += 1
        head = f"{qual}.{name}{sig}" if kind == "method" and sig else f"{qual}.{name}"
        lines.append(f"- `{head}`" + (" (property)" if kind == "property" else ""))
        if doc:
            lines.append("")
            lines.extend("  " + l if l.strip() else "" for l in doc_block(doc).splitlines())
            lines.append("")


def describe(module_name, out_dir, stats):
    module = importlib.import_module(module_name)
    stubs = stub_index(module_name)
    names = list(getattr(module, "__all__", []))
    submodules = []
    lines = [f"# `{module_name}`", ""]
    mdoc = inspect.cleandoc(module.__doc__) if isinstance(module.__doc__, str) and module.__doc__.strip() else None
    if mdoc:
        lines += [doc_block(mdoc), ""]
    intro = os.path.join(INTRO, f"{module_name}.md")
    kept = ""
    if os.path.exists(intro):
        lines += [open(intro, encoding="utf-8").read().rstrip(), "", "## Signatures", ""]
        kept = f" The text above this section is hand-written in `docs/api_intro/{module_name}.md` and kept when the page is regenerated."
    lines += ["Generated by `docs/tools/api_ref.py` from the installed package: signatures from the `.pyi` stubs where they exist, "
              "otherwise from `inspect.signature`, and the text each object carries. A name with no text lists its signature only." + kept, ""]
    entries = []
    for name in names:
        obj = getattr(module, name)
        if inspect.ismodule(obj) or type(obj).__name__ == "module":
            submodules.append(name)
            continue
        entries.append((name, obj))
    if submodules:
        lines.append("Submodules: " + ", ".join(f"[`{module_name}.{s}`]({module_name}.{s}.md)" if f"{module_name}.{s}" in MODULES
                                                 else f"`{module_name}.{s}`" for s in submodules))
        lines.append("")
    for name, obj in entries:
        stub = stubs.get(name)
        qual = f"{module_name}.{name}"
        if isinstance(obj, type):
            sig = strip_self(stub_signature(stub_methods(stub).get("__init__")) or runtime_signature(obj))
            kind = "class"
        elif callable(obj):
            sig = stub_signature(stub) or runtime_signature(obj)
            kind = "function"
        else:
            sig = None
            kind = "constant"
        doc = own_doc(obj)
        stats["names"] += 1
        stats["doc" if doc else "sig"] += 1
        if not doc:
            stats["undocumented"].append(qual)
        lines.append(f"## `{name}`")
        lines.append("")
        if kind == "constant":
            text = re.sub(r" at 0x[0-9a-f]+", "", repr(obj))
            if len(text) > 300:
                text = text[:300] + " ..."
            lines += [f"Constant of type `{type(obj).__name__}`:", "", "```text", text, "```", ""]
        else:
            lines += ["<!-- no-run: signature listing, not code -->", "```python", f"{'class ' if kind == 'class' else ''}{qual}{sig or '(...)'}", "```", ""]
        if doc:
            lines += [doc_block(doc), ""]
        if kind == "class":
            before = len(lines)
            describe_class(obj, stub, stats, lines, name)
            if len(lines) > before:
                lines.insert(before, "")
                lines.insert(before, "Members:")
                lines.append("")
    path = os.path.join(out_dir, f"{module_name}.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines).rstrip() + "\n")
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "..", "src", "reference", "python"))
    ap.add_argument("--stats")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    index = ["# Python API reference", "",
             "One page per public module of OpenEvent's Python package (`import openevent`, also importable as `event_vision_sdk`), generated from the "
             "installed package by `docs/tools/api_ref.py`. Regenerate it after any API change:", "",
             "```bash", "python docs/tools/api_ref.py", "```", "",
             "| Module | Public names | With text |", "|---|---|---|"]
    totals = {"names": 0, "doc": 0, "sig": 0, "members": 0, "members_doc": 0, "members_sig": 0, "undocumented": []}
    per = {}
    for name in MODULES:
        stats = {"names": 0, "doc": 0, "sig": 0, "members": 0, "members_doc": 0, "members_sig": 0, "undocumented": []}
        describe(name, args.out, stats)
        per[name] = stats
        index.append(f"| [`{name}`]({name}.md) | {stats['names']} | {stats['doc']} |")
        for k in totals:
            totals[k] += stats[k]
    index += ["", "The hand-written overview with call semantics is [Python API](../python-api.md)."]
    with open(os.path.join(args.out, "index.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(index) + "\n")
    summary = {k: v for k, v in totals.items() if k != "undocumented"}
    summary["per_module"] = {m: {k: v for k, v in s.items() if k != "undocumented"} for m, s in per.items()}
    summary["undocumented"] = totals["undocumented"]
    if args.stats:
        with open(args.stats, "w") as f:
            json.dump(summary, f, indent=1)
    print(json.dumps({k: v for k, v in summary.items() if k not in ("per_module", "undocumented")}))


if __name__ == "__main__":
    sys.exit(main())
