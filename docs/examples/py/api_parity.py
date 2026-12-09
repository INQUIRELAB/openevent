"""Compare the type stubs shipped in the wheel with the signatures the extension reports at run time.

For every function and method a stub declares, it compares the parameter names, their kinds (positional or
keyword-only) and their defaults with ``inspect.signature`` of the runtime object. It prints each difference.
"""
import ast
import inspect
import pathlib

import event_vision_sdk

PKG = pathlib.Path(event_vision_sdk.__file__).parent
MODULES = {"_native.pyi": event_vision_sdk, "__init__.pyi": event_vision_sdk, "archive.pyi": event_vision_sdk.archive, "live.pyi": event_vision_sdk.live}
KINDS = {"posonly": inspect.Parameter.POSITIONAL_ONLY, "args": inspect.Parameter.POSITIONAL_OR_KEYWORD, "kwonly": inspect.Parameter.KEYWORD_ONLY}


def stub_params(fn):
    """(name, kind, default) for each parameter of a stub ``def``, without ``self`` and ``cls``."""
    a = fn.args
    out = []
    positional = [(p, "posonly") for p in a.posonlyargs] + [(p, "args") for p in a.args]
    defaults = [None] * (len(positional) - len(a.defaults)) + list(a.defaults)
    for (p, kind), d in zip(positional, defaults):
        out.append((p.arg, KINDS[kind], d))
    if a.vararg:
        out.append((a.vararg.arg, inspect.Parameter.VAR_POSITIONAL, None))
    for p, d in zip(a.kwonlyargs, a.kw_defaults):
        out.append((p.arg, KINDS["kwonly"], d))
    if a.kwarg:
        out.append((a.kwarg.arg, inspect.Parameter.VAR_KEYWORD, None))
    return [p for p in out if p[0] not in ("self", "cls")]


def literal(node):
    try:
        return ast.literal_eval(node)
    except ValueError:
        return ast.unparse(node)


def compare(label, fn, obj):
    try:
        sig = inspect.signature(obj)
    except (TypeError, ValueError):
        return [f"{label}: no runtime signature"]
    runtime = [p for p in sig.parameters.values() if p.name not in ("self", "cls", "$self", "$cls")]
    stub = stub_params(fn)
    problems = []
    if [p.name for p in runtime] != [p[0] for p in stub]:
        problems.append(f"{label}: stub ({', '.join(p[0] for p in stub)}) vs runtime ({', '.join(p.name for p in runtime)})")
        return problems
    for r, (name, kind, default) in zip(runtime, stub):
        if r.kind != kind:
            problems.append(f"{label}({name}): stub {kind.description}, runtime {r.kind.description}")
        has_stub_default = default is not None
        has_runtime_default = r.default is not inspect.Parameter.empty
        if has_stub_default != has_runtime_default:
            problems.append(f"{label}({name}): default in stub {has_stub_default}, at run time {has_runtime_default}")
        elif has_stub_default and literal(default) != r.default and literal(default) != Ellipsis:
            problems.append(f"{label}({name}): stub default {literal(default)!r}, runtime {r.default!r}")
    return problems


checked, overloads, problems = 0, 0, []
for stub_file, module in MODULES.items():
    tree = ast.parse((PKG / stub_file).read_text())
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            if any(isinstance(d, ast.Name) and d.id == "overload" for d in node.decorator_list):
                overloads += 1
                continue
            obj = getattr(module, node.name, None)
            if obj is None:
                problems.append(f"{stub_file}: {node.name} missing at run time")
                continue
            checked += 1
            problems += compare(f"{module.__name__}.{node.name}", node, obj)
        elif isinstance(node, ast.ClassDef):
            cls = getattr(module, node.name, None)
            if cls is None:
                if not node.name.startswith("_"):
                    problems.append(f"{stub_file}: class {node.name} missing at run time")
                continue
            for item in node.body:
                if not isinstance(item, ast.FunctionDef) or any(isinstance(d, ast.Name) and d.id in ("property", "overload") for d in item.decorator_list):
                    continue
                if item.name.startswith("__") and item.name not in ("__new__",):
                    continue
                target = cls if item.name == "__new__" else getattr(cls, item.name, None)
                if target is None:
                    problems.append(f"{module.__name__}.{node.name}.{item.name} missing at run time")
                    continue
                checked += 1
                problems += compare(f"{module.__name__}.{node.name}.{item.name}", item, target)

missing = [n for n in event_vision_sdk.__all__ if not hasattr(event_vision_sdk, n)]
print(f"event_vision_sdk {event_vision_sdk.__version__}: {len(event_vision_sdk.__all__)} names in __all__, {len(missing)} missing")
print(f"{checked} stub functions and methods compared with their runtime signatures ({overloads} overloads skipped)")
for p in problems:
    print("  " + p)
print(f"{len(problems)} differences")
