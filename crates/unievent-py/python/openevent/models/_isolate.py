import ast
import importlib
import importlib.abc
import importlib.machinery
import importlib.util
import os
import pickle
import re
import sys
import threading
import types

PREFIX = "_oe_iso_"
_LOCK = threading.RLock()
_HYDRA = threading.RLock()
_BASES = {}
_PATH_CALLS = {"append", "insert", "extend", "remove", "clear", "pop"}
_IMPORTERS = {"import_module", "__import__"}
_PICKLE_TOPS = {"torch", "collections", "builtins", "__builtin__", "_codecs", "numpy", "omegaconf", "typing", "pathlib",
                "argparse", "copyreg", "functools", "enum", "datetime", "math", "pytorch_lightning", "lightning_fabric",
                "lightning", "torchvision", "codecs"}


def _ident(name):
    return re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name) is not None


class Codebase:
    def __init__(self, code_id, roots):
        if not _ident(code_id):
            raise ValueError(f"code id {code_id!r} is not an identifier")
        self.code_id = code_id
        self.package = PREFIX + code_id
        self.roots = tuple(os.path.realpath(r) for r in roots)
        for r in self.roots:
            if not os.path.isdir(r):
                raise FileNotFoundError(f"{r}: no code directory")
        self.tops = {}
        for r in self.roots:
            for entry in sorted(os.listdir(r)):
                full = os.path.join(r, entry)
                stem = entry[:-3] if entry.endswith(".py") and os.path.isfile(full) else entry if os.path.isdir(full) else None
                if stem is None or not _ident(stem) or stem.startswith("__"):
                    continue
                regular = os.path.isfile(full) or os.path.isfile(os.path.join(full, "__init__.py"))
                old = self.tops.get(stem)
                if old is None or (not old[1] and regular):
                    self.tops[stem] = (r, regular)
        self.lock = threading.RLock()
        self.torch_load_overrides = None

    def torch_load(self, *args, **kwargs):
        import torch
        if self.torch_load_overrides:
            kwargs = {**kwargs, **self.torch_load_overrides}
        return torch.load(*args, **kwargs)

    def owns(self, name):
        return name.split(".")[0] in self.tops

    def qualify(self, name):
        return f"{self.package}.{name}"

    def resolve(self, rel):
        parts = rel.split(".")
        if parts[0] not in self.tops:
            return None
        base = os.path.join(self.tops[parts[0]][0], *parts)
        init = os.path.join(base, "__init__.py")
        if os.path.isdir(base) and os.path.isfile(init):
            return "package", init, base
        if os.path.isfile(base + ".py"):
            return "module", base + ".py", None
        if os.path.isdir(base):
            return "namespace", None, base
        return None

    def import_module(self, name):
        with self.lock:
            return importlib.import_module(self.qualify(name))

    def unpickler(self):
        return _pickle_module(self)


TORCH_LOAD = "__oe_torch_load__"


class _Rewriter(ast.NodeTransformer):
    def __init__(self, base, torch_names=()):
        self.base = base
        self.torch_names = set(torch_names)

    def visit_Import(self, node):
        out = []
        for alias in node.names:
            if not self.base.owns(alias.name):
                out.append(ast.Import(names=[alias]))
                continue
            full = self.base.qualify(alias.name)
            if alias.asname:
                out.append(ast.Import(names=[ast.alias(name=full, asname=alias.asname)]))
            else:
                top = alias.name.split(".")[0]
                out.append(ast.Import(names=[ast.alias(name=full, asname=None)]))
                out.append(ast.ImportFrom(module=self.base.package, names=[ast.alias(name=top, asname=None)], level=0))
        for n in out:
            ast.copy_location(n, node)
        return out

    def visit_ImportFrom(self, node):
        if node.level == 0 and node.module and self.base.owns(node.module):
            node.module = self.base.qualify(node.module)
        return node

    def visit_Call(self, node):
        self.generic_visit(node)
        f = node.func
        if isinstance(f, ast.Attribute) and f.attr == "load" and isinstance(f.value, ast.Name) and f.value.id in self.torch_names:
            node.func = ast.copy_location(ast.Name(id=TORCH_LOAD, ctx=ast.Load()), f)
            return node
        name = f.attr if isinstance(f, ast.Attribute) else f.id if isinstance(f, ast.Name) else None
        if name in _IMPORTERS and node.args and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str):
            target = node.args[0].value
            if not target.startswith(".") and self.base.owns(target):
                node.args[0] = ast.copy_location(ast.Constant(self.base.qualify(target)), node.args[0])
        return node

    def visit_Expr(self, node):
        c = node.value
        if isinstance(c, ast.Call) and isinstance(c.func, ast.Attribute) and c.func.attr in _PATH_CALLS and _is_sys_path(c.func.value):
            return ast.copy_location(ast.Pass(), node)
        if (isinstance(c, ast.Call) and isinstance(c.func, ast.Attribute) and c.func.attr == "register" and isinstance(c.func.value, ast.Name)
                and c.func.value.id == "atexit"):
            return ast.copy_location(ast.Pass(), node)
        self.generic_visit(node)
        return node

    def visit_Assign(self, node):
        if any(_is_sys_path(t) or (isinstance(t, ast.Subscript) and _is_sys_path(t.value)) for t in node.targets):
            return ast.copy_location(ast.Pass(), node)
        self.generic_visit(node)
        return node

    def visit_AugAssign(self, node):
        if _is_sys_path(node.target):
            return ast.copy_location(ast.Pass(), node)
        self.generic_visit(node)
        return node


def _torch_names(tree):
    names = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            for a in n.names:
                if a.name == "torch":
                    names.add(a.asname or "torch")
    return names


def _is_sys_path(node):
    return isinstance(node, ast.Attribute) and node.attr == "path" and isinstance(node.value, ast.Name) and node.value.id == "sys"


class _Loader(importlib.abc.SourceLoader):
    def __init__(self, base, fullname, path):
        self.base, self.name, self.path = base, fullname, path

    def get_filename(self, fullname):
        return self.path

    def get_data(self, path):
        with open(path, "rb") as f:
            return f.read()

    def path_stats(self, path):
        raise OSError("bytecode cache disabled")

    def set_data(self, path, data, *, _mode=0o666):
        return None

    def get_code(self, fullname):
        tree = ast.parse(self.get_data(self.path), self.path)
        tree = ast.fix_missing_locations(_Rewriter(self.base, _torch_names(tree)).visit(tree))
        return compile(tree, self.path, "exec", dont_inherit=True)

    def exec_module(self, module):
        module.__dict__[TORCH_LOAD] = self.base.torch_load
        super().exec_module(module)


class _Namespace(importlib.abc.Loader):
    def create_module(self, spec):
        return None

    def exec_module(self, module):
        return None


class _Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if not fullname.startswith(PREFIX):
            return None
        root = fullname.split(".")[0]
        base = _BASES.get(root)
        if base is None:
            return None
        if fullname == root:
            spec = importlib.machinery.ModuleSpec(fullname, _Namespace(), is_package=True)
            spec.submodule_search_locations = []
            return spec
        found = base.resolve(fullname[len(root) + 1:])
        if found is None:
            return None
        kind, file, folder = found
        if kind == "namespace":
            spec = importlib.machinery.ModuleSpec(fullname, _Namespace(), is_package=True)
            spec.submodule_search_locations = [folder]
            return spec
        return importlib.util.spec_from_file_location(fullname, file, loader=_Loader(base, fullname, file),
                                                      submodule_search_locations=[folder] if kind == "package" else None)


_FINDER = _Finder()


def codebase(code_id, roots):
    with _LOCK:
        name = PREFIX + code_id
        found = _BASES.get(name)
        real = tuple(os.path.realpath(r) for r in roots)
        if found is not None:
            if found.roots != real:
                raise ValueError(f"code id {code_id!r} is already bound to {found.roots}, not {real}")
            return found
        base = Codebase(code_id, roots)
        _BASES[name] = base
        if _FINDER not in sys.meta_path:
            sys.meta_path.insert(0, _FINDER)
        return base


def _pickle_module(base):
    class Unpickler(pickle.Unpickler):
        def find_class(self, module, name):
            top = module.split(".")[0]
            if base.owns(module):
                module = base.qualify(module)
            elif top not in _PICKLE_TOPS:
                raise pickle.UnpicklingError(f"global {module}.{name} is not allowed in a pinned {base.code_id} checkpoint")
            return super().find_class(module, name)

    def load(file, **kw):
        return Unpickler(file, **kw).load()

    mod = types.ModuleType(f"{base.package}_pickle")
    mod.Unpickler = Unpickler
    mod.load = load
    mod.Pickler = pickle.Pickler
    mod.dump = pickle.dump
    mod.dumps = pickle.dumps
    mod.HIGHEST_PROTOCOL = pickle.HIGHEST_PROTOCOL
    mod.DEFAULT_PROTOCOL = pickle.DEFAULT_PROTOCOL
    mod.__name__ = "pickle"
    return mod


def hydra_compose(base, config_dir, config_name, overrides):
    from hydra._internal.config_loader_impl import ConfigLoaderImpl
    from hydra._internal.utils import create_config_search_path
    from hydra.types import RunMode
    from omegaconf import open_dict
    with _HYDRA:
        loader = ConfigLoaderImpl(config_search_path=create_config_search_path(config_dir))
        cfg = loader.load_configuration(config_name=config_name, overrides=list(overrides), run_mode=RunMode.RUN, from_shell=False)
        with open_dict(cfg):
            if "hydra" in cfg:
                del cfg["hydra"]
        return cfg
