"""Check the installed stubs against the installed native module in wheel pytest."""
import ast
from pathlib import Path
import typing

import numpy as np
import numpy.typing as npt
import pytest

import event_vision_sdk as ue
from event_vision_sdk import _native as native


PACKAGE = Path(ue.__file__).parent
OMITTED = object()
UNKNOWN_BOOL = object()
UNKNOWN_STR = object()


def stub_tree(name):
    return ast.parse((PACKAGE / name).read_text())


def stub_namespace(tree):
    # Resolve annotation aliases using real classes, rather than executing stub
    # classes whose instances would never be returned by the native extension.
    namespace = dict(vars(typing), **vars(native), np=np, npt=npt)
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target = node.targets[0]
            if isinstance(target, ast.Name) and target.id.startswith("_"):
                namespace[target.id] = eval(compile(ast.Expression(node.value), "<stub>", "eval"), namespace)
    return namespace


def annotation_type(node, namespace):
    return eval(compile(ast.Expression(node), "<stub>", "eval"), namespace)


def matches(value, annotation):
    origin = typing.get_origin(annotation)
    args = typing.get_args(annotation)
    if annotation is typing.Any:
        return True
    if origin is typing.Literal:
        return any(type(value) is type(option) and value == option for option in args)
    if origin is typing.Union:
        return any(matches(value, option) for option in args)
    if origin is tuple:
        return isinstance(value, tuple) and len(value) == len(args) and all(matches(v, t) for v, t in zip(value, args))
    if origin is dict:
        return isinstance(value, dict) and all(matches(k, args[0]) and matches(v, args[1]) for k, v in value.items())
    if origin is np.ndarray:
        return isinstance(value, np.ndarray) and value.dtype == np.dtype(typing.get_args(args[1])[0])
    if origin is npt.NDArray:
        return isinstance(value, np.ndarray) and value.dtype == np.dtype(args[0])
    return isinstance(value, annotation)


def represent_return_type(kind, sparse=OMITTED, report=OMITTED, required=True):
    tree = stub_tree("_native.pyi")
    namespace = stub_namespace(tree)
    supplied = {"kind": kind}
    supplied.update({k: v for k, v in (("sparse", sparse), ("report", report)) if v is not OMITTED})
    for node in tree.body:
        if not isinstance(node, ast.FunctionDef) or node.name != "represent":
            continue
        args = node.args
        positional = args.posonlyargs + args.args
        defaults = dict(zip([arg.arg for arg in positional[-len(args.defaults):]], args.defaults)) if args.defaults else {}
        defaults.update({arg.arg: default for arg, default in zip(args.kwonlyargs, args.kw_defaults) if default is not None})
        declared = {arg.arg: arg for arg in positional + args.kwonlyargs if arg.arg != "events"}
        applicable = True
        for name, arg in declared.items():
            if name not in supplied:
                if name not in defaults:
                    applicable = False
                continue
            annotation = annotation_type(arg.annotation, namespace)
            value = supplied[name]
            if value is UNKNOWN_BOOL:
                applicable &= annotation is bool
            elif value is UNKNOWN_STR:
                applicable &= annotation is str
            else:
                applicable &= matches(value, annotation)
        applicable &= args.kwarg is not None or all(name in declared for name in supplied)
        if applicable:
            return annotation_type(node.returns, namespace)
    if required:
        pytest.fail(f"no represent overload accepts kind={kind!r}, sparse={sparse!r}, report={report!r}")
    return None


def sample_events():
    return ue.Events.from_arrays([1, 2], [2, 1], [0, 1], [100, 200], (4, 4))


@pytest.mark.parametrize("sparse", [OMITTED, False, True], ids=["default", "dense", "sparse"])
@pytest.mark.parametrize("report", [OMITTED, False, True], ids=["default", "plain", "report"])
def test_represent_stub_matches_runtime_return(sparse, report):
    kwargs = {k: v for k, v in (("sparse", sparse), ("report", report)) if v is not OMITTED}
    result = ue.represent(sample_events(), "voxel", **kwargs)
    annotation = represent_return_type("voxel", sparse, report)
    # NDArray's shape parameter is Any; the payload/report itself must be typed.
    payload = typing.get_args(annotation)[0] if typing.get_origin(annotation) is tuple else annotation
    assert payload is not typing.Any, "STUB_REPRESENT_PAYLOAD_MUST_BE_TYPED"
    assert matches(result, annotation), "STUB_REPRESENT_RETURN_MUST_MATCH_RUNTIME"


@pytest.mark.parametrize("kind", ["event_count", "time_surface"])
@pytest.mark.parametrize("report", [OMITTED, False, True], ids=["default", "plain", "report"])
def test_dense_representation_stubs(kind, report):
    kwargs = {} if report is OMITTED else {"report": report}
    result = ue.represent(sample_events(), kind, **kwargs)
    assert matches(result, represent_return_type(kind, report=report)), "STUB_DENSE_RETURN_MUST_MATCH_RUNTIME"


@pytest.mark.parametrize("unknown_sparse,unknown_report", [(True, False), (False, True), (True, True)])
def test_represent_stub_accepts_boolean_variables(unknown_sparse, unknown_report):
    for sparse in [False, True]:
        for report in [False, True]:
            annotation = represent_return_type("voxel", UNKNOWN_BOOL if unknown_sparse else sparse,
                                               UNKNOWN_BOOL if unknown_report else report)
            result = ue.represent(sample_events(), "voxel", sparse=sparse, report=report)
            assert matches(result, annotation), "STUB_BOOLEAN_VARIABLE_RETURN_MUST_MATCH_RUNTIME"


@pytest.mark.parametrize("sparse", [True, UNKNOWN_BOOL], ids=["literal", "variable"])
@pytest.mark.parametrize("report", [OMITTED, False, True, UNKNOWN_BOOL], ids=["default", "plain", "report", "variable"])
def test_represent_stub_accepts_string_kind(sparse, report):
    annotation = represent_return_type(UNKNOWN_STR, sparse, report, required=False)
    payload = ue.SparseTensor if sparse is True else typing.Union[npt.NDArray[np.float32], ue.SparseTensor]
    if report is UNKNOWN_BOOL:
        expected = typing.Union[payload, typing.Tuple[payload, dict[str, int]]]
    elif report is True:
        expected = typing.Tuple[payload, dict[str, int]]
    else:
        expected = payload
    results = []
    for actual_sparse in [False, True] if sparse is UNKNOWN_BOOL else [sparse]:
        for actual_report in [False, True] if report is UNKNOWN_BOOL else [report]:
            kwargs = {"sparse": actual_sparse}
            if actual_report is not OMITTED:
                kwargs["report"] = actual_report
            results.append(ue.represent(sample_events(), "voxel", **kwargs))
    assert annotation == expected and all(matches(result, annotation) for result in results), "STUB_STRING_KIND_RETURN_MUST_MATCH_RUNTIME"


@pytest.mark.parametrize("kind", ["event_count", "time_surface"])
@pytest.mark.parametrize("sparse", [False, True])
def test_sparse_parameter_is_rejected_for_other_kinds(kind, sparse):
    with pytest.raises(TypeError, match="unexpected keyword argument 'sparse'"):
        ue.represent(sample_events(), kind, sparse=sparse)


def declared_members(tree, runtime, prefix):
    missing = []
    for node in tree.body:
        if isinstance(node, (ast.ClassDef, ast.FunctionDef)):
            name = node.name
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            name = node.target.id
        else:
            continue
        if name.startswith("_") and not name.startswith("__"):
            continue
        if not hasattr(runtime, name):
            missing.append(f"{prefix}.{name}")
        elif isinstance(node, ast.ClassDef):
            missing.extend(declared_members(node, getattr(runtime, name), f"{prefix}.{name}"))
    return missing


def test_stub_declared_members_exist():
    missing = []
    for filename, module in [("_native.pyi", native), ("archive.pyi", ue.archive), ("live.pyi", ue.live)]:
        missing.extend(declared_members(stub_tree(filename), module, module.__name__))
    assert not missing, f"STUB_MEMBERS_MUST_EXIST: {missing}"


def test_public_stub_exports_match_runtime():
    tree = stub_tree("__init__.pyi")
    exported = next(ast.literal_eval(node.value) for node in tree.body
                    if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "__all__" for t in node.targets))
    assert set(exported) == set(ue.__all__), "STUB_PUBLIC_EXPORTS_MUST_MATCH_RUNTIME"
    assert all(hasattr(ue, name) for name in exported), "STUB_PUBLIC_EXPORTS_MUST_EXIST"
