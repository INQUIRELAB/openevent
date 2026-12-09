import json
import os

from . import _native as _n
from ._native import xdc1_decode, xdc1_encode

__all__ = ["inspect", "write", "xdc1_decode", "xdc1_encode"]


def write(path, source, *, contract=None, on_violation="refuse", **kwargs):
    kept = None
    if contract is not None:
        from . import contracts
        if contract is True:
            if not isinstance(source, (str, os.PathLike)):
                raise TypeError("contract=True checks a source file; for events give the contracts.Report of their file")
            _, contract = contracts.read(os.fspath(source), contract="receipt")
        bound = dict(source=source) if isinstance(source, (str, os.PathLike)) else dict(events=source, geometry=kwargs.get("geometry"))
        contract = contracts.enforce(contract, "archive", on_violation, **bound)
        kept = contracts.carried(contract, "archive", "byte_exact" if isinstance(source, (str, os.PathLike)) else "event_exact", hops(contract))
    return _n.archive.write(os.fspath(path), os.fspath(source) if isinstance(source, os.PathLike) else source, contracts=kept, **kwargs)


def hops(contract, header=None):
    from . import contracts
    ev = contract.bound
    if (header or {}).get("event_vision_sdk.contracts") is None and ev is not None and ev.format == "archive":
        header = {"event_vision_sdk.contracts": inspect(ev.path).get("contracts", [])}
    return contracts.upstream(contract, header)


def inspect(path, mode="point_in_time"):
    info = _n.archive.inspect(os.fspath(path), mode)
    if "contracts" in info:
        info["contracts"] = json.loads(info["contracts"])
    return info


write.__doc__ = _n.archive.write.__doc__
inspect.__doc__ = _n.archive.inspect.__doc__
