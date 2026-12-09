import builtins
import os
import sys
import threading

from ._cards import BY_NAME, CARDS, ModelCard, resolve
from ._radial_and_rolling import RollingHorizonS5, apply_discrete_radial_cap, cap_s5_radial_poles, fp16_pole_check, radial_cap_radius

__all__ = ["ModelCard", "list", "info", "load", "bundle_roots", "RollingHorizonS5", "apply_discrete_radial_cap", "cap_s5_radial_poles",
           "fp16_pole_check", "radial_cap_radius"]

_STREAMING = ("published", "continuous", "continuous-unchecked")
_ENV = ("OPENEVENT_BUNDLES", "EVENT_VISION_SDK_BUNDLES")
_CACHES = ("~/.cache/openevent/bundles", "~/.cache/event-vision-sdk/bundles")
_BUILD = threading.RLock()


def list(*, family=None, dataset=None, available_only=False):
    out = []
    for c in CARDS:
        if family is not None and c.family != family:
            continue
        if dataset is not None and c.dataset != dataset:
            continue
        if available_only and not c.available:
            continue
        out.append(c.name)
    return out


def info(name):
    return resolve(name)


def bundle_roots(bundle_root=None):
    roots = []
    if bundle_root is not None:
        roots.append(os.fspath(bundle_root))
    for k in _ENV:
        v = os.environ.get(k)
        if v:
            roots.append(v)
    roots.extend(os.path.expanduser(p) for p in _CACHES)
    return roots


def _find_root(card, bundle_root):
    need = [card.bundle, card.code_id]
    if card.base is not None:
        need.append(BY_NAME[card.base].code_id)
    tried = []
    for r in bundle_roots(bundle_root):
        tried.append(r)
        if all(os.path.exists(os.path.join(r, n)) for n in need) and os.path.isfile(os.path.join(r, card.bundle, card.weights_file)):
            return r
        if bundle_root is not None:
            break
    raise FileNotFoundError(f"{card.name}: no bundle root holds {', '.join(need)} with {card.bundle}/{card.weights_file}; looked in {tried}. "
                            "Pass bundle_root= or set OPENEVENT_BUNDLES")


def _device(device):
    import torch
    d = torch.device(device)
    if d.type not in ("cpu", "cuda"):
        raise ValueError(f"device must be cpu or cuda, not {device!r}")
    if d.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("device='cuda' was asked for but no CUDA device is available")
    return d


def load(name, *, pretrained=True, bundle_root=None, device="cpu", offline=True, streaming="published", spectral_margin=None):
    """Load a released detector as a causal ``CausalModel`` (``reset``, ``step``, ``spectral_report``).

    ``pretrained=False`` returns the ``ModelCard`` only and imports no torch. Weights come from a local bundle root
    (``bundle_root=``, ``$OPENEVENT_BUNDLES`` or ``~/.cache/openevent/bundles``) and are checked against the card's SHA-256
    before deserialization. Model families need their extra: ``pip install 'event-vision-sdk[zoo]'`` (torch, hydra-core,
    einops, scipy, psutil, pycocotools, h5py). Raises ``KeyError`` for an unknown name, ``FileNotFoundError`` for a missing bundle and
    ``ValueError`` for a digest mismatch or an unstable recurrence under ``streaming='continuous'``."""
    card = resolve(name)
    if streaming not in _STREAMING:
        raise ValueError(f"streaming must be one of {_STREAMING}, not {streaming!r}")
    if spectral_margin is not None:
        spectral_margin = float(spectral_margin)
        if not 0.0 < spectral_margin <= 1.0:
            raise ValueError(f"spectral_margin must lie in (0, 1], not {spectral_margin}")
    if not pretrained:
        return card
    if not card.available:
        raise FileNotFoundError(f"{card.name} has no pinned weights in this release; it is listed for completeness only")
    if not offline:
        raise ValueError(f"{card.name} declares no pinned release URL; place its bundle locally and load with offline=True")
    root = _find_root(card, bundle_root)
    with _BUILD:
        from . import _adapters as A
        dev = _device(device)
        before = builtins.list(sys.path)
        try:
            if card.family == "openevent-anytime":
                backend = A.AnytimeBackend(card, root, dev, streaming, BY_NAME[card.base])
            else:
                backend = A.BACKENDS[card.arch](card, root, dev, streaming)
        finally:
            if sys.path != before:
                sys.path[:] = before
    if streaming != "published" and card.layout == "sequence_first":
        backend.chunk = None
    has_s5 = bool(A.s5_layers(backend.model)) if hasattr(backend, "model") else False
    if streaming == "continuous" and has_s5:
        rep = backend.spectral_report()
        if rep.n_rhp or rep.n_nonfinite or not rep.rho_discrete_nominal < 1.0:
            raise ValueError(f"{card.name}: continuous streaming needs a strictly stable recurrence; found {rep.n_rhp} right-half-plane and "
                             f"{rep.n_nonfinite} non-finite poles, nominal radius {rep.rho_discrete_nominal!r}. Use streaming='continuous-unchecked' to opt in")
    if spectral_margin is not None:
        if not has_s5:
            raise ValueError(f"{card.name} has no S5 layer; spectral_margin applies to S5 models only")
        rep = backend.spectral_report()
        if not rep.rho_discrete_nominal <= spectral_margin:
            raise ValueError(f"{card.name}: nominal discrete radius {rep.rho_discrete_nominal:.11f} ({rep.discretizer}) exceeds spectral_margin "
                             f"{spectral_margin}; ZOH radius is {rep.rho_zoh:.8f}")
    return A.CausalModel(card, backend, dev, streaming, root)


def __dir__():
    return builtins.sorted(__all__)
