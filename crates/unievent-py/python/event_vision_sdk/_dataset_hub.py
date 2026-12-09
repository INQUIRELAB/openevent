import os
from dataclasses import dataclass

from . import _dataset_io as IO
from . import _manifests as M
from ._audit import SealedSplitError, _split_of, audit_dataset

_ENV = ("OPENEVENT_DATA", "EVENT_VISION_SDK_DATA")
_CACHES = ("~/.cache/openevent/datasets", "~/.cache/openevent/registry")


@dataclass(frozen=True)
class ClipRef:
    dataset: str
    capture_id: str
    clip_id: str
    split: str
    event_ref: object
    label_ref: object = None


class HubDatasetView:
    def __init__(self, dataset, split, root, clips, sealed, manifest=None, audit_report=None):
        self.dataset, self.split_name, self.root = dataset, split, root
        self.clips = tuple(clips)
        self.sealed, self.manifest, self.audit_report = sealed, manifest, audit_report

    def __repr__(self):
        return (f"HubDatasetView({self.dataset!r}, split={self.split_name!r}, clips={len(self.clips)}, sealed={self.sealed}, "
                f"integrity={None if self.audit_report is None else self.audit_report.integrity['status']!r})")

    def __len__(self):
        return len(self.clips)

    @property
    def captures(self):
        return tuple(sorted({c.capture_id for c in self.clips}))

    def _check(self):
        if self.sealed:
            raise SealedSplitError(f"{self.dataset} split {self.split_name!r} is sealed; this view holds metadata only. "
                                   "Load it with allow_sealed_test=True for a final evaluation")

    def __getitem__(self, i):
        self._check()
        if isinstance(i, slice):
            return HubDatasetView(self.dataset, self.split_name, self.root, self.clips[i], self.sealed, self.manifest, self.audit_report)
        return self.clips[i]

    def __iter__(self):
        self._check()
        return iter(self.clips)

    def open(self, i):
        self._check()
        return IO.open_events(self.dataset, self.clips[i].event_ref)

    def labels(self, i):
        self._check()
        c = self.clips[i]
        return IO.read_labels(self.dataset, c.label_ref, c.clip_id, c.split if c.split in ("train", "test") else None)


def list():
    return sorted(M.SPECS)


def manifest(name, split=None):
    return M.manifest(name, split)


def audit(target, *, dataset=None, split=None, labels=None, strict=False, full=False, allow_sealed_test=False, window_us=50_000):
    return audit_dataset(target, dataset=dataset, split=split, labels=labels, strict=strict, full=full, allow_sealed_test=allow_sealed_test,
                         window_us=window_us)


def _root(spec, root):
    if root is not None:
        return os.path.abspath(os.path.expanduser(os.fspath(root)))
    tried = []
    for base in [os.environ.get(k) for k in _ENV] + [os.path.expanduser(p) for p in _CACHES]:
        if not base:
            continue
        cand = os.path.join(base, spec.name)
        tried.append(cand)
        if os.path.isdir(cand):
            return cand
    raise FileNotFoundError(f"no local copy of {spec.name}; looked in {tried}. Pass root= or set OPENEVENT_DATA")


_LABEL_ROLES = {"dsec": ("disparity_timestamps",), "m3ed": ("pose_gt",)}


def _clips(spec, files, split, man):
    want = None if man is None or not man.entries else {e.logical_path.split("/")[-1] for e in man.entries}
    det = sorted(full for full, rel, _ in files if rel.replace("\\", "/").endswith("_object_detections.zip")) if spec.name == "dsec-det" else []
    groups = {}
    for full, rel, _ in files:
        base = rel.replace("\\", "/").split("/")[-1]
        if want is not None and base not in want:
            continue
        k = M.parse(spec.name, rel)
        if k is None:
            continue
        g = groups.setdefault(k.clip_id, {"key": k, "events": None, "labels": None})
        if k.role in ("events", "data", "archive", "file") and g["events"] is None:
            g["events"] = full
        elif k.role in _LABEL_ROLES.get(spec.name, ("labels", "pose_gt")):
            g["labels"] = full
    out = []
    for cid, g in sorted(groups.items()):
        if not g["events"]:
            continue
        lab = g["labels"]
        if spec.name in ("fred", "dvsclean"):
            lab = g["events"]
        elif spec.name == "dsec-det":
            lab = (det[0], cid) if det else None
        out.append(ClipRef(spec.name, g["key"].capture_id, cid, split, g["events"], lab))
    return out


def load(name, split="train", *, root=None, audit=True, strict=True, download=False, allow_sealed_test=False):
    from ._audit import _walk
    spec = M.spec(name)
    if split not in spec.splits:
        raise KeyError(f"{spec.name} has splits {[*spec.splits]}, not {split!r}")
    sealed = split in spec.sealed_splits and not allow_sealed_test
    try:
        man = M.manifest(spec.name, split)
    except KeyError:
        man = None
    if sealed:
        return HubDatasetView(spec.name, split, None, (), True, man, None)
    if download:
        raise ValueError(f"download=True is not offered for {spec.name}: its publisher gives no scripted download with a checksum this build "
                         "can verify; place a local copy and pass root=")
    base = _root(spec, root)
    folder = None
    parent = getattr(man, "parent_split", None)
    for cand in (os.path.join(base, split), os.path.join(base, f"{split}_data"), *([os.path.join(base, parent)] if parent else [])):
        if os.path.isdir(cand):
            folder = cand
            break
    flat = folder is None
    folder = base if flat else folder
    _, files, _, _ = _walk(folder, spec.name, allow_sealed_test)
    if flat and split != "all":
        files = [f for f in files if _split_of(f[1], None) in ("unsplit", split)]
        if man is None or not man.entries:
            raise ValueError(f"{spec.name} at {base} has no {split}/ folder and its pinned manifest assigns no file to split {split!r}; "
                             f"place the files under {split}/ or load one of the splits the manifest pins ({sorted(spec.splits)})")
    clips = _clips(spec, files, split, man)
    if flat and not clips:
        raise ValueError(f"{spec.name} at {base} holds no file of split {split!r}")
    report = None
    if audit:
        report = audit_dataset(base, dataset=spec.name, split=split, strict=strict, allow_sealed_test=allow_sealed_test)
        if strict and not report.ok:
            raise ValueError(f"{spec.name}/{split} failed its audit: " + "; ".join(i["message"] for i in report.errors))
    return HubDatasetView(spec.name, split, folder, clips, False, man, report)
