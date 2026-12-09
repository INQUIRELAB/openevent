import hashlib
import json
import os
import re
from dataclasses import dataclass, field

_HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "manifests")

_GEN1 = r"(?P<cap>[0-9]{2}(?:-[0-9]{2}){2}_[0-9]{2}(?:-[0-9]{2}){2})(?:_cut_[0-9]+)?(?:_[0-9]+_[0-9]+)?"
_MPX = r"(?P<cap>[a-z][a-z0-9_]*_[0-9]{4}-[0-9]{2}-[0-9]{2}_[0-9]{3})(?:_td_[0-9]+_[0-9]+)?"
_DSEC = r"(?P<city>[a-z]+(?:_[a-z]+)*)_(?P<drive>[0-9]{2})_(?P<part>[a-z])"
_M3ED = r"(?P<cap>[a-z0-9]+(?:_[a-z0-9]+)+)_(?:data|pose_gt)"
_FRED = r"(?P<id>0|[1-9][0-9]*)"
_DVS_SIM = r"(?P<cap>MAH[0-9]{5})(?:_(?:50|100))?"
_DVS_REAL = r"(?P<scene>indoor1|indoor2|outdoor)/(?P<stem>[A-Za-z0-9][A-Za-z0-9_-]*)"

_DET_ROLES = (("_td.dat.h5", "events"), ("_td.dat", "events"), ("_td.h5", "events"), ("_bbox.npy", "labels"), ("_td.npy", "events"))
_DSEC_ROLES = (("_events_left.zip", "events"), ("_events_right.zip", "events"), ("_disparity_event.zip", "disparity"),
               ("_disparity_image.zip", "disparity"), ("_disparity_timestamps.txt", "disparity_timestamps"), ("_object_detections.zip", "labels"),
               ("_images_rectified_left.zip", "images"), ("_calibration.zip", "calibration"))


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    pattern: str
    roles: tuple
    sensor_wh: object
    splits: tuple
    sealed_splits: tuple
    label_clock: str
    event_labels: bool = False
    aliases: tuple = ()

    @property
    def regex(self):
        return re.compile(self.pattern)


SPECS = {
    "gen1": DatasetSpec("gen1", _GEN1, _DET_ROLES, (304, 240), ("train", "val", "test", "val30"), ("test",), "bbox_t"),
    "1mpx": DatasetSpec("1mpx", _MPX, _DET_ROLES, (1280, 720), ("train", "val", "test", "mini-val"), ("test",), "bbox_t", aliases=("gen4",)),
    "dsec": DatasetSpec("dsec", _DSEC, _DSEC_ROLES, (640, 480), ("train", "test"), (), "disparity_timestamps"),
    "dsec-det": DatasetSpec("dsec-det", _DSEC, _DSEC_ROLES, (640, 480), ("train", "test"), (), "bbox_t"),
    "m3ed": DatasetSpec("m3ed", _M3ED, ((".h5", "file"),), (1280, 720), ("train", "test", "all"), (), "pose_ts"),
    "fred": DatasetSpec("fred", _FRED, ((".zip", "archive"),), (1280, 720), ("train", "test"), (), "none"),
    "dvsclean": DatasetSpec("dvsclean", _DVS_SIM, ((".hdf5", "events"), (".h5", "events")), (1280, 720), ("all", "simulated", "real"), (),
                            "none", event_labels=True),
}
ALIASES = {a: s.name for s in SPECS.values() for a in (s.name, *s.aliases)}
SEALED = {n for n, s in SPECS.items() if s.sealed_splits}


def spec(name):
    key = str(name).strip().lower().replace("_", "-")
    if key not in ALIASES:
        raise KeyError(f"no dataset named {name!r}; known: {sorted(SPECS)}")
    return SPECS[ALIASES[key]]


def _norm(path):
    return str(path).replace("\\", "/").strip("/")


def strip_role(spec_, base):
    for suffix, role in sorted(spec_.roles, key=lambda r: -len(r[0])):
        if base.endswith(suffix):
            return base[: -len(suffix)], role
    return None, None


@dataclass(frozen=True)
class CaptureKey:
    dataset: str
    capture_id: str
    clip_id: str
    role: str
    group: str = ""


def parse(dataset, path):
    s = spec(dataset)
    p = _norm(path)
    parts = p.split("/")
    base = parts[-1]
    if s.name == "dvsclean":
        stem, role = strip_role(s, base)
        if stem is None:
            return None
        m = re.fullmatch(_DVS_SIM, stem)
        if m:
            return CaptureKey(s.name, m["cap"], stem, role, "simulated")
        if len(parts) >= 2:
            m = re.fullmatch(_DVS_REAL, f"{parts[-2]}/{stem}")
            if m:
                return CaptureKey(s.name, f"{m['scene']}/{m['stem']}", f"{m['scene']}/{m['stem']}", role, "real")
        return None
    if s.name == "fred":
        if base.endswith(".zip"):
            m = re.fullmatch(_FRED, base[:-4])
            return CaptureKey(s.name, m["id"], m["id"], "archive") if m else None
        for i, seg in enumerate(parts[:-1]):
            m = re.fullmatch(_FRED, seg)
            if m:
                return CaptureKey(s.name, m["id"], m["id"], "member:" + "/".join(parts[i + 1:]))
        return None
    if s.name == "m3ed":
        if not base.endswith(".h5"):
            return None
        stem = base[:-3]
        m = re.fullmatch(_M3ED, stem)
        if not m:
            return None
        return CaptureKey(s.name, m["cap"], m["cap"], "pose_gt" if stem.endswith("_pose_gt") else "data")
    stem, role = strip_role(s, base)
    if stem is None:
        if s.name in ("dsec", "dsec-det") and len(parts) >= 2:
            m = re.fullmatch(_DSEC, parts[-2])
            if m:
                return CaptureKey(s.name, f"{m['city']}_{m['drive']}", parts[-2], "member:" + base, m["city"])
        return None
    m = re.fullmatch(s.pattern, stem)
    if not m:
        return None
    if s.name in ("dsec", "dsec-det"):
        return CaptureKey(s.name, f"{m['city']}_{m['drive']}", stem, role, m["city"])
    return CaptureKey(s.name, m["cap"], stem, role)


@dataclass(frozen=True)
class Entry:
    capture_id: str
    clip_id: str
    split: str
    role: str
    logical_path: str
    size: object = None
    sha256: object = None
    md5: object = None


@dataclass(frozen=True)
class SplitManifest:
    schema_version: int
    dataset: str
    release: str
    split: str
    parent_split: object
    sealed: bool
    scope: str
    entries: tuple
    provenance: str = ""
    upstream: tuple = field(default_factory=tuple)

    @property
    def capture_sha256(self):
        rows = sorted({(e.capture_id, e.clip_id, e.split, e.role, e.logical_path) for e in self.entries})
        text = "".join(json.dumps(list(r), separators=(",", ":"), ensure_ascii=False) + "\n" for r in rows)
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    @property
    def captures(self):
        return tuple(sorted({e.capture_id for e in self.entries}))

    @property
    def clips(self):
        return tuple(sorted({e.clip_id for e in self.entries}))

    def to_dict(self):
        return {"schema_version": self.schema_version, "dataset": self.dataset, "release": self.release, "split": self.split,
                "parent_split": self.parent_split, "sealed": self.sealed, "scope": self.scope, "provenance": self.provenance,
                "capture_sha256": self.capture_sha256, "captures": len(self.captures), "clips": len(self.clips),
                "entries": [e.__dict__ for e in self.entries], "upstream": list(self.upstream)}


def _json(name):
    with open(os.path.join(_HERE, name), encoding="utf-8") as f:
        return json.load(f)


_CACHE = {}


def _registry_rows(dataset):
    if "registry" not in _CACHE:
        _CACHE["registry"] = _json("registry_pins.json")["rows"]
    return [r for r in _CACHE["registry"] if r["dataset"] == dataset]


def _entries(dataset, split, files):
    out = []
    for f in files:
        k = parse(dataset, f["path"])
        if k is None:
            raise ValueError(f"{dataset} manifest row {f['path']!r} does not parse to a capture id")
        out.append(Entry(k.capture_id, k.clip_id, f.get("split") or split, k.role, f["path"], f.get("size"), f.get("sha256"), f.get("md5")))
    return tuple(sorted(out, key=lambda e: (e.capture_id, e.clip_id, e.role, e.logical_path)))


def _upstream(dataset, keep):
    return tuple({k: r[k] for k in ("split", "file", "source", "algorithm", "digest", "digest_source")} for r in _registry_rows(dataset) if keep(r))


def _build(dataset, split):
    s = spec(dataset)
    if s.name == "gen1" and split == "val30":
        d = _json("gen1_val30.json")
        return SplitManifest(1, "gen1", d["release"], "val30", "train", False, "capture-disjoint development subset of Gen1 train",
                             _entries("gen1", "val30", d["files"]), d["provenance"])
    if s.name == "dvsclean":
        d = _json("dvsclean.json")
        files = [f for f in d["files"] if split in ("all", None) or f["path"].startswith(f"{split}_data/")]
        return SplitManifest(1, "dvsclean", d["release"], split or "all", None, False, "local copy pinned byte for byte; no official split",
                             _entries("dvsclean", split or "all", files), d["provenance"])
    if s.name == "1mpx" and split == "mini-val":
        rows = [r for r in _registry_rows("1mpx") if r["split"] == "mini-val"]
        files = [{"path": r["file"], "sha256": r["digest"]} for r in rows]
        return SplitManifest(1, "1mpx", "kdrive-mini", "mini-val", "val", False, "Prophesee mini-dataset share", _entries("1mpx", "mini-val", files),
                             rows[0]["digest_source"], _upstream("1mpx", lambda r: r["split"] == "mini-val"))
    if s.name in ("gen1", "1mpx"):
        if split not in s.splits:
            raise KeyError(f"{s.name} has splits {list(s.splits)}, not {split!r}")
        sealed = split in s.sealed_splits
        return SplitManifest(1, s.name, "prophesee", split, None, sealed, "manual download; the publisher gives no checksum", (),
                             "registry: " + "; ".join(r["digest_source"] for r in _registry_rows(s.name) if r["split"] == split),
                             _upstream(s.name, lambda r: r["split"] == split))
    if s.name in ("dsec", "dsec-det", "m3ed"):
        rows = [r for r in _registry_rows(s.name) if r["file"].endswith((".zip", ".h5", ".txt"))]
        files = []
        for r in rows:
            if parse(s.name, r["file"]) is None:
                continue
            part = _location_split(r.get("location"))
            if split not in (None, "all") and part != split:
                continue
            f = {"path": r["file"], "split": part or "all"}
            f[r["algorithm"]] = r["digest"]
            files.append(f)
        return SplitManifest(1, s.name, "registry", split or "all", None, False, "files pinned in the registry", _entries(s.name, split or "all", files),
                             "; ".join(sorted({r["digest_source"] for r in rows})), _upstream(s.name, lambda r: True))
    if s.name == "fred":
        rows = [r for r in _registry_rows("fred") if split in (None, "all") or r["split"] == split]
        files = [{"path": r["file"], "sha256": r["digest"]} for r in rows if r["algorithm"] == "sha256"]
        ents = []
        for f, r in zip(files, rows):
            k = parse("fred", f["path"])
            ents.append(Entry(k.capture_id, k.clip_id, r["split"], k.role, f["path"], None, f["sha256"]))
        return SplitManifest(1, "fred", "hf-lfs", split or "all", None, False, "Hugging Face LFS archives", tuple(sorted(ents, key=lambda e: e.logical_path)),
                             rows[0]["digest_source"] if rows else "", ())
    raise KeyError(f"no built-in manifest for {s.name} split {split!r}")


def _location_split(location):
    m = re.search(r"/(train|test)/", str(location or ""))
    return m.group(1) if m else None


def manifest(name, split=None):
    s = spec(name)
    key = (s.name, split)
    if key not in _CACHE:
        _CACHE[key] = _build(s.name, split)
    return _CACHE[key]


def sealed_root_markers():
    extra = [p for p in os.environ.get("OPENEVENT_SEALED_ROOTS", "").split(os.pathsep) if p]
    return [os.path.realpath(os.path.expanduser(p)) for p in extra]


_SEALED_ARCHIVES = re.compile(r"(?:^|[_-])(?:gen1|gen4|1mpx)[_-]test\.(?:tar|zip|7z|tar\.gz)$", re.I)


def sealed_reason(path, dataset=None):
    given = os.path.expanduser(os.fspath(path))
    for cand in (os.path.realpath(given), os.path.abspath(given)):
        why = _sealed_one(cand, dataset)
        if why:
            return why
    return None


def _sealed_one(real, dataset):
    norm = _norm(real)
    parts = norm.split("/")
    for root in sealed_root_markers():
        r = _norm(root)
        if norm == r or norm.startswith(r + "/"):
            return f"{real} lies under the sealed root {root}"
    if _SEALED_ARCHIVES.search(parts[-1]):
        return f"{parts[-1]} is an official sealed test archive"
    lowered = [p.lower() for p in parts]
    if "test" in lowered:
        i = len(lowered) - 1 - lowered[::-1].index("test")
        above = set(lowered[:i])
        names = {"gen1", "gen4", "1mpx"}
        if dataset in SEALED or above & names:
            return f"{real} lies in the official test split of {dataset or sorted(above & names)[0]}"
        below = parts[i + 1:]
        if below:
            for name in SEALED:
                if parse(name, "/".join(below)) is not None:
                    return f"{real} is named like a {name} capture inside a test folder"
    return None
