import json
from dataclasses import dataclass, field
from types import MappingProxyType

GEN1 = ("car", "pedestrian")
MPX = ("pedestrian", "two-wheeler", "car")
SENSOR = {"gen1": (304, 240), "1mpx": (1280, 720), "pedro": (346, 260), "etram": (1280, 720)}

_RVT_IN = {"representation": "stacked_histogram", "preset": "rvt", "bins": 10, "cutoff": 10}
_RVT24_IN = {"representation": "stacked_histogram", "preset": "rvt_2024", "bins": 10, "cutoff": 10}
_ANY_IN = {"representation": "anytime_rate_histogram", "bins": 10, "cap": 10.0, "rate_bin_us": 5000, "dtype": "float16"}


def _freeze(d):
    return MappingProxyType({k: (_freeze(v) if isinstance(v, dict) else tuple(v) if isinstance(v, list) else v) for k, v in d.items()})


@dataclass(frozen=True)
class ModelCard:
    name: str
    aliases: tuple
    family: str
    arch: str
    dataset: str
    classes: tuple
    sensor_wh: tuple
    nominal_dt_us: int
    nominal_window_us: int
    clock: str
    input: object
    code_id: str
    bundle: str
    weights_file: str
    weights_sha256: object
    precision: str
    variant: str
    layout: object = None
    chunk: object = None
    overrides: tuple = ()
    confidence: float = 0.001
    state_policy: str = "reset_on_reset"
    available: bool = True
    base: object = None
    recipe: object = field(default_factory=lambda: MappingProxyType({}))
    source: str = ""

    def to_dict(self):
        out = {}
        for k in self.__dataclass_fields__:
            v = getattr(self, k)
            out[k] = json.loads(json.dumps(dict(v) if isinstance(v, MappingProxyType) else v, default=lambda o: dict(o) if isinstance(o, MappingProxyType) else list(o)))
        return out

    @property
    def digest(self):
        import hashlib
        return hashlib.sha256(json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _card(name, aliases, family, arch, dataset, variant, sha, *, bundle=None, code="rvt_code", precision="float16", inp=_RVT_IN,
          layout=None, chunk=None, overrides=(), confidence=0.001, clock="fixed", dt=50_000, available=True, base=None, recipe=None,
          classes=None, state="reset_on_reset", source=""):
    return ModelCard(name=name, aliases=tuple(aliases), family=family, arch=arch, dataset=dataset,
                     classes=tuple(classes or (GEN1 if dataset == "gen1" else MPX)), sensor_wh=SENSOR[dataset], nominal_dt_us=dt,
                     nominal_window_us=dt, clock=clock, input=_freeze(inp), code_id=code, bundle=bundle or name, weights_file="weights.pt",
                     weights_sha256=sha, precision=precision, variant=variant, layout=layout, chunk=chunk, overrides=tuple(overrides),
                     confidence=confidence, state_policy=state, available=available and sha is not None, base=base,
                     recipe=_freeze(recipe or {}), source=source)


_RVT_SRC = "RVT, Gehrig and Scaramuzza, CVPR 2023, github.com/uzh-rpg/RVT commit b80f5683a6e2d5de65d4bde8105d796ccb50dbb1"
_SSM_SRC = "State Space Models for Event Cameras, Zubic et al., CVPR 2024, github.com/uzh-rpg/ssms_event_cameras commit 7c871b55a0c5f00673c2c3975f6b6a1c5adbab88"
_LEOD_SRC = "LEOD, Wu et al., CVPR 2024, github.com/Wuziyi616/LEOD commit d783b254bcfe2a5bd12b621f34f014491a82bb4b"
_SAST_SRC = "SAST, Peng et al., CVPR 2024, github.com/Peterande/SAST commit e4645cd"
_EVRT_SRC = "EvRT-DETR, evlearn release bundled with psee_adt"
_REYOLO_SRC = "ReYOLOv8, Silva et al., Frontiers in Neuroscience 2025, github.com/silvada95/ReYOLOv8 commit aa8dfbc"
_SATE_SRC = "SATE, NeurIPS 2025, github.com/BIT-Vision/SATE commit a0f8517da6587f3b958a2967b647e6a22736dca8"
_ANY_SRC = "OpenEvent Anytime, 6,000 steps, EMA weights, trained on Gen1 train with validation parent captures held out"

CARDS = (
    _card("rvt-t-gen1", ("rvt-t",), "rvt", "rvt", "gen1", "tiny", "05f67827744575fac7f840508d360bdeb16d25302e06165c53b6e84b3ef305f9", source=_RVT_SRC),
    _card("rvt-s-gen1", ("rvt-s",), "rvt", "rvt", "gen1", "small", "cc4f903e31ae9efb880dd44ea8e2afb1b57042db7eccf8fd2f3f66096f0942ae", source=_RVT_SRC),
    _card("rvt-b-gen1", ("rvt-b",), "rvt", "rvt", "gen1", "base", "24ca76af9fc417ecc2325609c273376bd6a84dc541b64aa23aaaccc3c501d8d1", source=_RVT_SRC),
    _card("rvt-t-1mpx", (), "rvt", "rvt", "1mpx", "tiny", "4298fb5290e3bf6bb0914f37dacb402ed8b759236ad5d211c25056fae7b45ab7", source=_RVT_SRC),
    _card("rvt-s-1mpx", (), "rvt", "rvt", "1mpx", "small", "16d5fc3698fbdbc4598f022a9734c8c01e02d024a273e4237692dfe951a9b7b2", source=_RVT_SRC),
    _card("rvt-b-1mpx", (), "rvt", "rvt", "1mpx", "base", "65d83e68236e99290757c1305e06da6c0cc650c435eed03cea70e9ffed8a1572", source=_RVT_SRC),
    _card("s5vit-s-gen1", ("s5vit-s",), "s5vit", "rvt", "gen1", "small", "7f76f07dbf53282537e884a2a226cdae457a76be9d32811cc2b904abffc7ce36",
          code="ssm_code", precision="float32", layout="sequence_first", chunk=21, state="chunk_reset_21", source=_SSM_SRC),
    _card("s5vit-b-gen1", ("s5vit-b",), "s5vit", "rvt", "gen1", "base", "58396f15b6c6081c8253aa19fb5ef21a2fd593465abd2454021d82f2ee574242",
          code="ssm_code", precision="float32", layout="sequence_first", chunk=21, state="chunk_reset_21", source=_SSM_SRC),
    _card("s5vit-s-1mpx", ("s5vit-s-1mpx-v2",), "s5vit", "rvt", "1mpx", "small", "54f9dd732c189b283c20dd03b01957963e9fc35f7f3734dca8d27d8a1b7d49ae",
          bundle="s5vit-s-1mpx-v2", code="ssm_code", precision="float32", inp=_RVT24_IN, layout="sequence_first", chunk=10, state="chunk_reset_10", source=_SSM_SRC),
    _card("s5vit-b-1mpx", ("s5vit-b-1mpx-v2",), "s5vit", "rvt", "1mpx", "base", "c83c521c6f6a52159cb3a967f222e477eb3f33f035d347542aecc2b0ac17e7be",
          bundle="s5vit-b-1mpx-v2", code="ssm_code", precision="float32", inp=_RVT24_IN, layout="sequence_first", chunk=10, state="chunk_reset_10", source=_SSM_SRC),
    _card("leod-rvt-s-gen1", ("leod", "leod-rvt-s"), "leod", "rvt", "gen1", "small", "b2668321254d77c3cfb7099e05982dfcd0c764ba8d7224e3309fbc0925b4e926",
          code="leod_code", source=_LEOD_SRC),
    _card("leod-rvt-b-gen1", ("leod-rvt-b",), "leod", "rvt", "gen1", "base", "620adf3c327fe0aa946e703d45830a3f84bcaaa30ed9a7c102c143aa21c5b04d",
          code="leod_code", source=_LEOD_SRC),
    _card("leod-rvt-s-1mpx", (), "leod", "rvt", "1mpx", "small", "e3f3c11794b1a16b6839b604d09d280532afbb1ac66f4a29faeb67b3b18b69a0",
          code="leod_code", source=_LEOD_SRC),
    _card("sast-1mpx", ("sast", "sast-1mpx-v2"), "sast", "rvt", "1mpx", "base", "f4da583d04d25defe85cd9a31986e4127d30f289ac373a150471925a99708904",
          bundle="sast-1mpx-v2", code="sast_code", inp=_RVT24_IN, layout="drop_extra", overrides=("model.backbone.stage.attention.enable_CB=False",),
          confidence=0.01, source=_SAST_SRC),
    _card("sast-cb-1mpx", ("sast-cb", "sast-cb-1mpx-v2"), "sast", "rvt", "1mpx", "base", "f4da583d04d25defe85cd9a31986e4127d30f289ac373a150471925a99708904",
          bundle="sast-cb-1mpx-v2", code="sast_code", inp=_RVT24_IN, layout="drop_extra", overrides=("model.backbone.stage.attention.enable_CB=True",),
          confidence=0.01, source=_SAST_SRC),
    _card("evrtdetr-r50-gen1", ("evrtdetr", "evrtdetr-r50"), "evrtdetr", "evrt", "gen1", "presnet50",
          "fba7daa29d69cdf2948730fe9c2d2f736e0f7b82ca74f21b43c7dee289096e31", code="evrt_code", precision="float32",
          inp={"representation": "evrt_histogram", "bins": 10}, source=_EVRT_SRC),
    _card("evrtdetr-r18-gen1", ("evrtdetr-r18",), "evrtdetr", "evrt", "gen1", "presnet18", None, code="evrt_code", precision="float32",
          inp={"representation": "evrt_histogram", "bins": 10}, source=_EVRT_SRC),
    _card("evrtdetr-r18-1mpx", (), "evrtdetr", "evrt", "1mpx", "presnet18", None, code="evrt_code", precision="float32",
          inp={"representation": "evrt_histogram", "bins": 10}, source=_EVRT_SRC),
    _card("evrtdetr-r50-1mpx", (), "evrtdetr", "evrt", "1mpx", "presnet50", None, code="evrt_code", precision="float32",
          inp={"representation": "evrt_histogram", "bins": 10}, source=_EVRT_SRC),
    _card("openevent-anytime-rvt-s-gen1", ("openevent-anytime", "openevent-anytime-rvt-s"), "openevent-anytime", "anytime_rvt", "gen1", "small",
          "5f75699cc143688992e1a1a9bf82b32b6f35cacc484f449f9b31c1a2df0f1bb8", inp=_ANY_IN, clock="anytime", base="rvt-s-gen1",
          state="reset_on_reset", recipe={"dt_gate": "zoh_cap+film", "stem": "rate+film", "hist": "rate", "s5_rho_max": 1.0, "step": 6000,
                                          "weights": "ema", "train_dt_us": [10_000, 200_000]}, source=_ANY_SRC),
    _card("openevent-anytime-s5-s-gen1", ("openevent-anytime-s5-s",), "openevent-anytime", "anytime_s5", "gen1", "small",
          "19b2f38bb178be3d24dd70fa78aadc02693f1ee12bf3eb1d7ed676354eae3e46", code="ssm_code", precision="float32", inp=_ANY_IN,
          layout="sequence_first", chunk=None, clock="anytime", base="s5vit-s-gen1", state="reset_on_reset",
          recipe={"dt_gate": "off", "stem": "rate+film", "hist": "rate", "s5_lhp": True, "lhp_eps": 0.001, "s5_rho_max": 0.9,
                  "s5_dt_rule": "affine", "step": 6000, "weights": "ema", "train_dt_us": [10_000, 200_000]}, source=_ANY_SRC),
    _card("reyolov8n-pedro", ("reyolov8n",), "reyolo", "reyolo", "pedro", "nano", "7656cecfdbba1f775d20b2d8f5a9628882c3ec35e9dc24d45500164ea5c2a8e8",
          code="reyolo_code", precision="float32", inp={"representation": "vtei", "bins": 5}, dt=40_000, classes=("pedestrian",),
          recipe={"confidence": 0.001, "iou": 0.7, "max_det": 300}, source=_REYOLO_SRC),
    _card("reyolov8s-pedro", ("reyolov8s",), "reyolo", "reyolo", "pedro", "small", "9ec7633d203987a2e52293c25635c402bc00cff873b8a0292c9519c926dad685",
          code="reyolo_code", precision="float32", inp={"representation": "vtei", "bins": 5}, dt=40_000, classes=("pedestrian",),
          recipe={"confidence": 0.001, "iou": 0.7, "max_det": 300}, source=_REYOLO_SRC),
    _card("reyolov8m-pedro", ("reyolov8m",), "reyolo", "reyolo", "pedro", "medium", "aee272d8063b7743d92e78608e43f9be500a8321c2c7749b38b4ffebb393b02a",
          code="reyolo_code", precision="float32", inp={"representation": "vtei", "bins": 5}, dt=40_000, classes=("pedestrian",),
          recipe={"confidence": 0.001, "iou": 0.7, "max_det": 300}, source=_REYOLO_SRC),
    _card("sate-etram", ("sate",), "sate", "sate", "etram", "base", "bedccedf86af2500ca75719ff9860cc612a502e5ef4e78de80d331ce8e988f36",
          code="sate_code", inp={"representation": "event_voxel", "bins": 5, "closed": True}, classes=("pedestrian", "vehicle", "micro-mobility"),
          recipe={"config_dataset": "etram"}, source=_SATE_SRC),
)

BY_NAME = MappingProxyType({c.name: c for c in CARDS})


def _alias_table():
    table = {}
    for c in CARDS:
        for key in (c.name, c.bundle, *c.aliases):
            key = key.lower()
            owner = table.get(key)
            if owner is not None and owner != c.name:
                raise RuntimeError(f"alias {key!r} names both {owner} and {c.name}")
            table[key] = c.name
    return MappingProxyType(table)


ALIASES = _alias_table()


def resolve(name):
    if not isinstance(name, str) or not name.strip():
        raise TypeError(f"model name must be a non-empty string, not {name!r}")
    key = name.strip().lower().replace("_", "-")
    if key in ALIASES:
        return BY_NAME[ALIASES[key]]
    near = sorted(n for n in BY_NAME if n.startswith(key + "-") or n.startswith(key))
    if near:
        raise ValueError(f"model name {name!r} is ambiguous; pick one of {near}")
    raise KeyError(f"no model named {name!r}; openevent.models.list() names {len(BY_NAME)} cards")
