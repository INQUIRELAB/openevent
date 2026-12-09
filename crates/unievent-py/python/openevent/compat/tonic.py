"""The Tonic 1.7 API on OpenEvent kernels; the same module objects as ``event_vision_sdk.compat.tonic``."""
import sys

from event_vision_sdk.compat import tonic as _tonic

for _name in ("cached_dataset", "collation", "dataset", "datasets", "functional", "io", "sliced_dataset", "slicers", "transforms", "utils"):
    sys.modules[f"{__name__}.{_name}"] = getattr(_tonic, _name, None) or sys.modules[f"{_tonic.__name__}.{_name}"]
sys.modules[__name__] = _tonic
