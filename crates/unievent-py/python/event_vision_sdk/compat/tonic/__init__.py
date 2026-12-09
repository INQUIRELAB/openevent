"""Drop-in for the Tonic 1.7 API without Tonic installed: ``import event_vision_sdk.compat.tonic as tonic``.

Transforms, functional kernels, slicers, sliced and cached datasets, collation, readers and the N-MNIST and
N-Caltech101 datasets keep Tonic's names, fields, defaults and output arrays; the kernels are vectorized, so the
per-event Python loops of Denoise, RefractoryPeriod, Decimation and the voxel and frame accumulators are gone.
Random transforms draw from ``numpy.random`` in Tonic's order, so a seeded run gives Tonic's result.
``from_events`` and ``to_events`` move between SDK ``Events`` and Tonic structured arrays.
"""
from . import collation, datasets, functional, io, slicers, transforms, utils
from .cached_dataset import Aug_DiskCachedDataset, CachedDataset, DiskCachedDataset, MemoryCachedDataset
from .dataset import Dataset
from .sliced_dataset import SlicedDataset
from ...tonic import from_tonic as to_events
from ...tonic import to_tonic as from_events

__version__ = "1.7.0"

__all__ = [
    "__version__", "collation", "datasets", "io", "slicers", "transforms", "utils", "Aug_DiskCachedDataset",
    "CachedDataset", "DiskCachedDataset", "MemoryCachedDataset", "Dataset", "SlicedDataset", "from_events", "to_events",
]
