from typing import Any, Optional, Sequence

import numpy as np
import numpy.typing as npt

from event_vision_sdk import Events

from .tonic import collation as collation, datasets as datasets, functional as functional, io as io, slicers as slicers, transforms as transforms, utils as utils
from .tonic.cached_dataset import Aug_DiskCachedDataset as Aug_DiskCachedDataset, CachedDataset as CachedDataset, DiskCachedDataset as DiskCachedDataset, MemoryCachedDataset as MemoryCachedDataset
from .tonic.dataset import Dataset as Dataset
from .tonic.sliced_dataset import SlicedDataset as SlicedDataset

__version__: str

def from_events(events: Events, dtype: Any = None, copy: bool = False) -> npt.NDArray[np.void]: ...
def to_events(array: npt.NDArray[np.void], sensor_size: Optional[Sequence[int]] = None, time_unit: str = "us") -> Events: ...
