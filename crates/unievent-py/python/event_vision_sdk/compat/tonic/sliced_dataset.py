"""``SlicedDataset``: one dataset item per slice; slice metadata is kept in ``slice_metadata.npz`` under ``metadata_path``."""
import os
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Optional

import numpy as np

from .slicers import Slicer

__all__ = ["SlicedDataset", "load_metadata", "save_metadata"]


def save_metadata(path, metadata):
    os.makedirs(path, exist_ok=True)
    target = os.path.join(path, "slice_metadata.npz")
    tmp = target + ".tmp.npz"
    np.savez(tmp, **{f"metadata_{i}": np.asarray(m) for i, m in enumerate(metadata)})
    os.replace(tmp, target)


def load_metadata(path):
    target = os.path.join(path, "slice_metadata.npz")
    if not os.path.isfile(target) and os.path.isfile(os.path.join(path, "slice_metadata.h5")):
        import h5py
        with h5py.File(os.path.join(path, "slice_metadata.h5"), "r") as f:
            return [f[f"metadata_{i}"][()] for i in range(len(f.keys()))]
    with np.load(target) as f:
        return [f[f"metadata_{i}"] for i in range(len(f.files))]


@dataclass
class SlicedDataset:
    dataset: Iterable
    slicer: Slicer
    metadata_path: Optional[str] = None
    transform: Optional[Callable] = None
    target_transform: Optional[Callable] = None
    transforms: Optional[Callable] = None

    def __post_init__(self):
        if self.metadata_path:
            try:
                self.metadata = load_metadata(self.metadata_path)
            except (FileNotFoundError, OSError):
                self.metadata = self.generate_metadata()
                save_metadata(self.metadata_path, self.metadata)
        else:
            self.metadata = self.generate_metadata()
        self.slice_dataset_map = [(i, j) for i, m in enumerate(self.metadata) for j in range(len(m))]

    def generate_metadata(self):
        return [self.slicer.get_slice_metadata(data, targets) for data, targets in self.dataset]

    def __getitem__(self, item) -> Any:
        i, j = self.slice_dataset_map[item]
        data, targets = self.dataset[i]
        data, targets = self.slicer.slice_with_metadata(data, targets, [self.metadata[i][j]])
        if isinstance(data, list) and len(data) == 1:
            data = data[0]
        if isinstance(targets, list) and len(targets) == 1:
            targets = targets[0]
        if self.transform:
            data = self.transform(data)
        if self.target_transform:
            targets = self.target_transform(targets)
        if self.transforms is not None:
            data, targets = self.transforms(data, targets)
        return data, targets

    def __len__(self):
        return len(self.slice_dataset_map)
