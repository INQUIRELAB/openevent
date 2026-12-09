"""Memory and disk caches with Tonic's classes; the disk cache writes ``.npz`` and reads Tonic's ``.hdf5`` when h5py is present."""
import logging
import os
import random
import shutil
from dataclasses import dataclass, field
from typing import Callable, Iterable, Optional
from warnings import warn

import numpy as np

__all__ = ["Aug_DiskCachedDataset", "CachedDataset", "DiskCachedDataset", "MemoryCachedDataset", "load_from_disk_cache", "save_to_disk_cache"]


def _finish(self, data, targets):
    if self.transform is not None:
        data = self.transform(data)
    if self.target_transform is not None:
        targets = self.target_transform(targets)
    if self.transforms is not None:
        data, targets = self.transforms(data, targets)
    return data, targets


@dataclass
class MemoryCachedDataset:
    dataset: Iterable
    device: Optional[str] = None
    transform: Optional[Callable] = None
    target_transform: Optional[Callable] = None
    transforms: Optional[Callable] = None
    samples_dict: dict = field(init=False, default_factory=dict)

    def __getitem__(self, index):
        try:
            data, targets = self.samples_dict[index]
        except KeyError:
            data, targets = self.dataset[index]
            if self.device is not None:
                data = data.to(self.device)
                targets = targets.to(self.device)
            self.samples_dict[index] = (data, targets)
        return _finish(self, data, targets)

    def __len__(self):
        return len(self.dataset)


def _stem(path):
    path = os.fspath(path)
    for ext in (".hdf5", ".npz"):
        if path.endswith(ext):
            return path[: -len(ext)]
    return path


def save_to_disk_cache(data, targets, file_path, compress=True):
    arrays = {}
    for name, value in (("data", data), ("target", targets)):
        for i, piece in enumerate(value if isinstance(value, tuple) else (value,)):
            if isinstance(piece, dict):
                for key, item in piece.items():
                    arrays[f"{name}/{i}/{key}"] = np.asarray(item)
            else:
                arrays[f"{name}/{i}"] = np.asarray(piece)
    target = _stem(file_path) + ".npz"
    tmp = target + ".tmp.npz"
    (np.savez_compressed if compress else np.savez)(tmp, **arrays)
    os.replace(tmp, target)


def _unpack(items):
    groups = {}
    for key, value in items:
        name, index, *rest = key.split("/")
        groups.setdefault(name, {}).setdefault(int(index), {})[rest[0] if rest else None] = value
    out = []
    for name in ("data", "target"):
        pieces = [v[None] if list(v) == [None] else {k: v[k] for k in v} for _, v in sorted(groups.get(name, {}).items())]
        out.append(pieces[0] if len(pieces) == 1 else pieces)
    return tuple(out)


def load_from_disk_cache(file_path):
    stem = _stem(file_path)
    if os.path.isfile(stem + ".npz"):
        with np.load(stem + ".npz", allow_pickle=False) as f:
            return _unpack((k, f[k][()]) for k in f.files)
    if os.path.isfile(stem + ".hdf5"):
        import h5py
        with h5py.File(stem + ".hdf5", "r") as f:
            items = []
            for name in ("data", "target"):
                for index in f[name].keys():
                    node = f[f"{name}/{index}"]
                    if hasattr(node, "keys"):
                        items.extend((f"{name}/{index}/{k}", node[k][()]) for k in node.keys())
                    else:
                        items.append((f"{name}/{index}", node[()]))
            return _unpack(items)
    raise FileNotFoundError(stem + ".npz")


@dataclass
class DiskCachedDataset:
    dataset: Iterable
    cache_path: str
    reset_cache: bool = False
    transform: Optional[Callable] = None
    target_transform: Optional[Callable] = None
    transforms: Optional[Callable] = None
    num_copies: int = 1
    compress: bool = True

    def __post_init__(self):
        os.makedirs(self.cache_path, exist_ok=True)
        if self.reset_cache:
            shutil.rmtree(self.cache_path)
            os.makedirs(self.cache_path)
        if self.dataset is None:
            files = [n for n in os.listdir(self.cache_path) if n.endswith((".npz", ".hdf5")) and not n.endswith(".tmp.npz")]
            self.n_samples = len({_stem(n) for n in files}) // self.num_copies
        else:
            self.n_samples = len(self.dataset)

    def _path(self, item, copy):
        return os.path.join(self.cache_path, f"{item}_{copy}")

    def __getitem__(self, item):
        if self.dataset is None and item >= self.n_samples:
            raise IndexError(f"This dataset only has {self.n_samples} items.")
        path = self._path(item, np.random.randint(self.num_copies))
        try:
            data, targets = load_from_disk_cache(path)
        except (FileNotFoundError, OSError):
            logging.info(f"Data {item}: {path} not in cache, generating it now")
            data, targets = self.dataset[item]
            save_to_disk_cache(data, targets, path, compress=self.compress)
            data, targets = load_from_disk_cache(path)
        return _finish(self, data, targets)

    def __len__(self):
        return self.n_samples


@dataclass
class Aug_DiskCachedDataset(DiskCachedDataset):
    all_transforms: Optional[dict] = None

    def __post_init__(self):
        super().__post_init__()
        self.pre_aug = self.all_transforms["pre_aug"]
        self.aug = self.all_transforms["augmentations"]
        self.post_aug = self.all_transforms["post_aug"]

    def generate_all(self, item):
        for copy in range(self.num_copies):
            try:
                load_from_disk_cache(self._path(item, copy))
            except (FileNotFoundError, OSError):
                self.generate_copy(item, copy)

    def generate_copy(self, item, copy):
        from .transforms import Compose
        self.aug[0].aug_index = copy
        self.dataset.transform = Compose(self.pre_aug + self.aug + self.post_aug)
        data, targets = self.dataset[item]
        save_to_disk_cache(data, targets, self._path(item, copy), compress=self.compress)

    def __getitem__(self, item):
        if self.dataset is None and item >= self.n_samples:
            raise IndexError(f"This dataset only has {self.n_samples} items.")
        copy = random.randint(0, self.num_copies - 1)
        path = self._path(item, copy)
        try:
            data, targets = load_from_disk_cache(path)
        except (FileNotFoundError, OSError):
            self.generate_copy(item, copy)
            data, targets = load_from_disk_cache(path)
        return _finish(self, data, targets)


class CachedDataset(DiskCachedDataset):
    def __init__(self, *args, **kwargs):
        warn("CachedDataset is deprecated; it points to DiskCachedDataset", DeprecationWarning, stacklevel=2)
        super().__init__(*args, **kwargs)
