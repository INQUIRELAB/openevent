"""Tonic's ``Dataset`` base: ``save_to/<ClassName>`` holds the data, transforms apply on ``__getitem__``."""
import os
from pathlib import Path

__all__ = ["Dataset"]


class Dataset:
    filename = ""
    folder_name = ""

    def __init__(self, save_to, transform=None, target_transform=None, transforms=None):
        self.location_on_system = os.path.join(os.path.expanduser(os.fspath(save_to)), self.__class__.__name__)
        self.transform = transform
        self.target_transform = target_transform
        self.transforms = transforms
        self.data = []
        self.targets = []

    def __repr__(self):
        return self.__class__.__name__

    def _apply(self, events, target):
        if self.transform is not None:
            events = self.transform(events)
        if self.target_transform is not None:
            target = self.target_transform(target)
        if self.transforms is not None:
            events, target = self.transforms(events, target)
        return events, target

    def _is_file_present(self):
        return os.path.isfile(os.path.join(self.location_on_system, self.filename))

    def _folder_contains_at_least_n_files_of_type(self, n_files, file_type):
        return sum(1 for _ in Path(self.location_on_system, self.folder_name).glob(f"**/*{file_type}")) >= n_files

    def _ensure_folder(self, suffix):
        folder = os.path.join(self.location_on_system, self.folder_name)
        if self._folder_contains_at_least_n_files_of_type(1, suffix):
            return folder
        archive = os.path.join(self.location_on_system, self.filename)
        if os.path.isfile(archive):
            from ...datasets import _unpack
            _unpack(archive, "local", self.location_on_system)
            if self._folder_contains_at_least_n_files_of_type(1, suffix):
                return folder
        raise FileNotFoundError(
            f"{self.__class__.__name__}: no {suffix} files under {folder} and no {self.filename} in {self.location_on_system}; "
            f"place the publisher archive there (event_vision_sdk.datasets.fetch downloads registry copies)")

    def _check_exists(self):
        return self._is_file_present()
