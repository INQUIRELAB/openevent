import os

try:
    import lightning as _lightning
except ImportError:
    try:
        import pytorch_lightning as _lightning
    except ImportError as error:
        raise ImportError("Lightning support requires pip install 'event-vision-sdk[lightning]'") from error

from torch.utils.data import DataLoader, Dataset, IterableDataset

from . import torch as _uetorch

__all__ = ["EventDataModule"]

_STAGES = {"fit": ("train", "val"), "validate": ("val",), "test": ("test",), "predict": ("predict",)}


class EventDataModule(_lightning.LightningDataModule):
    def __init__(self, train=None, val=None, test=None, predict=None, *, batch_size=1, num_workers=0,
                 collate_fn=_uetorch.collate, shuffle=True, persistent_workers=None, pin_memory=False,
                 window_us=None, n_events=None, transform=None, dataset_kwargs=None, **loader_kwargs):
        super().__init__()
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.collate_fn = collate_fn
        self.shuffle = shuffle
        self.persistent_workers = num_workers > 0 if persistent_workers is None else persistent_workers
        self.pin_memory = pin_memory
        self.loader_kwargs = loader_kwargs
        self._dataset_kwargs = dict(dataset_kwargs or {}, window_us=window_us, n_events=n_events, transform=transform)
        self._given = {"train": train, "val": val, "test": test, "predict": predict}
        self.datasets = {}
        self._hide_missing()

    def _hide_missing(self):
        for split, given in self._given.items():
            if given is None:
                hook = f"{split}_dataloader"
                setattr(self, hook, getattr(_lightning.LightningDataModule, hook).__get__(self))

    def __getstate__(self):
        state = self.__dict__.copy()
        for split in self._given:
            state.pop(f"{split}_dataloader", None)
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._hide_missing()

    def _dataset(self, split):
        if split not in self.datasets:
            given = self._given[split]
            if given is None:
                return None
            if isinstance(given, Dataset):
                self.datasets[split] = given
            else:
                files = [given] if isinstance(given, (str, bytes, os.PathLike)) else list(given)
                kwargs = {k: v for k, v in self._dataset_kwargs.items() if v is not None}
                self.datasets[split] = _uetorch.EventDataset(files, **kwargs)
        return self.datasets[split]

    def setup(self, stage=None):
        for split in _STAGES.get(stage, tuple(self._given)):
            self._dataset(split)

    def _loader(self, split, shuffle):
        dataset = self._dataset(split)
        shuffle = shuffle and not isinstance(dataset, IterableDataset)
        return DataLoader(dataset, batch_size=self.batch_size, shuffle=shuffle, num_workers=self.num_workers,
                          collate_fn=self.collate_fn, persistent_workers=self.persistent_workers and self.num_workers > 0,
                          pin_memory=self.pin_memory, **self.loader_kwargs)

    def train_dataloader(self):
        return self._loader("train", self.shuffle)

    def val_dataloader(self):
        return self._loader("val", False)

    def test_dataloader(self):
        return self._loader("test", False)

    def predict_dataloader(self):
        return self._loader("predict", False)
