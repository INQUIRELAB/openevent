"""Tonic datasets read from local files in the publisher layout: N-MNIST, N-Caltech101, DVSGesture, POKERDVS,
CIFAR10DVS and DSEC with Tonic's fields and arrays, plus N-CARS, Gen1 and 1Mpx through the SDK readers."""
import os
import re

import numpy as np
from numpy.lib import recfunctions as rfn

from .dataset import Dataset
from .io import make_structured_array, read_aedat4, read_mnist_file

__all__ = ["CIFAR10DVS", "DSEC", "DVSGesture", "Gen1", "NCALTECH101", "NCARS", "NMNIST", "POKERDVS", "Prophesee1Mpx"]


def _files(folder, suffix):
    found = []
    for path, dirs, files in os.walk(folder):
        dirs.sort()
        found.extend(os.path.join(path, f) for f in sorted(files) if f.endswith(suffix))
    return found


def _bins(folder):
    return _files(folder, "bin")


def _sdk_events(path, dtype, **options):
    from ... import open as _open
    ev = _open(os.fspath(path), **options).read()
    out = np.empty(len(ev), dtype)
    for name in dtype.names:
        out[name] = ev[name]
    return out


class NMNIST(Dataset):
    train_filename = "train.zip"
    train_folder = "Train"
    test_filename = "test.zip"
    test_folder = "Test"
    classes = ["0 - zero", "1 - one", "2 - two", "3 - three", "4 - four", "5 - five", "6 - six", "7 - seven", "8 - eight", "9 - nine"]
    sensor_size = (34, 34, 2)
    dtype = np.dtype([("x", int), ("y", int), ("t", int), ("p", int)])
    ordering = dtype.names

    def __init__(self, save_to, train=True, first_saccade_only=False, stabilize=False, transform=None, target_transform=None, transforms=None):
        super().__init__(save_to, transform=transform, target_transform=target_transform, transforms=transforms)
        self.train = train
        self.first_saccade_only = first_saccade_only
        self.stabilize = stabilize
        self.filename = self.train_filename if train else self.test_filename
        self.folder_name = self.train_folder if train else self.test_folder
        self.data = _bins(self._ensure_folder(".bin"))
        self.targets = [int(os.path.dirname(p)[-1]) for p in self.data]

    def __getitem__(self, index):
        events = read_mnist_file(self.data[index], dtype=self.dtype)
        if self.first_saccade_only:
            events = events[events["t"] < 1e5]
        if self.stabilize:
            events = stabilize(events)
        return self._apply(events, self.targets[index])

    def __len__(self):
        return len(self.data)


def stabilize(events):
    t = events["t"]
    x = np.asarray(events["x"], np.float64)
    y = np.asarray(events["y"], np.float64)
    one = t <= 105000.0
    two = (t > 105000.0) & (t <= 210000.0)
    three = t > 210000.0
    x[one] = 4 + x[one] - 3.5 * t[one] / 105000.0
    y[one] = 2 + y[one] - 7 * t[one] / 105000.0
    x[two] = 4 + x[two] - 3.5 - 3.5 * (t[two] - 105000.0) / 105000.0
    y[two] = 2 + y[two] - 7 + 7 * (t[two] - 105000.0) / 105000.0
    x[three] = 4 + x[three] - 7 + 7 * (t[three] - 210000.0) / 105000.0
    y[three] = 2 + y[three]
    events["x"] = np.asarray(np.round(x), np.int64)
    events["y"] = np.asarray(np.round(y), np.int64)
    return events[~((x < 0) | (y < 0) | (x > 33) | (y > 33))]


class NCALTECH101(Dataset):
    filename = "Caltech101.zip"
    folder_name = "Caltech101"
    sensor_size = None
    dtype = np.dtype([("x", int), ("y", int), ("t", int), ("p", int)])
    ordering = dtype.names

    def __init__(self, save_to, transform=None, target_transform=None, transforms=None):
        super().__init__(save_to, transform=transform, target_transform=target_transform, transforms=transforms)
        self.data = _bins(self._ensure_folder(".bin"))
        self.targets = [os.path.basename(os.path.dirname(p)) for p in self.data]

    def __getitem__(self, index):
        events = read_mnist_file(self.data[index], dtype=self.dtype)
        events["x"] -= events["x"].min()
        events["y"] -= events["y"].min()
        return self._apply(events, self.targets[index])

    def __len__(self):
        return len(self.data)


class DVSGesture(Dataset):
    train_filename = "ibmGestureTrain.tar.gz"
    test_filename = "ibmGestureTest.tar.gz"
    classes = ["Hand clapping", "Right hand wave", "Left hand wave", "Right arm cw", "Right arm ccw", "Left arm cw",
               "Left arm ccw", "Arm roll", "Air drums", "Air guitar", "Other gestures"]
    sensor_size = (128, 128, 2)
    dtype = np.dtype([("x", np.int16), ("y", np.int16), ("p", bool), ("t", np.int64)])
    ordering = dtype.names

    def __init__(self, save_to, train=True, transform=None, target_transform=None, transforms=None):
        super().__init__(save_to, transform=transform, target_transform=target_transform, transforms=transforms)
        self.train = train
        self.filename = self.train_filename if train else self.test_filename
        self.folder_name = "ibmGestureTrain" if train else "ibmGestureTest"
        self.users = []
        self.lighting = []
        root = self._ensure_folder(".npy")
        for path, dirs, files in os.walk(root):
            rel = os.path.relpath(path, root)
            if rel == ".":
                continue
            user, lighting = rel.split("_", 1)
            dirs.sort()
            for file in files:
                if file.endswith("npy"):
                    self.data.append(os.path.join(path, file))
                    self.targets.append(int(file[:-4]))
                    self.users.append(int(user[4:]))
                    self.lighting.append(lighting)

    def __getitem__(self, index):
        events = np.load(self.data[index])
        events[:, 3] *= 1000
        events = rfn.unstructured_to_structured(events, self.dtype)
        return self._apply(events, self.targets[index])

    def __len__(self):
        return len(self.data)


class POKERDVS(Dataset):
    train_filename = "pips_train.tar.gz"
    test_filename = "pips_test.tar.gz"
    classes = ["cl", "he", "di", "sp"]
    int_classes = dict(zip(classes, range(4)))
    sensor_size = (35, 35, 2)
    dtype = np.dtype([("t", int), ("x", int), ("y", int), ("p", int)])
    ordering = dtype.names

    def __init__(self, save_to, train=True, transform=None, target_transform=None, transforms=None):
        super().__init__(save_to, transform=transform, target_transform=target_transform, transforms=transforms)
        self.train = train
        self.filename = self.train_filename if train else self.test_filename
        self.folder_name = "pips_train" if train else "pips_test"
        for path, dirs, files in os.walk(self._ensure_folder(".npy")):
            for file in sorted(files):
                if file.endswith("npy"):
                    self.data.append(np.load(os.path.join(path, file)))
                    self.targets.append(self.int_classes[path[-2:]])

    def __getitem__(self, index):
        events = rfn.unstructured_to_structured(self.data[index], self.dtype)
        return self._apply(events, self.targets[index])

    def __len__(self):
        return len(self.data)


class CIFAR10DVS(Dataset):
    filename = "CIFAR10DVS.zip"
    folder_name = ""
    dtype = np.dtype([("t", np.uint64), ("x", np.uint16), ("y", np.uint16), ("p", bool)])
    ordering = dtype.names
    sensor_size = (128, 128, 2)
    classes = {"airplane": 0, "automobile": 1, "bird": 2, "cat": 3, "deer": 4, "dog": 5, "frog": 6, "horse": 7, "ship": 8, "truck": 9}

    def __init__(self, save_to, transform=None, target_transform=None, transforms=None):
        super().__init__(save_to, transform=transform, target_transform=target_transform, transforms=transforms)
        for path in _files(self._ensure_folder(".aedat4"), "aedat4"):
            self.data.append(path)
            self.targets.append(self.classes[os.path.basename(os.path.dirname(path))])

    def __getitem__(self, index):
        events = read_aedat4(self.data[index])
        events.dtype.names = ("t", "x", "y", "p")
        return self._apply(events, self.targets[index])

    def __len__(self):
        return len(self.data)


class NCARS(Dataset):
    """N-CARS (Sironi et al. 2018): ``NCARS/n-cars_{train,test}/{background,cars}/*.dat``; target 1 is a car."""
    filename = "Prophesee_Dataset_n_cars.zip"
    classes = ["background", "cars"]
    sensor_size = (120, 100, 2)
    dtype = np.dtype([("x", np.int16), ("y", np.int16), ("t", np.int64), ("p", bool)])
    ordering = dtype.names

    def __init__(self, save_to, train=True, transform=None, target_transform=None, transforms=None):
        super().__init__(save_to, transform=transform, target_transform=target_transform, transforms=transforms)
        self.train = train
        self.folder_name = "n-cars_train" if train else "n-cars_test"
        for path in _files(self._ensure_folder(".dat"), ".dat"):
            label = os.path.basename(os.path.dirname(path))
            if label in self.classes:
                self.data.append(path)
                self.targets.append(self.classes.index(label))

    def __getitem__(self, index):
        return self._apply(_sdk_events(self.data[index], self.dtype), self.targets[index])

    def __len__(self):
        return len(self.data)


_TD = re.compile(r"(.+)_td\.dat$")


class _PropheseeDetection(Dataset):
    dtype = np.dtype([("t", np.int64), ("x", np.int16), ("y", np.int16), ("p", bool)])
    ordering = dtype.names
    splits = ("train", "val", "test")

    def __init__(self, save_to, split="train", transform=None, target_transform=None, transforms=None):
        super().__init__(save_to, transform=transform, target_transform=target_transform, transforms=transforms)
        if split not in self.splits:
            raise ValueError(f"{self.__class__.__name__}: split is one of {self.splits}, not {split!r}")
        self.split = split
        self.folder_name = split
        for path in _files(self._ensure_folder("_td.dat"), "_td.dat"):
            self.data.append(path)
            self.targets.append(_TD.match(path).group(1) + "_bbox.npy")

    def __getitem__(self, index):
        events = _sdk_events(self.data[index], self.dtype)
        boxes = np.load(self.targets[index]) if os.path.isfile(self.targets[index]) else None
        return self._apply(events, boxes)

    def __len__(self):
        return len(self.data)


class Gen1(_PropheseeDetection):
    """Prophesee Gen1 automotive detection (de Tournemire et al. 2020): ``Gen1/{train,val,test}/*_td.dat`` with
    ``*_bbox.npy``; the target is the box array."""
    filename = "gen1.tar"
    classes = ["car", "pedestrian"]
    sensor_size = (304, 240, 2)


class Prophesee1Mpx(_PropheseeDetection):
    """Prophesee 1 Megapixel automotive detection (Perot et al. 2020): ``Prophesee1Mpx/{train,val,test}/*_td.dat``
    with ``*_bbox.npy``."""
    filename = "1mpx.tar"
    classes = ["pedestrian", "two wheeler", "car", "truck", "bus", "traffic sign", "traffic light"]
    sensor_size = (1280, 720, 2)


class DSEC(Dataset):
    """DSEC (Gehrig et al. 2021) event streams: ``DSEC/<recording>/events_left/events.h5`` as Tonic lays it out,
    ``<recording>/events/left/events.h5`` as the publisher does, or the publisher's ``<recording>_events_left.zip``.
    ``split`` is ``"train"``, ``"test"`` or a list of recording names; each item is
    ``([{side: events, "ms_to_idx": index}], [])`` with ``t`` on the recording clock, as in Tonic."""
    sensor_size = (640, 480, 2)
    dtype = np.dtype([("x", np.int16), ("y", np.int16), ("t", np.int64), ("p", bool)])
    ordering = dtype.names

    def __init__(self, save_to, split="train", data_selection="events_left", target_selection=None, transform=None,
                 target_transform=None, transforms=None):
        super().__init__(save_to, transform=transform, target_transform=target_transform, transforms=transforms)
        selection = [data_selection] if isinstance(data_selection, str) else list(data_selection or [])
        bad = [d for d in selection if d not in ("events_left", "events_right")]
        if bad or not selection:
            raise ValueError(f"DSEC: this reader serves events_left and events_right, not {bad or selection}")
        if target_selection:
            raise ValueError("DSEC: disparity and optical-flow targets are not read here; pass target_selection=None")
        self.data_selection = selection
        self.target_selection = []
        self._found = self._recordings()
        if isinstance(split, str):
            under = os.path.join(self.location_on_system, split)
            names = sorted(n for n, sides in self._found.items() if all(s in sides for s in selection)
                           and (not os.path.isdir(under) or any(p.startswith(under + os.sep) for p in sides.values())))
        else:
            names = list(split)
        missing = [n for n in names if not all(s in self._found.get(n, {}) for s in selection)]
        if missing or not names:
            raise FileNotFoundError(f"DSEC: no {selection} for {missing or split!r} under {self.location_on_system}")
        self.recording_selection = names

    def _recordings(self):
        out = {}
        for path, dirs, files in os.walk(self.location_on_system):
            dirs.sort()
            for f in files:
                full = os.path.join(path, f)
                for side in ("events_left", "events_right"):
                    if f.endswith(f"_{side}.zip"):
                        out.setdefault(f[: -len(f"_{side}.zip")], {})[side] = full
                    elif f == "events.h5":
                        here, parent = os.path.basename(path), os.path.dirname(path)
                        if here == side:
                            out.setdefault(os.path.basename(parent), {})[side] = full
                        elif here == side.split("_")[1] and os.path.basename(parent) == "events":
                            out.setdefault(os.path.basename(os.path.dirname(parent)), {})[side] = full
        return out

    def __getitem__(self, index):
        import h5py

        from ..._universal import member_path
        name = self.recording_selection[index]
        data = []
        for side in self.data_selection:
            path = self._found[name][side]
            if path.endswith(".zip"):
                path = member_path(path, "events.h5")
            with h5py.File(path, "r") as f:
                ev = f["events"]
                arr = make_structured_array(ev["x"][()], ev["y"][()], ev["t"][()], ev["p"][()], dtype=self.dtype)
                arr["t"] += f["t_offset"][()]
                data.append({side: arr, "ms_to_idx": f["ms_to_idx"][()]})
        targets = []
        if self.transform is not None:
            data = self.transform(data)
        if self.target_transform is not None:
            targets = self.target_transform(targets)
        if self.transforms is not None:
            data, targets = self.transforms(data, targets)
        return data, targets

    def __len__(self):
        return len(self.recording_selection)
