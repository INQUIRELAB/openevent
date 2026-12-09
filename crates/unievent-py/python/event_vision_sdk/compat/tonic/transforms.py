"""Tonic 1.7 transforms with the same names, fields, defaults and outputs, on vectorized kernels."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterable, Optional, Tuple, Union

import numpy as np
from numpy.lib import recfunctions as rfn

from . import functional

__all__ = [
    "CenterCrop", "Compose", "CropTime", "Decimation", "Denoise", "Downsample", "DropEvent", "DropEventByArea",
    "DropEventByTime", "DropPixel", "EventDownsampling", "EventDrop", "MergePolarities", "NumpyAsType",
    "RandomCrop", "RandomDropPixel", "RandomFlipLR", "RandomFlipPolarity", "RandomFlipUD", "RandomTimeReversal",
    "RefractoryPeriod", "Repeat", "SpatialJitter", "TimeAlignment", "TimeJitter", "TimeSkew", "ToAveragedTimesurface",
    "ToBinaRep", "ToDLPack", "ToFrame", "ToImage", "ToOneHotEncoding", "ToSparseTensor", "ToTimesurface", "ToVoxelGrid",
    "UniformNoise",
]

Sensor = Tuple[int, int, int]


class Compose:
    def __init__(self, transforms: Iterable[Callable]):
        self.transforms = transforms

    def __call__(self, events):
        for t in self.transforms:
            if len(events) == 0:
                break
            events = t(events)
        return events

    def __repr__(self):
        return self.__class__.__name__ + "(" + "".join(f"\n    {t}" for t in self.transforms) + "\n)"


@dataclass
class CenterCrop:
    sensor_size: Sensor
    size: Union[int, Tuple[int, int]]

    def __call__(self, events):
        if isinstance(self.size, int):
            self.size = [self.size, self.size]
        dx = (self.sensor_size[0] - self.size[0]) // 2
        dy = (self.sensor_size[1] - self.size[1]) // 2
        x0, y0 = max(dx, 0), max(dy, 0)
        x, y = events["x"], events["y"]
        out = events[(x0 <= x) & (x < x0 + self.size[0]) & (y0 <= y) & (y < y0 + self.size[1])]
        out["x"] -= dx
        out["y"] -= dy
        return out


@dataclass
class CropTime:
    min: int = 0
    max: Optional[int] = None

    def __call__(self, events):
        assert "t" in events.dtype.names
        if self.max is None:
            self.max = np.max(events["t"])
        return events[(events["t"] >= self.min) & (events["t"] <= self.max)]


@dataclass(frozen=True)
class Denoise:
    filter_time: float

    def __call__(self, events):
        return functional.denoise_numpy(events=events, filter_time=self.filter_time)


@dataclass
class Decimation:
    n: int

    def __call__(self, events):
        return functional.decimate_numpy(events=events, n=self.n)


@dataclass(frozen=True)
class DropEvent:
    p: Union[float, Tuple[float, float]]

    @staticmethod
    def get_params(p):
        if isinstance(p, tuple):
            p = (p[1] - p[0]) * np.random.random_sample() + p[0]
        return p

    def __call__(self, events):
        return functional.drop_event_numpy(events=events, drop_probability=self.get_params(p=self.p))


@dataclass(frozen=True)
class DropEventByTime:
    duration_ratio: Union[float, Tuple[float, float]] = 0.2

    def __call__(self, events):
        return functional.drop_by_time_numpy(events, self.duration_ratio)


@dataclass(frozen=True)
class DropEventByArea:
    sensor_size: Sensor
    area_ratio: Union[float, Tuple[float, float]] = 0.2

    def __call__(self, events):
        return functional.drop_by_area_numpy(events, self.sensor_size, self.area_ratio)


@dataclass
class DropPixel:
    coordinates: Optional[list] = None
    hot_pixel_frequency: Optional[int] = None

    def __call__(self, events):
        if len(events) == 0:
            return events
        if events.dtype.names is not None:
            if self.hot_pixel_frequency:
                self.coordinates = functional.identify_hot_pixel(events=events, hot_pixel_frequency=self.hot_pixel_frequency)
            return functional.drop_pixel_numpy(events=events, coordinates=self.coordinates)
        if events.ndim in (3, 4):
            if self.hot_pixel_frequency:
                self.coordinates = functional.identify_hot_pixel_raster(events=events, hot_pixel_frequency=self.hot_pixel_frequency)
            return functional.drop_pixel_raster(events, self.coordinates)


@dataclass(frozen=True)
class Downsample:
    time_factor: float = 1
    spatial_factor: Union[float, Tuple[float, float]] = 1
    sensor_size: Optional[Sensor] = None
    target_size: Optional[Tuple[int, int]] = None

    @staticmethod
    def get_params(spatial_factor):
        return spatial_factor if isinstance(spatial_factor, tuple) else (spatial_factor, spatial_factor)

    def __call__(self, events):
        events = events.copy()
        if self.target_size is not None:
            assert self.sensor_size is not None
            factor = np.asarray(self.target_size) / self.sensor_size[:-1]
        else:
            factor = self.get_params(spatial_factor=self.spatial_factor)
        events = functional.time_skew_numpy(events, coefficient=self.time_factor)
        if "x" in events.dtype.names:
            events["x"] = events["x"] * factor[0]
        if "y" in events.dtype.names:
            events["y"] = events["y"] * factor[1]
        return events


@dataclass(frozen=True)
class EventDrop:
    sensor_size: Sensor

    def __call__(self, events):
        choice = np.random.randint(0, 4)
        if choice == 0:
            return events
        if choice == 1:
            return functional.drop_by_time_numpy(events, np.random.randint(1, 10) / 10.0)
        if choice == 2:
            return functional.drop_by_area_numpy(events, self.sensor_size, np.random.randint(1, 6) / 20.0)
        return functional.drop_event_numpy(events, np.random.randint(1, 10) / 10.0)


@dataclass(frozen=True)
class EventDownsampling:
    sensor_size: Sensor
    target_size: Tuple[int, int]
    downsampling_method: str
    dt: Optional[float] = None
    noise_threshold: Optional[int] = None
    differentiator_time_bins: Optional[int] = None

    def __call__(self, events):
        assert self.downsampling_method in ("integrator", "differentiator")
        if self.downsampling_method == "integrator":
            return functional.integrator_downsample(events=events, sensor_size=self.sensor_size, target_size=self.target_size,
                                                    dt=self.dt, noise_threshold=self.noise_threshold)
        return functional.differentiator_downsample(events=events, sensor_size=self.sensor_size, target_size=self.target_size,
                                                    dt=self.dt, noise_threshold=self.noise_threshold,
                                                    differentiator_time_bins=self.differentiator_time_bins)


@dataclass(frozen=True)
class MergePolarities:
    def __call__(self, events):
        events = events.copy()
        events["p"] = np.zeros_like(events["p"])
        return events


@dataclass(frozen=True)
class RandomCrop:
    sensor_size: Sensor
    target_size: Tuple[int, int]

    def __call__(self, events):
        return functional.crop_numpy(events=events, sensor_size=self.sensor_size, target_size=self.target_size)


def _random_pixels(width, height, p):
    xs, ys = np.where(np.random.rand(width, height) < p)
    return list(zip(xs, ys))


@dataclass
class RandomDropPixel:
    p: float
    sensor_size: Optional[Sensor] = None

    def __call__(self, events):
        if events.dtype.names is not None:
            if self.sensor_size is None:
                width, height = int(events["x"].max() + 1), int(events["y"].max() + 1)
            else:
                width, height = self.sensor_size[0], self.sensor_size[1]
            return functional.drop_pixel_numpy(events=events, coordinates=_random_pixels(width, height, self.p))
        if events.ndim in (3, 4):
            height, width = events.shape[-2:]
            return functional.drop_pixel_raster(events, _random_pixels(width, height, self.p))


def _flip_polarity(events):
    events["p"] = np.invert(events["p"].astype(bool)).astype(events.dtype["p"])


@dataclass(frozen=True)
class RandomFlipPolarity:
    p: float = 0.5

    def __post_init__(self):
        assert 0 <= self.p <= 1

    def __call__(self, events):
        events = events.copy()
        assert "p" in events.dtype.names
        if np.random.rand() <= self.p:
            _flip_polarity(events)
        return events


@dataclass(frozen=True)
class RandomFlipLR:
    sensor_size: Sensor
    p: float = 0.5

    def __post_init__(self):
        assert 0 <= self.p <= 1

    def __call__(self, events):
        events = events.copy()
        assert "x" in events.dtype.names
        if np.random.rand() <= self.p:
            events["x"] = self.sensor_size[0] - 1 - events["x"]
        return events


@dataclass(frozen=True)
class RandomFlipUD:
    sensor_size: Sensor
    p: float = 0.5

    def __post_init__(self):
        assert 0 <= self.p <= 1

    def __call__(self, events):
        events = events.copy()
        assert "y" in events.dtype.names
        if np.random.rand() <= self.p:
            events["y"] = self.sensor_size[1] - 1 - events["y"]
        return events


@dataclass(frozen=True)
class RandomTimeReversal:
    p: float = 0.5
    flip_polarities: bool = True

    def __post_init__(self):
        assert 0 <= self.p <= 1

    def __call__(self, events):
        events = events.copy()
        if np.random.rand() < self.p:
            if events.ndim in (3, 4):
                return events[::-1, ::-1, ...].copy()
            assert "p" in events.dtype.names
            events["t"] = np.max(events["t"]) - events["t"]
            if self.flip_polarities:
                _flip_polarity(events)
            events = events[::-1]
        return events


@dataclass(frozen=True)
class RefractoryPeriod:
    delta: Union[int, Tuple[int, int]]

    @staticmethod
    def get_params(delta):
        if isinstance(delta, tuple):
            delta = int((delta[1] - delta[0]) * np.random.random_sample() + delta[0])
        return delta

    def __call__(self, events):
        return functional.refractory_period_numpy(events=events, refractory_period=self.get_params(delta=self.delta))


@dataclass(frozen=True)
class SpatialJitter:
    sensor_size: Sensor
    var_x: float = 1
    var_y: float = 1
    sigma_xy: float = 0
    clip_outliers: bool = False

    def __call__(self, events):
        return functional.spatial_jitter_numpy(events=events.copy(), sensor_size=self.sensor_size, var_x=self.var_x,
                                               var_y=self.var_y, sigma_xy=self.sigma_xy, clip_outliers=self.clip_outliers)


@dataclass
class TimeAlignment:
    def __call__(self, events):
        events = events.copy()
        assert "t" in events.dtype.names
        events["t"] -= np.min(events["t"])
        return events


@dataclass(frozen=True)
class TimeJitter:
    std: float
    clip_negative: bool = True
    sort_timestamps: bool = False

    def __call__(self, events):
        return functional.time_jitter_numpy(events.copy(), self.std, self.clip_negative, self.sort_timestamps)


@dataclass(frozen=True)
class TimeSkew:
    coefficient: Union[float, Tuple[float, float]]
    offset: Union[float, Tuple[float, float]] = 0

    def __call__(self, events):
        return functional.time_skew_numpy(events.copy(), self.coefficient, self.offset)


@dataclass(frozen=True)
class UniformNoise:
    sensor_size: Sensor
    n: Union[int, Tuple[int, int]]

    @staticmethod
    def get_params(n):
        if isinstance(n, tuple):
            n = int((n[1] - n[0]) * np.random.random_sample() + n[0])
        return n

    def __call__(self, events):
        if len(events) == 0:
            return events
        return functional.uniform_noise_numpy(events=events, sensor_size=self.sensor_size, n=self.get_params(n=self.n))


@dataclass(frozen=True)
class NumpyAsType:
    dtype: np.dtype

    def __call__(self, events):
        src = getattr(events.dtype, "names", None) is not None
        dst = getattr(self.dtype, "names", None) is not None
        if src and not dst:
            return rfn.structured_to_unstructured(events, self.dtype)
        if dst and not src:
            return rfn.unstructured_to_structured(events, self.dtype)
        if src and dst:
            raise TypeError("NumpyAsType casts between structured and plain arrays; use numpy.lib.recfunctions for structured to structured")
        return events.astype(self.dtype)


@dataclass(frozen=True)
class ToAveragedTimesurface:
    sensor_size: Sensor
    surface_size: int = 5
    cell_size: int = 10
    time_window: float = 1e3
    tau: float = 100
    decay: str = "exp"

    def __call__(self, events):
        return functional.to_averaged_timesurface_numpy(events, sensor_size=self.sensor_size, cell_size=self.cell_size,
                                                        surface_size=self.surface_size, time_window=self.time_window,
                                                        tau=self.tau, decay=self.decay)


@dataclass(frozen=True)
class ToFrame:
    sensor_size: Optional[Sensor]
    time_window: Optional[float] = None
    event_count: Optional[int] = None
    n_time_bins: Optional[int] = None
    n_event_bins: Optional[int] = None
    overlap: float = 0
    include_incomplete: bool = False
    start_time: Optional[float] = None
    end_time: Optional[float] = None

    def __call__(self, events):
        if len(events) == 0:
            w, h, p = self.sensor_size
            if self.time_window is not None or self.event_count is not None:
                return np.zeros((1, p, w, h))
            if self.n_event_bins is not None:
                return np.zeros((self.n_event_bins, p, w, h))
            if self.n_time_bins is not None:
                return np.zeros((self.n_time_bins, p, w, h))
            raise ValueError("No slicing method specified.")
        return functional.to_frame_numpy(events=events, sensor_size=self.sensor_size, time_window=self.time_window,
                                         event_count=self.event_count, n_time_bins=self.n_time_bins,
                                         n_event_bins=self.n_event_bins, overlap=self.overlap,
                                         include_incomplete=self.include_incomplete, start_time=self.start_time,
                                         end_time=self.end_time)


@dataclass(frozen=True)
class ToSparseTensor:
    sensor_size: Sensor
    time_window: Optional[float] = None
    event_count: Optional[int] = None
    n_time_bins: Optional[int] = None
    n_event_bins: Optional[int] = None
    overlap: float = 0
    include_incomplete: bool = False

    def __call__(self, events):
        try:
            import torch
        except ImportError as err:
            raise ImportError("PyTorch not installed.") from err
        frames = functional.to_frame_numpy(events=events, sensor_size=self.sensor_size, time_window=self.time_window,
                                           event_count=self.event_count, n_time_bins=self.n_time_bins,
                                           n_event_bins=self.n_event_bins, overlap=self.overlap,
                                           include_incomplete=self.include_incomplete)
        return torch.from_numpy(frames).to_sparse()


@dataclass(frozen=True)
class ToImage:
    sensor_size: Sensor

    def __call__(self, events):
        return functional.to_frame_numpy(events=events, sensor_size=self.sensor_size, event_count=len(events)).squeeze(0)


@dataclass(frozen=True)
class ToTimesurface:
    sensor_size: Sensor
    dt: float
    tau: float

    def __call__(self, events):
        return functional.to_timesurface_numpy(events=events, sensor_size=self.sensor_size, dt=self.dt, tau=self.tau)


@dataclass(frozen=True)
class ToVoxelGrid:
    sensor_size: Sensor
    n_time_bins: int

    def __call__(self, events):
        return functional.to_voxel_grid_numpy(events, self.sensor_size, self.n_time_bins)


@dataclass(frozen=True)
class ToBinaRep:
    n_frames: Optional[int] = 1
    n_bits: Optional[int] = 8

    def __call__(self, event_frames):
        return functional.to_bina_rep_numpy(event_frames, self.n_frames, self.n_bits)


@dataclass(frozen=True)
class Repeat:
    n_repeat: int

    def __call__(self, target):
        return np.tile(np.expand_dims(target, 0), [self.n_repeat, 1])


@dataclass(frozen=True)
class ToOneHotEncoding:
    n_classes: int

    def __call__(self, target):
        return np.eye(self.n_classes)[target]


@dataclass(frozen=True)
class ToDLPack:
    """Hands a sample to any DLPack consumer with no copy: structured events become SDK ``DLPackEvents``
    (``.x .y .p .t``, ``.to_torch()``, ``torch.from_dlpack`` gives the packed ``[N, 4]`` int64 tensor), dense
    frames and voxel grids come back as C-contiguous arrays, which NumPy exports through ``__dlpack__``."""
    sensor_size: Optional[Sensor] = None

    def __call__(self, data):
        from ...tonic import from_tonic
        if hasattr(data, "to_dlpack") and not isinstance(data, np.ndarray):
            return data.to_dlpack()
        data = np.asarray(data)
        if data.dtype.names:
            return from_tonic(data, self.sensor_size).as_soa().to_dlpack()
        return np.ascontiguousarray(data)
