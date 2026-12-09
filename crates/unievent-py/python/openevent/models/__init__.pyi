import builtins
import os
from dataclasses import dataclass
from typing import Any, Literal, Mapping, Optional, Union, overload

import numpy as np

from ._radial_and_rolling import RollingHorizonS5 as RollingHorizonS5
from ._radial_and_rolling import apply_discrete_radial_cap as apply_discrete_radial_cap
from ._radial_and_rolling import cap_s5_radial_poles as cap_s5_radial_poles
from ._radial_and_rolling import fp16_pole_check as fp16_pole_check
from ._radial_and_rolling import radial_cap_radius as radial_cap_radius

__all__ = ["ModelCard", "list", "info", "load", "bundle_roots", "RollingHorizonS5", "apply_discrete_radial_cap", "cap_s5_radial_poles",
           "fp16_pole_check", "radial_cap_radius"]


@dataclass(frozen=True)
class ModelCard:
    name: str
    aliases: tuple[str, ...]
    family: str
    arch: str
    dataset: str
    classes: tuple[str, ...]
    sensor_wh: tuple[int, int]
    nominal_dt_us: int
    nominal_window_us: int
    clock: str
    input: Mapping[str, Any]
    code_id: str
    bundle: str
    weights_file: str
    weights_sha256: Optional[str]
    precision: str
    variant: str
    layout: Optional[str] = ...
    chunk: Optional[int] = ...
    overrides: tuple[str, ...] = ...
    confidence: float = ...
    state_policy: str = ...
    available: bool = ...
    base: Optional[str] = ...
    recipe: Mapping[str, Any] = ...
    source: str = ...

    def to_dict(self) -> dict[str, Any]: ...
    @property
    def digest(self) -> str: ...


@dataclass(frozen=True)
class Detections:
    boxes_xyxy: np.ndarray
    scores: np.ndarray
    class_ids: np.ndarray
    class_names: tuple[str, ...]
    t_end_us: int
    dt_us: int
    window_us: int
    latency_ms: float
    state_norm: Optional[float] = ...

    def __len__(self) -> int: ...


@dataclass(frozen=True)
class SpectralReport:
    n_modes: int
    n_rhp: int
    n_nonfinite: int
    training_rho_max: Optional[float]
    rho_zoh: float
    rho_discrete_nominal: float
    rho_discrete_step: Optional[float]
    discretizer: str
    streaming: str
    last_dt_us: Optional[int] = ...


class CausalModel:
    card: ModelCard
    streaming: str
    bundle_root: str
    out_of_range: builtins.list[dict[str, int]]
    @property
    def classes(self) -> tuple[str, ...]: ...
    @property
    def t_end_us(self) -> Optional[int]: ...
    def reset(self, *, start_us: Optional[int] = ...) -> None: ...
    def step(self, events: Any, dt_us: int, *, t_end_us: Optional[int] = ..., window_us: Optional[int] = ..., copy: bool = ...) -> Detections: ...
    def spectral_report(self) -> SpectralReport: ...
    def metadata(self) -> dict[str, Any]: ...


def list(*, family: Optional[str] = ..., dataset: Optional[str] = ..., available_only: bool = ...) -> builtins.list[str]: ...
def info(name: str) -> ModelCard: ...
def bundle_roots(bundle_root: Union[str, os.PathLike[str], None] = ...) -> builtins.list[str]: ...
@overload
def load(name: str, *, pretrained: Literal[False], bundle_root: Union[str, os.PathLike[str], None] = ..., device: str = ..., offline: bool = ...,
         streaming: Literal["published", "continuous", "continuous-unchecked"] = ..., spectral_margin: Optional[float] = ...) -> ModelCard: ...
@overload
def load(name: str, *, pretrained: Literal[True] = ..., bundle_root: Union[str, os.PathLike[str], None] = ..., device: str = ..., offline: bool = ...,
         streaming: Literal["published", "continuous", "continuous-unchecked"] = ..., spectral_margin: Optional[float] = ...) -> CausalModel: ...
