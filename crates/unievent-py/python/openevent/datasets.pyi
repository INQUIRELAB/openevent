import builtins
import os
from dataclasses import dataclass
from typing import Any, Iterator, Optional, Union

import numpy as np

from event_vision_sdk import Recording

__all__ = ["AuditReport", "CaptureKey", "ClipRef", "HubDatasetView", "SealedSplitError", "SplitManifest", "audit", "list", "load", "manifest", "parse"]

_Path = Union[str, os.PathLike[str]]


class SealedSplitError(PermissionError): ...


@dataclass(frozen=True)
class CaptureKey:
    dataset: str
    capture_id: str
    clip_id: str
    role: str
    group: str = ...


@dataclass(frozen=True)
class SplitManifest:
    schema_version: int
    dataset: str
    release: str
    split: str
    parent_split: Optional[str]
    sealed: bool
    scope: str
    entries: tuple[Any, ...]
    provenance: str = ...
    upstream: tuple[dict[str, Any], ...] = ...
    @property
    def capture_sha256(self) -> str: ...
    @property
    def captures(self) -> tuple[str, ...]: ...
    @property
    def clips(self) -> tuple[str, ...]: ...
    def to_dict(self) -> dict[str, Any]: ...


@dataclass(frozen=True)
class AuditReport:
    target: str
    dataset: Optional[str]
    split: Optional[str]
    integrity: dict[str, Any]
    inventory: dict[str, Any]
    leakage: dict[str, Any]
    probes: dict[str, Any]
    coverage: dict[str, Any]
    issues: tuple[dict[str, str], ...]
    @property
    def ok(self) -> bool: ...
    @property
    def errors(self) -> tuple[dict[str, str], ...]: ...
    def to_dict(self) -> dict[str, Any]: ...


@dataclass(frozen=True)
class ClipRef:
    dataset: str
    capture_id: str
    clip_id: str
    split: str
    event_ref: Optional[str]
    label_ref: Optional[str] = ...


class HubDatasetView:
    dataset: str
    split_name: str
    root: Optional[str]
    clips: tuple[ClipRef, ...]
    sealed: bool
    manifest: Optional[SplitManifest]
    audit_report: Optional[AuditReport]
    def __len__(self) -> int: ...
    @property
    def captures(self) -> tuple[str, ...]: ...
    def __getitem__(self, i: int) -> ClipRef: ...
    def __iter__(self) -> Iterator[ClipRef]: ...
    def open(self, i: int) -> Recording: ...
    def labels(self, i: int) -> Optional[np.ndarray]: ...


def list() -> builtins.list[str]: ...
def manifest(name: str, split: Optional[str] = ...) -> SplitManifest: ...
def parse(dataset: str, path: str) -> Optional[CaptureKey]: ...
def load(name: str, split: str = ..., *, root: Optional[_Path] = ..., audit: bool = ..., strict: bool = ..., download: bool = ...,
         allow_sealed_test: bool = ...) -> HubDatasetView: ...
def audit(target: _Path, *, dataset: Optional[str] = ..., split: Optional[str] = ..., labels: Optional[_Path] = ..., strict: bool = ...,
          full: bool = ..., allow_sealed_test: bool = ..., window_us: int = ...) -> AuditReport: ...
