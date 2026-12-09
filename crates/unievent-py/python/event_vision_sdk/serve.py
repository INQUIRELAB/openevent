import math
import os
import sys
import types
from typing import NamedTuple

import numpy as np

from . import _native
from . import theory as _theory
from ._serve_runtime import (POLICIES, CallableBackend, OnnxBackend, PowerTelemetry, ServeResult, TensorRTBackend,
                             auto_q_cap, build_trt_library, measure_lut, serve)
from ._native import ServeScheduler, bit_deficit_score, events_to_tiles_and_rvt, update_kinematics, yolox_nms

__all__ = ["TileActivity", "tile_activity", "window_tile_activity", "BitDeficitScheduler", "calibrate_minimax_box",
           "serve", "ServeResult", "ServeScheduler", "PowerTelemetry", "TensorRTBackend", "OnnxBackend", "CallableBackend",
           "POLICIES", "build_trt_library", "measure_lut", "auto_q_cap", "events_to_tiles_and_rvt", "update_kinematics",
           "yolox_nms", "bit_deficit_score"]


class TileActivity(NamedTuple):
    counts: np.ndarray
    pos: np.ndarray
    neg: np.ndarray
    total: int
    words: int


def _buffer(raw):
    if isinstance(raw, (bytes, np.ndarray)):
        return raw
    return np.frombuffer(raw, dtype=np.uint8)


def tile_activity(raw_bytes, width, height, grid=8, *, mid_stream=False, threads=None):
    return TileActivity(*_native.evt3_tile_activity(_buffer(raw_bytes), int(width), int(height), int(grid), bool(mid_stream), threads))


def window_tile_activity(path, start_us, end_us, *, index_path=None, grid=8, threads=None):
    ix = None if index_path is None else os.fspath(index_path)
    return TileActivity(*_native.evt3_window_tile_activity(os.fspath(path), int(start_us), int(end_us), ix, int(grid), threads))


def calibrate_minimax_box(box_xyxy, age_s, ax, ay):
    x0, y0, x1, y1 = (float(v) for v in box_xyxy)
    w, h = x1 - x0, y1 - y0
    if w <= 0 or h <= 0:
        raise ValueError("box must have positive width and height")
    u, v = float(ax) * age_s * age_s / w, float(ay) * age_s * age_s / h
    iou, mode = _theory.minimax_iou_2d(u, v)
    sx = 1 - u if mode == "SW" else 1 + u
    sy = 1 - v if mode == "WS" else 1 + v
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    nw, nh = w * sx, h * sy
    return (cx - nw / 2, cy - nh / 2, cx + nw / 2, cy + nh / 2), iou, mode


class BitDeficitScheduler:
    """Pure-Python analytical quadratic-drift scheduler for simulation studies.

    Note: ``openevent.serve()`` uses the native Rust ``ServeScheduler``,
    which implements the deployed Bit-Deficit score and starvation guard
    described in the paper Methods.
    """

    def __init__(self, n_cameras, alpha_ms, beta_ms, target_iou=0.5, lambda_entry=0.25, grid=8, *, sensor_size=None, accel_gain=1.0, ema=0.5, budget_hz=None, burst=1.0):
        if n_cameras < 1:
            raise ValueError("n_cameras must be >= 1")
        if alpha_ms < 0 or beta_ms < 0:
            raise ValueError("alpha_ms and beta_ms must be >= 0")
        if not 0 < target_iou < 1:
            raise ValueError("target_iou must lie in (0, 1)")
        self.n = int(n_cameras)
        self.alpha_ms, self.beta_ms = float(alpha_ms), float(beta_ms)
        self.target_iou, self.lambda_entry, self.grid = float(target_iou), float(lambda_entry), int(grid)
        self.sensor_size = sensor_size
        self.accel_gain, self.ema = float(accel_gain), float(ema)
        self.budget_hz, self.burst = budget_hz, float(burst)
        self.critical_span = 1 / math.sqrt(self.target_iou) - 1
        self.last_capture_ms = np.full(self.n, -np.inf)
        self.a_hat = np.zeros(self.n)
        self.e_in = np.zeros(self.n)
        self.e_out = np.zeros(self.n)
        self.e_out_norm = np.ones(self.n)
        self.boxes = [np.zeros((0, 4)) for _ in range(self.n)]
        self._last_update_ms = np.full(self.n, np.nan)
        self._tokens = self.burst
        self._token_ms = None
        self._busy_until = -np.inf

    def batch_time_ms(self, q):
        return self.alpha_ms + q * self.beta_ms

    def _box_mask(self, boxes):
        g = self.grid
        mask = np.zeros((g, g), dtype=bool)
        if boxes is None or len(boxes) == 0:
            return mask
        b = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
        if self.sensor_size is not None:
            b = b / np.array([self.sensor_size[0], self.sensor_size[1]] * 2, dtype=np.float64)
        b = np.clip(b, 0.0, 1.0)
        for x0, y0, x1, y1 in b:
            c0, c1 = int(math.floor(x0 * g)), min(g - 1, int(math.ceil(x1 * g)) - 1)
            r0, r1 = int(math.floor(y0 * g)), min(g - 1, int(math.ceil(y1 * g)) - 1)
            if c1 >= c0 and r1 >= r0:
                mask[r0:r1 + 1, c0:c1 + 1] = True
        return mask

    def set_accel(self, camera, a_hat):
        self.a_hat[camera] = float(a_hat)

    def update(self, camera, now_ms, tile_counts, active_boxes=None):
        counts = np.asarray(tile_counts, dtype=np.float64).reshape(self.grid, self.grid)
        if active_boxes is not None:
            self.boxes[camera] = np.asarray(active_boxes, dtype=np.float64).reshape(-1, 4)
        inside = self._box_mask(self.boxes[camera])
        e_in, e_out = float(counts[inside].sum()), float(counts[~inside].sum())
        prev = self._last_update_ms[camera]
        dt = float(now_ms - prev) if np.isfinite(prev) and now_ms > prev else 1.0
        self._last_update_ms[camera] = now_ms
        density = e_in / dt / max(1, int(inside.sum()))
        self.a_hat[camera] = self.ema * self.a_hat[camera] + (1 - self.ema) * self.accel_gain * density
        self.e_in[camera], self.e_out[camera] = e_in, e_out
        self.e_out_norm[camera] = e_out / (e_in + e_out) if e_in + e_out > 0 else 0.0
        return e_in, e_out

    def ages_ms(self, now_ms):
        return now_ms - self.last_capture_ms

    def priorities(self, now_ms, q=1):
        seen = np.isfinite(self.last_capture_ms)
        tau = np.where(seen, now_ms - self.last_capture_ms, 0.0)
        s = self.a_hat * (tau + self.batch_time_ms(q)) ** 2 + self.lambda_entry * self.e_out_norm
        return np.where(seen, s, np.inf)

    def _worst(self, now_ms, q):
        s = self.priorities(now_ms, q)
        order = np.argsort(-s, kind="stable")
        chosen, rest = order[:q], order[q:]
        t = self.batch_time_ms(q)
        fresh = self.a_hat[chosen] * t * t
        stale = s[rest]
        return max(fresh.max(initial=0.0), stale.max(initial=0.0)), order[:q]

    def select_batch(self, now_ms, batch_size=None):
        if batch_size is None:
            best = min((self._worst(now_ms, q) + (q,) for q in range(1, self.n + 1)), key=lambda r: (r[0], -r[2]))
            chosen = best[1]
        else:
            q = int(batch_size)
            if not 1 <= q <= self.n:
                raise ValueError(f"batch_size must lie in [1, {self.n}]")
            chosen = self._worst(now_ms, q)[1]
        self.last_capture_ms[chosen] = now_ms
        return [int(k) for k in chosen]

    def _refill(self, now_ms):
        if self.budget_hz is None:
            self._tokens = self.burst
        elif self._token_ms is not None:
            self._tokens = min(self.burst, self._tokens + (now_ms - self._token_ms) * float(self.budget_hz) / 1000.0)
        self._token_ms = now_ms

    def should_launch(self, now_ms, tile_counts, active_boxes=None, camera=0):
        self.update(camera, now_ms, tile_counts, active_boxes)
        self._refill(now_ms)
        if now_ms < self._busy_until or self._tokens < 1:
            return False
        if self.priorities(now_ms, 1)[camera] < self.critical_span:
            return False
        self._tokens -= 1
        self._busy_until = now_ms + self.batch_time_ms(1)
        self.last_capture_ms[camera] = now_ms
        return True


class _ServeModule(types.ModuleType):
    def __call__(self, model, cameras, **kwargs):
        return serve(model, cameras, **kwargs)


sys.modules[__name__].__class__ = _ServeModule
