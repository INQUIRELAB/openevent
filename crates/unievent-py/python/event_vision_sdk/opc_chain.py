import ctypes
import hashlib
import os
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, List, Optional, Sequence, Tuple, Union

import numpy as np

HERE = Path(__file__).resolve().parent
CACHE_DIR = Path(os.environ.get("OPC_CHAIN_CACHE", str(Path.home() / ".cache" / "opc_chain")))
CORE_SO = CACHE_DIR / "libopc_chain_core.so"

CXX = os.environ.get("OPC_CXX", "g++")
CXXFLAGS = [
    "-O3",
    "-march=native",
    "-ffp-contract=off",
    "-fno-math-errno",
    "-std=c++17",
    "-shared",
    "-fPIC",
    "-pthread",
]

_CORE_LIB: Optional[ctypes.CDLL] = None
_HDR_DIGEST: Optional[str] = None
_COMPILED: dict = {}


class _ChSlabBuf:
    __slots__ = ("_lib", "_h", "__array_interface__")

    def __init__(self, lib: ctypes.CDLL, ptr: int, handle: int, shape: Tuple[int, ...], typestr: str):
        self._lib = lib
        self._h = handle
        self.__array_interface__ = {
            "data": (ptr, False),
            "shape": shape,
            "typestr": typestr,
            "version": 3,
        }

    def __del__(self):
        h = self._h
        if h:
            self._h = None
            self._lib.ch_slab_release(ctypes.c_void_p(h))


class _ChFreshBuf:
    __slots__ = ("_lib", "_p", "__array_interface__")

    def __init__(self, lib: ctypes.CDLL, ptr: int, shape: Tuple[int, ...], typestr: str):
        self._lib = lib
        self._p = ptr
        self.__array_interface__ = {
            "data": (ptr, False),
            "shape": shape,
            "typestr": typestr,
            "version": 3,
        }

    def __del__(self):
        p = self._p
        if p:
            self._p = 0
            self._lib.ch_fresh_free(ctypes.c_void_p(p))


def _headers_digest() -> str:
    global _HDR_DIGEST
    if _HDR_DIGEST is None:
        h = hashlib.sha1()
        for fn in ("opc_chain_rt.hpp", "opc_chain_core.cpp", "opc_chain_kernels.hpp", "opc_chain_exec.hpp"):
            h.update((HERE / fn).read_bytes())
        _HDR_DIGEST = h.hexdigest()[:12]
    return _HDR_DIGEST


def load_core() -> ctypes.CDLL:
    global _CORE_LIB
    if _CORE_LIB is not None:
        return _CORE_LIB
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    sig_file = CACHE_DIR / "core.sig"
    sig = _headers_digest()
    if not CORE_SO.exists() or not sig_file.exists() or sig_file.read_text().strip() != sig:
        tmp = CORE_SO.with_suffix(".so.tmp")
        cmd = [CXX, *CXXFLAGS, f"-I{HERE}", str(HERE / "opc_chain_core.cpp"), "-o", str(tmp)]
        subprocess.run(cmd, check=True)
        os.replace(tmp, CORE_SO)
        sig_file.write_text(sig)
    lib = ctypes.CDLL(str(CORE_SO), mode=ctypes.RTLD_GLOBAL)
    lib.ch_core_init.argtypes = [ctypes.c_int]
    lib.ch_slab_acquire.argtypes = [ctypes.c_size_t, ctypes.POINTER(ctypes.c_void_p)]
    lib.ch_slab_acquire.restype = ctypes.c_void_p
    lib.ch_slab_release.argtypes = [ctypes.c_void_p]
    lib.ch_slab_set_fresh.argtypes = [ctypes.c_int]
    lib.ch_fresh_alloc.argtypes = [ctypes.c_size_t]
    lib.ch_fresh_alloc.restype = ctypes.c_void_p
    lib.ch_fresh_free.argtypes = [ctypes.c_void_p]
    _CORE_LIB = lib
    return lib


def _alloc_fresh(lib: ctypes.CDLL, shape: Tuple[int, ...], dtype: Any) -> np.ndarray:
    dt = np.dtype(dtype)
    nbytes = int(np.prod(shape)) * dt.itemsize
    ptr = lib.ch_fresh_alloc(nbytes)
    return np.asarray(_ChFreshBuf(lib, int(ptr), shape, dt.str))


def _alloc_slab(lib: ctypes.CDLL, shape: Tuple[int, ...], dtype: Any, fresh: bool) -> np.ndarray:
    if fresh:
        return _alloc_fresh(lib, shape, dtype)
    dt = np.dtype(dtype)
    nbytes = int(np.prod(shape)) * dt.itemsize
    handle = ctypes.c_void_p()
    ptr = lib.ch_slab_acquire(nbytes, ctypes.byref(handle))
    return np.asarray(_ChSlabBuf(lib, int(ptr), int(handle.value), shape, dt.str))


def _compile_unit(tag: str, src: str) -> ctypes.CDLL:
    load_core()
    h = hashlib.sha1((_headers_digest() + "\n" + src).encode()).hexdigest()[:16]
    key = f"{tag}_{h}"
    if key in _COMPILED:
        return _COMPILED[key]
    so = CACHE_DIR / f"ch_{key}.so"
    if not so.exists():
        cpp = CACHE_DIR / f"ch_{key}.cpp"
        cpp.write_text(src)
        tmp = so.with_suffix(".so.tmp")
        cmd = [CXX, *CXXFLAGS, f"-I{HERE}", str(cpp), str(CORE_SO), f"-Wl,-rpath,{CACHE_DIR}", "-o", str(tmp)]
        subprocess.run(cmd, check=True)
        os.replace(tmp, so)
    lib = ctypes.CDLL(str(so))
    _COMPILED[key] = lib
    return lib


@dataclass(frozen=True)
class Stage:
    kind: str
    params: Tuple[Tuple[str, Any], ...] = ()


@dataclass(frozen=True)
class Sink:
    kind: str
    params: Tuple[Tuple[str, Any], ...] = ()


def crop(x0: int, y0: int, w: int, h: int) -> Stage:
    return Stage("crop", (("x0", int(x0)), ("y0", int(y0)), ("w", int(w)), ("h", int(h))))


def filter_polarity(pol: int) -> Stage:
    return Stage("filter_polarity", (("pol", int(bool(pol))),))


def invert_polarity() -> Stage:
    return Stage("invert_polarity")


def flip_x() -> Stage:
    return Stage("flip_x")


def flip_y() -> Stage:
    return Stage("flip_y")


def refractory_filter(dt: int, refresh: str = "kept") -> Stage:
    return Stage("refractory_filter", (("dt", int(dt)), ("refresh", str(refresh))))


def background_activity_filter(dt: int, neighbourhood: str = "block") -> Stage:
    return Stage("background_activity_filter", (("dt", int(dt)), ("neighbourhood", str(neighbourhood))))


def decimate(k: int) -> Stage:
    if int(k) < 1:
        raise ValueError("decimate k must be >= 1")
    return Stage("decimate", (("k", int(k)),))


def translate(dx: int, dy: int) -> Stage:
    return Stage("translate", (("dx", int(dx)), ("dy", int(dy))))


def transpose() -> Stage:
    return Stage("transpose")


def rotate90(k: int = 1) -> Stage:
    return Stage("rotate90", (("k", int(k) & 3),))


def time_shift(delta_us: int) -> Stage:
    return Stage("time_shift", (("delta_us", int(delta_us)),))


def tsurf(tau_ms: float = 50.0) -> Sink:
    return Sink("tsurf", (("tau_ms", float(tau_ms)),))


def voxel(bins: int = 5, window_ms: Optional[float] = None) -> Sink:
    return Sink("voxel", (("bins", int(bins)), ("window_ms", None if window_ms is None else float(window_ms))))


def count() -> Sink:
    return Sink("count")


def atsurf(tau_ms: float = 50.0) -> Sink:
    return Sink("atsurf", (("tau_ms", float(tau_ms)),))


def mcts(windows_ms: Sequence[float] = (10.0, 50.0)) -> Sink:
    ws = tuple(float(v) for v in windows_ms)
    if not ws:
        raise ValueError("mcts requires at least one window")
    return Sink("mcts", (("windows_ms", ws),))


def _analyze_chain(stages: Sequence[Stage], sink: Sink, W: int, H: int) -> dict:
    x0, y0, x1, y1 = 0, 0, int(W), int(H)
    cur_w, cur_h = int(W), int(H)
    pol_mask = 3
    denoise = 0
    denoise_dt = 0
    post_flip_x = 0
    post_flip_y = 0
    post_inv_pol = 0
    seen_denoise = False
    general = False
    gen_ops: List[Tuple[int, int, int, int, int]] = []

    for st in stages:
        p = dict(st.params)
        if st.kind == "crop":
            cx0, cy0, cw, ch = p["x0"], p["y0"], p["w"], p["h"]
            gen_ops.append((0, cx0, cy0, cw, ch))
            if seen_denoise or post_flip_x or post_flip_y:
                general = True
            else:
                x0 += cx0
                y0 += cy0
                x1 = min(x1, x0 + cw)
                y1 = min(y1, y0 + ch)
            cur_w, cur_h = cw, ch
        elif st.kind == "filter_polarity":
            want = p["pol"]
            gen_ops.append((1, want, 0, 0, 0))
            if seen_denoise:
                general = True
            else:
                w0 = want ^ post_inv_pol
                pol_mask &= (2 if w0 else 1)
        elif st.kind == "invert_polarity":
            gen_ops.append((2, 0, 0, 0, 0))
            post_inv_pol ^= 1
        elif st.kind == "flip_x":
            gen_ops.append((3, 0, 0, 0, 0))
            post_flip_x ^= 1
        elif st.kind == "flip_y":
            gen_ops.append((4, 0, 0, 0, 0))
            post_flip_y ^= 1
        elif st.kind == "refractory_filter":
            rk = 5 if p["refresh"] == "kept" else 6
            gen_ops.append((rk, p["dt"], 0, 0, 0))
            if seen_denoise:
                general = True
            else:
                seen_denoise = True
                denoise = 1 if p["refresh"] == "kept" else 2
                denoise_dt = p["dt"]
        elif st.kind == "background_activity_filter":
            gen_ops.append((7, p["dt"], 0, 0, 0))
            if seen_denoise:
                general = True
            else:
                seen_denoise = True
                denoise = 3
                denoise_dt = p["dt"]
        elif st.kind == "decimate":
            k = p["k"]
            gen_ops.append((8, k, 0, 0, 0))
            if k > 1:
                general = True
        elif st.kind == "translate":
            gen_ops.append((9, p["dx"], p["dy"], 0, 0))
            if p["dx"] != 0 or p["dy"] != 0:
                general = True
        elif st.kind == "transpose":
            gen_ops.append((10, 0, 0, 0, 0))
            cur_w, cur_h = cur_h, cur_w
            general = True
        elif st.kind == "rotate90":
            rk = p["k"] & 3
            gen_ops.append((11, rk, 0, 0, 0))
            if rk in (1, 3):
                cur_w, cur_h = cur_h, cur_w
            if rk != 0:
                general = True
        elif st.kind == "time_shift":
            gen_ops.append((12, p["delta_us"], 0, 0, 0))
            if p["delta_us"] != 0:
                general = True
        else:
            raise ValueError(f"unsupported stage {st.kind}")

    sp = dict(sink.params)
    mcts_ws: Tuple[float, ...] = ()
    if sink.kind == "tsurf":
        sink_id = 0
        bins = 2
        tau_ms = float(sp.get("tau_ms", 50.0))
        win_ms = 0.0
        out_shape = (2, cur_h, cur_w)
    elif sink.kind == "voxel":
        sink_id = 1
        bins = int(sp.get("bins", 5))
        tau_ms = 50.0
        win_ms = float(sp["window_ms"]) if sp.get("window_ms") is not None else 30.0
        out_shape = (bins, cur_h, cur_w)
    elif sink.kind == "count":
        sink_id = 2
        bins = 2
        tau_ms = 50.0
        win_ms = 0.0
        out_shape = (2, cur_h, cur_w)
        general = True
    elif sink.kind == "atsurf":
        sink_id = 3
        bins = 1
        tau_ms = float(sp.get("tau_ms", 50.0))
        win_ms = 0.0
        out_shape = (cur_h, cur_w)
        general = True
    elif sink.kind == "mcts":
        sink_id = 4
        mcts_ws = tuple(sp["windows_ms"])
        bins = 2 * len(mcts_ws)
        tau_ms = mcts_ws[0]
        win_ms = 0.0
        out_shape = (2 * len(mcts_ws), cur_h, cur_w)
        general = True
    else:
        raise ValueError(f"unsupported sink {sink.kind}")

    return dict(
        W=int(W), H=int(H),
        X0=x0, Y0=y0, X1=x1, Y1=y1,
        MID_W=cur_w, MID_H=cur_h,
        OUT_W=cur_w, OUT_H=cur_h,
        OUT_SHAPE=out_shape,
        POL_MASK=pol_mask,
        DENOISE=denoise,
        DENOISE_DT=denoise_dt,
        POST_FLIP_X=post_flip_x,
        POST_FLIP_Y=post_flip_y,
        POST_INV_POL=post_inv_pol,
        SINK=sink_id,
        BINS=bins,
        TAU_MS=tau_ms,
        WIN_MS=win_ms,
        MCTS_WS=mcts_ws,
        VEC_CONTIG=1,
        GENERAL=general,
        GEN_OPS=tuple(gen_ops),
    )


def _emit_cpp(cfg: dict) -> str:
    if cfg["GENERAL"]:
        ops_init = ", ".join(f"{{{k}, {a}LL, {b}LL, {c}LL, {d}LL}}" for k, a, b, c, d in cfg["GEN_OPS"])
        if not ops_init:
            ops_init = "{-1, 0, 0, 0, 0}"
        mcts_init = ", ".join(repr(float(v)) for v in cfg["MCTS_WS"]) if cfg["MCTS_WS"] else "50.0"
        return f'''#include "opc_chain_exec.hpp"
static const GenOp kOps[] = {{ {ops_init} }};
static const double kMcts[] = {{ {mcts_init} }};
extern "C" {{
int ch_whole(const char *path, double tau_ms, double win_ms, int nt, int reuse, float *out) {{
    (void)nt;
    return ch_gen_run_whole(path, {cfg["W"]}, {cfg["H"]}, {len(cfg["GEN_OPS"])}, kOps,
                            {cfg["SINK"]}, {cfg["OUT_W"]}, {cfg["OUT_H"]}, {cfg["BINS"]},
                            {len(cfg["MCTS_WS"])}, kMcts, tau_ms, win_ms, reuse, out);
}}
}}
'''
    return f'''#include "opc_chain_exec.hpp"
struct Spec {{
    static constexpr int W = {cfg["W"]};
    static constexpr int H = {cfg["H"]};
    static constexpr int X0 = {cfg["X0"]};
    static constexpr int Y0 = {cfg["Y0"]};
    static constexpr int X1 = {cfg["X1"]};
    static constexpr int Y1 = {cfg["Y1"]};
    static constexpr int MID_W = {cfg["MID_W"]};
    static constexpr int MID_H = {cfg["MID_H"]};
    static constexpr int OUT_W = {cfg["OUT_W"]};
    static constexpr int OUT_H = {cfg["OUT_H"]};
    static constexpr int POL_MASK = {cfg["POL_MASK"]};
    static constexpr int DENOISE = {cfg["DENOISE"]};
    static constexpr i64 DENOISE_DT = {cfg["DENOISE_DT"]};
    static constexpr int POST_FLIP_X = {cfg["POST_FLIP_X"]};
    static constexpr int POST_FLIP_Y = {cfg["POST_FLIP_Y"]};
    static constexpr int POST_INV_POL = {cfg["POST_INV_POL"]};
    static constexpr int SINK = {cfg["SINK"]};
    static constexpr int BINS = {cfg["BINS"]};
    static constexpr int VEC_CONTIG = {cfg["VEC_CONTIG"]};
}};
using Eng = FusedPipelineEngine<Spec>;
extern "C" {{
void *ch_s1_open(const char *path, i64 dt_us, double tau_ms, double win_ms, int reuse) {{
    return Eng::stream1t_open(path, dt_us, tau_ms, win_ms, reuse);
}}
i64 ch_s1_next(void *h, void **out_ptr) {{
    float *p = (float *)(*out_ptr);
    i64 r = Eng::stream1t_next((Eng::WinStream1T *)h, &p);
    *out_ptr = (void *)p;
    return r;
}}
void ch_s1_close(void *h) {{ Eng::stream1t_close((Eng::WinStream1T *)h); }}
void *ch_mt_open(const char *path, i64 dt_us, double tau_ms, double win_ms, int nt, int reuse) {{
    return Eng::batchmt_open(path, dt_us, tau_ms, win_ms, nt, reuse);
}}
i64 ch_mt_nslices(void *h) {{ return ((Eng::WinBatchMT *)h)->n_slices; }}
int ch_mt_wave(void *h, void **outs) {{
    return Eng::batchmt_next_wave((Eng::WinBatchMT *)h, (float **)outs);
}}
void ch_mt_close(void *h) {{ Eng::batchmt_close((Eng::WinBatchMT *)h); }}
int ch_whole(const char *path, double tau_ms, double win_ms, int nt, int reuse, float *out) {{
    return Eng::run_whole_file(path, tau_ms, win_ms, nt, reuse, out);
}}
}}
'''


class CompiledChain:
    def __init__(self, cfg: dict, lib: ctypes.CDLL):
        self.cfg = cfg
        self._core = load_core()
        self._lib = lib
        self.out_shape = tuple(cfg["OUT_SHAPE"])
        self.out_elems = int(np.prod(self.out_shape))
        self._general = bool(cfg["GENERAL"])

        lib.ch_whole.argtypes = [ctypes.c_char_p, ctypes.c_double, ctypes.c_double, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
        lib.ch_whole.restype = ctypes.c_int

        if not self._general:
            lib.ch_s1_open.argtypes = [ctypes.c_char_p, ctypes.c_int64, ctypes.c_double, ctypes.c_double, ctypes.c_int]
            lib.ch_s1_open.restype = ctypes.c_void_p
            lib.ch_s1_next.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]
            lib.ch_s1_next.restype = ctypes.c_int64
            lib.ch_s1_close.argtypes = [ctypes.c_void_p]

            lib.ch_mt_open.argtypes = [ctypes.c_char_p, ctypes.c_int64, ctypes.c_double, ctypes.c_double, ctypes.c_int, ctypes.c_int]
            lib.ch_mt_open.restype = ctypes.c_void_p
            lib.ch_mt_nslices.argtypes = [ctypes.c_void_p]
            lib.ch_mt_nslices.restype = ctypes.c_int64
            lib.ch_mt_wave.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]
            lib.ch_mt_wave.restype = ctypes.c_int
            lib.ch_mt_close.argtypes = [ctypes.c_void_p]

    def run_whole(self, path: Union[str, Path], threads: int = 1, reuse: bool = True, window_ms: Optional[float] = None) -> np.ndarray:
        win_ms = self.cfg["WIN_MS"] if window_ms is None else float(window_ms)
        out = _alloc_slab(self._core, self.out_shape, np.float32, fresh=not reuse)
        rc = self._lib.ch_whole(
            str(path).encode(),
            self.cfg["TAU_MS"],
            win_ms,
            int(threads),
            1 if reuse else 0,
            ctypes.c_void_p(out.ctypes.data),
        )
        if rc != 0:
            raise RuntimeError(f"ch_whole failed ({rc}) on {path}")
        return out

    def iter_windows(self, path: Union[str, Path], dt_ms: float = 50.0, threads: int = 1, reuse: bool = True, window_ms: Optional[float] = None) -> Iterator[np.ndarray]:
        if self._general:
            raise ValueError("iter_windows supports fused fast-path stages and sinks only; use run() for general chains")
        dt_us = int(round(float(dt_ms) * 1000.0))
        win_ms = float(dt_ms) if window_ms is None else float(window_ms)
        shape = self.out_shape
        elems = self.out_elems
        if int(threads) <= 1:
            h = self._lib.ch_s1_open(str(path).encode(), dt_us, self.cfg["TAU_MS"], win_ms, 1 if reuse else 0)
            if not h:
                raise RuntimeError(f"ch_s1_open failed on {path}")
            try:
                p = ctypes.c_void_p(0)
                if reuse:
                    while True:
                        p.value = 0
                        idx = self._lib.ch_s1_next(h, ctypes.byref(p))
                        if idx < 0:
                            break
                        yield np.ctypeslib.as_array((ctypes.c_float * elems).from_address(p.value)).reshape(shape)
                else:
                    while True:
                        out = _alloc_fresh(self._core, shape, np.float32)
                        p.value = int(out.ctypes.data)
                        idx = self._lib.ch_s1_next(h, ctypes.byref(p))
                        if idx < 0:
                            break
                        yield out
            finally:
                self._lib.ch_s1_close(h)
        else:
            nt = min(16, int(threads))
            h = self._lib.ch_mt_open(str(path).encode(), dt_us, self.cfg["TAU_MS"], win_ms, nt, 1 if reuse else 0)
            if not h:
                raise RuntimeError(f"ch_mt_open failed on {path}")
            try:
                ptrs = (ctypes.c_void_p * 16)()
                if reuse:
                    while True:
                        cnt = self._lib.ch_mt_wave(h, ptrs)
                        if cnt <= 0:
                            break
                        for k in range(cnt):
                            yield np.ctypeslib.as_array((ctypes.c_float * elems).from_address(ptrs[k])).reshape(shape)
                else:
                    rem = int(self._lib.ch_mt_nslices(h))
                    while rem > 0:
                        want = nt if rem > nt else rem
                        outs = [_alloc_fresh(self._core, shape, np.float32) for _ in range(want)]
                        for k in range(want):
                            ptrs[k] = int(outs[k].ctypes.data)
                        cnt = self._lib.ch_mt_wave(h, ptrs)
                        if cnt <= 0:
                            break
                        rem -= cnt
                        for k in range(cnt):
                            arr = outs[k]
                            outs[k] = None
                            yield arr
            finally:
                self._lib.ch_mt_close(h)


class Pipeline:
    def __init__(self, stages: Sequence[Stage], sink: Sink, width: int = 1280, height: int = 720):
        self.stages = tuple(stages)
        self.sink = sink
        self.width = int(width)
        self.height = int(height)

    def compile(self) -> CompiledChain:
        cfg = _analyze_chain(self.stages, self.sink, self.width, self.height)
        src = _emit_cpp(cfg)
        tag = f"g_s{cfg['SINK']}" if cfg["GENERAL"] else f"s{cfg['SINK']}_d{cfg['DENOISE']}_p{cfg['POL_MASK']}_fx{cfg['POST_FLIP_X']}"
        lib = _compile_unit(tag, src)
        return CompiledChain(cfg, lib)


def compile_chain(stages: Sequence[Stage], sink: Sink, width: int = 1280, height: int = 720) -> CompiledChain:
    return Pipeline(stages, sink, width=width, height=height).compile()
