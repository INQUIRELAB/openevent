import ctypes
import hashlib
import os
import subprocess
import numpy as np
from . import _native
from .opc import CT, NPT, IMIN, IMAX, FULL, STATS, ALL, up

CACHE = os.path.expanduser('~/.cache/opc_cpu')
HEAD = 'const u16 *w, i64 n, const Ent *ent, i64 nseg, int seg, i64 f0, int H, int W, i64 toff, const i64 *ST, i64 T0, i64 T1, i64 j0, i64 j1'
EV = 'if (x >= W || y >= H) return; t += toff; if (t < T0 || t >= T1) return;'
IDX = '    Idx k = {w, n, nseg, f0, seg, H, W, (Ent *)ent};\n'
_LIBS = {}


def merge(init):
    return 'max' if init == IMIN else 'min' if init == IMAX else 'add'


def private(op, n, d, e, sizes):
    st = ''.join(f', {CT[t]} *{s}_g' for s, t, _, _ in op.state)
    decl = ''.join(f'    std::vector<std::vector<{CT[t]}>> P_{s};\n' for s, t, _, _ in op.state)
    rs = ''.join(f' P_{s}.resize(nt);' for s, _, _, _ in op.state)
    loc = ''.join(f'        P_{s}[tid].assign({z}, ({CT[t]})({0 if i is None else "IMIN" if i == IMIN else "IMAX" if i == IMAX else i}));\n        {CT[t]} *{s} = P_{s}[tid].data();\n'
                  for (s, t, _, i), z in zip(op.state, sizes))
    mg = {'add': 'a += P_{s}[q][i];', 'max': 'a = max(a, P_{s}[q][i]);', 'min': 'a = min(a, P_{s}[q][i]);'}
    red = ''.join(f'''#pragma omp for schedule(static)
        for (i64 i = 0; i < {z}; ++i) {{ {CT[t]} a = {s}_g[i]; for (int q = 0; q < nt; ++q) {{ {mg[merge(ini)].format(s=s)} }} {s}_g[i] = a; }}
''' for (s, t, _, ini), z in zip(op.state, sizes))
    return f'''{d}
#pragma push_macro("ADD")
#pragma push_macro("MAX64")
#pragma push_macro("MIN64")
#undef ADD
#undef MAX64
#undef MIN64
#define ADD(a, v) ((a) += (std::remove_reference_t<decltype(a)>)(v))
#define MAX64(a, v) ((a) = max((i64)(a), (i64)(v)))
#define MIN64(a, v) ((a) = min((i64)(a), (i64)(v)))
extern "C" void c_{n}({HEAD}{st}{e}) {{
{IDX}{decl}    int nt = 0;
#pragma omp parallel
    {{
#pragma omp single
        {{ nt = omp_get_num_threads();{rs} }}
        int tid = omp_get_thread_num();
{loc}        {op.pre}
        auto f = [&](int x, int y, int p, i64 t) {{ {EV} {op.body} }};
#pragma omp for schedule(dynamic, 16)
        for (i64 j = j0; j < j1; ++j) c_decode(k, j, f);
        {op.fin}
#pragma omp barrier
{red}    }}
}}
#pragma pop_macro("ADD")
#pragma pop_macro("MAX64")
#pragma pop_macro("MIN64")
'''


def csource(op, prm, sizes=None):
    p = dict(op.params)
    p.update(prm or {})
    d = ''.join(f'#define {k} ({v})\n' for k, v in p.items())
    n, e = op.name, ''.join(f', {a}' for a, _ in op.args)
    st = ''.join(f', {CT[t]} *{s}' for s, t, _, _ in op.state)
    if op.kind == 'reduce' and op.state and sizes is not None and os.environ.get('OPC_CPU_ATOMIC') != '1':
        return private(op, n, d, e, sizes)
    if op.kind == 'reduce':
        return f'''{d}
extern "C" void c_{n}({HEAD}{st}{e}) {{
{IDX}#pragma omp parallel
    {{
        {op.pre}
        auto f = [&](int x, int y, int p, i64 t) {{ {EV} {op.body} }};
#pragma omp for schedule(dynamic, 16)
        for (i64 j = j0; j < j1; ++j) c_decode(k, j, f);
        {op.fin}
    }}
}}
'''
    if op.kind == 'map':
        return f'''{d}
extern "C" void c_{n}_c({HEAD}, const u64 *segall, u32 *segcnt{e}) {{
{IDX}#pragma omp parallel for schedule(dynamic, 16)
    for (i64 j = j0; j < j1; ++j) {{
        i64 gi = segall ? (i64)segall[j] : 0;
        u32 cnt = 0;
        auto f = [&](int x, int y, int p, i64 t) {{ {EV} i64 ix = gi++; bool keep = true; {op.body} cnt += keep; (void)ix; }};
        c_decode(k, j, f);
        segcnt[j - j0] = cnt;
    }}
}}
extern "C" void c_{n}_w({HEAD}, const u64 *segall, const u64 *segoff, u16 *ox, u16 *oy, unsigned char *op_, i64 *ot{e}) {{
{IDX}#pragma omp parallel for schedule(dynamic, 16)
    for (i64 j = j0; j < j1; ++j) {{
        i64 gi = segall ? (i64)segall[j] : 0;
        u64 g = segoff[j - j0];
        auto f = [&](int x, int y, int p, i64 t) {{ {EV} i64 ix = gi++; bool keep = true; {op.body}
            if (keep) {{ ox[g] = (u16)x; oy[g] = (u16)y; op_[g] = (unsigned char)p; ot[g] = t; ++g; }} (void)ix; }};
        c_decode(k, j, f);
    }}
}}
'''
    raise ValueError(f'cpu path has no {op.kind} kind')


def library(src):
    lib = _LIBS.get(src)
    if lib is not None:
        return lib
    os.makedirs(CACHE, exist_ok=True)
    hdr = _native.kernel_source('opc_cpu')
    h = hashlib.sha1((hdr + src).encode()).hexdigest()[:16]
    so = os.path.join(CACHE, h + '.so')
    if not os.path.exists(so):
        cpp = os.path.join(CACHE, h + '.cpp')
        open(cpp, 'w').write(hdr + src)
        subprocess.run(['g++', '-O3', '-march=native', '-fopenmp', '-std=c++17', '-shared', '-fPIC', cpp, '-o', so + '.tmp'], check=True)
        os.replace(so + '.tmp', so)
    lib = ctypes.CDLL(so)
    _LIBS[src] = lib
    return lib


def P(a):
    return ctypes.c_void_p(0 if a is None else a.ctypes.data)


I64 = ctypes.c_int64
I32 = ctypes.c_int


class CPlan:
    xp = np

    def __init__(self, words, H, W, toff=0, seg=4096):
        self.w = np.ascontiguousarray(words, np.uint16)
        self.n, self.H, self.W, self.toff, self.seg = int(self.w.size), H, W, int(toff), seg
        self.nseg = up(self.n, seg)
        self.ent = np.zeros(self.nseg * 64, np.uint8)
        f0 = np.zeros(1, np.int64)
        library('').c_index(P(self.w), I64(self.n), I32(seg), I32(H), I32(W), P(self.ent), P(f0))
        self.f0 = int(f0[0])
        self._all = None
        self._segt = None
        self.reset()

    def reset(self):
        self._st = {}

    def segt(self):
        if self._segt is None:
            e = self.ent.view(np.int64).reshape(self.nseg, 8)
            self._segt = np.where(e[:, 6] >= 0, e[:, 0] + e[:, 2] + self.toff, IMIN)
        return self._segt

    def blocks(self, win):
        if win is None or tuple(win) == FULL:
            return 0, self.nseg
        s = self.segt()
        lo = int(np.searchsorted(s, np.int64(win[0]), 'right')) - 1 if win[0] != IMIN else 0
        hi = int(np.searchsorted(s, np.int64(win[1]), 'left')) + 1 if win[1] != IMAX else self.nseg
        return max(lo, 0), min(hi, self.nseg)

    def _head(self, ST, win):
        j0, j1 = self.blocks(win)
        w = win or FULL
        return (P(self.w), I64(self.n), P(self.ent), I64(self.nseg), I32(self.seg), I64(self.f0), I32(self.H), I32(self.W),
                I64(self.toff), P(ST), I64(w[0]), I64(w[1]), I64(j0), I64(j1)), j0, j1

    def stats(self, win=None):
        key = tuple(win or FULL)
        if key not in self._st:
            S = np.array([IMAX, IMIN, 0], np.int64)
            h, _, _ = self._head(S, win)
            library(csource(STATS, None)).c_stats(*h, P(S))
            self._st[key] = S
        return self._st[key]

    def tmax(self):
        s = self.segt()
        v = int(self.stats((int(s[max(self.nseg - 2, 0)]) - 1, IMAX))[1])
        return v if v != IMIN else int(self.stats()[1])

    def reduce(self, op, prm=None, extra=(), win=None):
        Pm = dict(op.params)
        Pm.update(prm or {})
        st = [np.zeros(int(size(self.H, self.W, Pm)), NPT[t]) if init is None else np.full(int(size(self.H, self.W, Pm)), init, NPT[t])
              for s, t, size, init in op.state]
        ST = self.stats(win) if op.stats else np.zeros(3, np.int64)
        h, _, _ = self._head(ST, win)
        getattr(library(csource(op, prm, [a.size for a in st])), f'c_{op.name}')(*h, *[P(a) for a in st], *[P(a) for a in extra])
        return op.readout(self, st, ST, Pm) if op.readout else st

    def segall(self):
        if self._all is None:
            c = np.empty(self.nseg, np.uint32)
            h, _, _ = self._head(np.zeros(3, np.int64), None)
            library(csource(ALL, None)).c_all_c(*h, P(None), P(c))
            self._all = np.cumsum(c, dtype=np.uint64) - c
        return self._all

    def map(self, op, prm=None, extra=(), win=None):
        ST = self.stats(win) if op.stats else np.zeros(3, np.int64)
        sa = self.segall() if op.index else None
        h, j0, j1 = self._head(ST, win)
        lib = library(csource(op, prm))
        c = np.empty(max(j1 - j0, 1), np.uint32)
        getattr(lib, f'c_{op.name}_c')(*h, P(sa), P(c), *[P(a) for a in extra])
        off = np.cumsum(c, dtype=np.uint64) - c
        N = int(off[-1] + c[-1]) if j1 > j0 else 0
        x, y, p, t = np.empty(N, np.uint16), np.empty(N, np.uint16), np.empty(N, np.uint8), np.empty(N, np.int64)
        getattr(lib, f'c_{op.name}_w')(*h, P(sa), P(off), P(x), P(y), P(p), P(t), *[P(a) for a in extra])
        return {'x': x, 'y': y, 'p': p, 't': t}
