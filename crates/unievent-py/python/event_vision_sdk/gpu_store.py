import warnings
warnings.filterwarnings("ignore", message="ExternalStream is deprecated")
import os, struct, threading, queue
import numpy as np
import torch

S = 1000
G = 64
TB = 10
MAGIC = b"OEB1"
HDR = 128
KEYB = 20


def _bits(v):
    b = torch.zeros_like(v)
    for k in range(KEYB + 1):
        b += (v >> k) > 0
    return b


def _encode_range(key, off, p, k, ka, kb):
    dev = key.device
    m = kb - ka
    sp = p * m + (k - ka)
    comp = (sp << 30) | (key << 10) | off
    comp = torch.sort(comp).values
    sp = comp >> 30
    key = (comp >> 10) & ((1 << KEYB) - 1)
    off = comp & 1023
    del comp
    n = key.numel()
    nsub = 2 * m
    cnt = torch.bincount(sp, minlength=nsub)
    start = torch.cumsum(cnt, 0) - cnt
    pos = torch.arange(n, device=dev) - start[sp]
    ngs = (cnt + G - 1) // G
    g0 = torch.cumsum(ngs, 0) - ngs
    gid = g0[sp] + pos // G
    slot = pos % G
    del pos, start
    NG = int(ngs.sum())
    gcnt = torch.bincount(gid, minlength=NG)
    first = slot == 0
    gbase = torch.zeros(NG, dtype=torch.int64, device=dev)
    gbase[gid[first]] = key[first]
    delta = key - torch.roll(key, 1)
    delta[first] = 0
    wd = torch.zeros(NG, dtype=torch.int64, device=dev).scatter_reduce_(0, gid, _bits(delta), "amax")
    dwords = (gcnt * wd + 31) // 32
    twords = (gcnt * TB + 31) // 32
    gsize = dwords + twords
    goff = torch.cumsum(gsize, 0) - gsize
    NW = int(gsize.sum())
    words = torch.zeros(NW + 2, dtype=torch.int64, device=dev)
    we = wd[gid]
    bp = slot * we
    wi = goff[gid] + (bp >> 5)
    v = delta << (bp & 31)
    words.index_add_(0, wi, v & 0xFFFFFFFF)
    words.index_add_(0, wi + 1, v >> 32)
    bp = slot * TB
    wi = goff[gid] + dwords[gid] + (bp >> 5)
    v = off << (bp & 31)
    words.index_add_(0, wi, v & 0xFFFFFFFF)
    words.index_add_(0, wi + 1, v >> 32)
    gkey = gbase | (wd << KEYB)
    return cnt, gkey, goff, words[:NW], int(ngs[:m].sum())


def encode(x, y, p, t, Wf, Hf, dev, chunk=60_000_000):
    t = np.asarray(t).astype(np.int64, copy=False)
    n = t.size
    assert n > 0
    assert bool((t[1:] >= t[:-1]).all()), "timestamps decrease"
    x, y, p = np.asarray(x), np.asarray(y), np.asarray(p)
    assert int(x.max()) < Wf and int(y.max()) < Hf and Wf * Hf <= (1 << KEYB)
    assert int(p.max()) <= 1 and int(p.min()) >= 0
    ks = t // S
    K = int(ks[-1]) + 1
    cuts = [0]
    while cuts[-1] < n:
        a = cuts[-1]
        if n - a <= chunk:
            cuts.append(n)
            break
        kc = int(ks[a + chunk])
        b = int(np.searchsorted(ks, kc))
        if b <= a:
            b = int(np.searchsorted(ks, kc, side="right"))
        cuts.append(b)
    tmin = np.full(K, 0xFFFF, dtype=np.int64)
    tmax = np.zeros(K, dtype=np.int64)
    cnts, gkeys, goffs, wordss = [[], []], [[], []], [[], []], []
    wbase = 0
    for a, b in zip(cuts[:-1], cuts[1:]):
        ka = 0 if a == 0 else int(ks[a])
        kb = int(ks[b]) if b < n else K
        tg = torch.from_numpy(t[a:b]).to(dev)
        kg = tg // S
        og = tg - kg * S
        xg = torch.from_numpy(x[a:b].astype(np.int64)).to(dev)
        yg = torch.from_numpy(y[a:b].astype(np.int64)).to(dev)
        pg = torch.from_numpy(p[a:b].astype(np.int64)).to(dev)
        r = kg - ka
        tmin[ka:kb] = torch.full((kb - ka,), 0xFFFF, dtype=torch.int64, device=dev).scatter_reduce_(0, r, og, "amin").cpu().numpy()
        tmax[ka:kb] = torch.zeros(kb - ka, dtype=torch.int64, device=dev).scatter_reduce_(0, r, og, "amax").cpu().numpy()
        c, gk, go, w, ng0 = _encode_range(xg + yg * Wf, og, pg, kg, ka, kb)
        del tg, kg, og, xg, yg, pg, r
        c, gk, go = c.cpu().numpy(), gk.cpu().numpy(), go.cpu().numpy() + wbase
        cnts[0].append(c[:kb - ka])
        cnts[1].append(c[kb - ka:])
        gkeys[0].append(gk[:ng0])
        gkeys[1].append(gk[ng0:])
        goffs[0].append(go[:ng0])
        goffs[1].append(go[ng0:])
        wordss.append(w.cpu().numpy())
        wbase += w.numel()
        del c, gk, go, w
        torch.cuda.empty_cache() if dev.type == "cuda" else None
    cnt = np.concatenate(cnts[0] + cnts[1])
    assert cnt.size == 2 * K and int(cnt.sum()) == n
    words = np.concatenate(wordss + [np.zeros(2, dtype=np.int64)])
    assert wbase < (1 << 32)
    empty = (cnt[:K] + cnt[K:]) == 0
    tmm = np.where(empty, 0, tmin | (tmax << 16))
    gkey = np.concatenate(gkeys[0] + gkeys[1])
    meta = dict(Wf=Wf, Hf=Hf, K=K, NG=gkey.size, NW=words.size, n=n, tlast=int(t[-1]))
    return meta, [a.astype(np.uint32) for a in (cnt, tmm, gkey, np.concatenate(goffs[0] + goffs[1]), words)]


def write(path, meta, arrs):
    h = MAGIC + struct.pack("<8q", 1, meta["Wf"], meta["Hf"], meta["K"], meta["NG"], meta["NW"], meta["n"], meta["tlast"])
    h = h + b"\0" * (HDR - len(h))
    tmp = path + ".tmp%d" % os.getpid()
    with open(tmp, "wb") as f:
        f.write(h)
        for a in arrs:
            f.write(np.ascontiguousarray(a, dtype=np.uint32).tobytes())
    os.replace(tmp, path)


def header(buf):
    b = bytes(buf[:HDR])
    assert b[:4] == MAGIC
    v, Wf, Hf, K, NG, NW, n = struct.unpack("<7q", b[4:60])
    (tlast,) = struct.unpack("<q", b[60:68])
    return dict(Wf=Wf, Hf=Hf, K=K, NG=NG, NW=NW, n=n, tlast=tlast)


def read_header(path):
    with open(path, "rb") as f:
        m = header(f.read(HDR))
    m["bytes"] = os.path.getsize(path)
    return m


def views(dbuf, meta):
    u = dbuf[HDR:].view(torch.int32)
    K, NG, NW = meta["K"], meta["NG"], meta["NW"]
    o = 0
    out = []
    for m in (2 * K, K, NG, NG, NW):
        out.append(u[o:o + m])
        o += m
    return out


def decode(dbuf, meta, ka=0, kb=None):
    cnt, tmm, gkey, goff, words = views(dbuf, meta)
    dev = dbuf.device
    K = meta["K"]
    kb = K if kb is None else min(kb, K)
    cnt = cnt.to(torch.int64)
    ngs = (cnt + G - 1) // G
    g0 = torch.cumsum(ngs, 0) - ngs
    sps = torch.cat([torch.arange(ka, kb, device=dev), torch.arange(K + ka, K + kb, device=dev)])
    cr = cnt[sps]
    n = int(cr.sum())
    sp = torch.repeat_interleave(sps, cr)
    cst = torch.cumsum(cr, 0) - cr
    ar = torch.arange(n, device=dev)
    pos = ar - torch.repeat_interleave(cst, cr)
    gid = g0[sp] + pos // G
    slot = pos % G
    gc = torch.clamp(cnt[sp] - (pos - slot), max=G)
    gk = gkey.to(torch.int64) & 0xFFFFFFFF
    w64 = words.to(torch.int64) & 0xFFFFFFFF
    go = goff.to(torch.int64) & 0xFFFFFFFF

    def gb(sw, bp, w):
        i = sw + (bp >> 5)
        v = w64[i] | (w64[i + 1] << 32)
        return (v >> (bp & 31)) & ((torch.ones_like(w) << w) - 1)

    we = gk[gid] >> KEYB
    d = gb(go[gid], slot * we, we)
    cs = torch.cumsum(d, 0)
    keys = (gk[gid] & ((1 << KEYB) - 1)) + cs - cs[ar - slot]
    off = gb(go[gid] + (gc * we + 31) // 32, slot * TB, torch.full_like(slot, TB))
    t = (sp % K) * S + off
    Wf = meta["Wf"]
    return keys % Wf, keys // Wf, sp // K, t


_SRC = r"""
__device__ __forceinline__ unsigned gb(const unsigned* __restrict__ w, unsigned bp, unsigned n) {
  unsigned i = bp >> 5, s = bp & 31;
  unsigned long long v = ((unsigned long long)__ldg(w + i + 1) << 32) | __ldg(w + i);
  return (unsigned)(v >> s) & ((1u << n) - 1u);
}
extern "C" __global__ void k_win(const unsigned* __restrict__ cnt, const unsigned* __restrict__ tmm, int K, int nw, int M, int Sl, int* __restrict__ wlo, int* __restrict__ whi) {
  int j = blockIdx.x * blockDim.x + threadIdx.x;
  if (j >= nw) return;
  int lo = 0x7fffffff, hi = -1;
  int kb = j * M - 1;
  if (kb >= 0 && kb < K && (cnt[kb] + cnt[K + kb]) > 0 && (int)(tmm[kb] >> 16) == Sl - 1) { lo = kb * Sl + Sl - 1; hi = lo; }
  for (int k = j * M; k < j * M + M && k < K; k++) {
    if (cnt[k] + cnt[K + k] == 0) continue;
    unsigned m = tmm[k];
    lo = min(lo, k * Sl + (int)(m & 0xFFFF));
    hi = max(hi, k * Sl + (int)(m >> 16));
  }
  wlo[j] = lo; whi[j] = hi;
}
extern "C" __global__ void __launch_bounds__(512) k_fill(const unsigned* __restrict__ words, const unsigned* __restrict__ gkey, const unsigned* __restrict__ goff,
    const unsigned* __restrict__ cnt, const int* __restrict__ g0, const int* __restrict__ wlo, const int* __restrict__ whi,
    int K, int Sl, int j0, int Wf, int dsh, int HO, int WO, int R, int nband, unsigned char* __restrict__ out) {
  extern __shared__ unsigned sm[];
  __shared__ int sg[33];
  int bid = blockIdx.x;
  int band = bid % nband; bid /= nband;
  int p = bid & 1; bid >>= 1;
  int b = bid % 10; int wl = bid / 10;
  int j = j0 + wl;
  int r0 = band * R; int rows = min(R, HO - r0);
  int ncell = rows * WO; int nwd = (ncell + 1) >> 1;
  for (int i = threadIdx.x; i < nwd; i += blockDim.x) sm[i] = 0;
  int lo = wlo[j], hi = whi[j];
  __syncthreads();
  if (hi >= 0) {
    int span = max(hi - lo, 1);
    int ta = lo + (b * span + 9) / 10;
    int tb = (b == 9) ? hi : min(hi, lo + ((b + 1) * span + 9) / 10 - 1);
    if (ta <= tb) {
      unsigned kA = (unsigned)(r0 << dsh) * (unsigned)Wf, kB = (unsigned)((r0 + rows) << dsh) * (unsigned)Wf;
      int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nwarp = blockDim.x >> 5;
      int kend = min(tb / Sl, K - 1);
      const unsigned* cp = cnt + p * K;
      const int* gp = g0 + p * K;
      for (int kc = ta / Sl; kc <= kend; kc += 32) {
        int nk = min(32, kend - kc + 1);
        __syncthreads();
        if (threadIdx.x <= nk) sg[threadIdx.x] = gp[kc + threadIdx.x];
        __syncthreads();
        int gz = sg[nk];
        for (int g = sg[0] + warp; g < gz; g += nwarp) {
          int ki = 0;
          while (sg[ki + 1] <= g) ki++;
          int k = kc + ki;
          unsigned gk = __ldg(gkey + g);
          unsigned base = gk & 0xFFFFFu, wd = gk >> 20;
          if (base >= kB) continue;
          if (g + 1 < sg[ki + 1] && (__ldg(gkey + g + 1) & 0xFFFFFu) < kA) continue;
          unsigned c = min(64u, cp[k] - ((unsigned)(g - sg[ki]) << 6));
          int oa = ta - k * Sl, ob = tb - k * Sl;
          const unsigned* dw = words + __ldg(goff + g);
          const unsigned* tw = dw + ((c * wd + 31) >> 5);
          unsigned i0 = 2 * lane, i1 = i0 + 1;
          unsigned d0 = i0 < c ? gb(dw, i0 * wd, wd) : 0u;
          unsigned d1 = i1 < c ? gb(dw, i1 * wd, wd) : 0u;
          unsigned s = d0 + d1;
          #pragma unroll
          for (int o = 1; o < 32; o <<= 1) { unsigned v = __shfl_up_sync(0xffffffffu, s, o); if (lane >= o) s += v; }
          unsigned kk[2] = {base + s - d1, base + s};
          unsigned ii[2] = {i0, i1};
          #pragma unroll
          for (int e = 0; e < 2; e++) {
            if (ii[e] < c) {
              int to = (int)gb(tw, ii[e] * 10u, 10u);
              unsigned key = kk[e];
              if (to >= oa && to <= ob && key >= kA && key < kB) {
                unsigned yy = key / (unsigned)Wf, xx = key - yy * (unsigned)Wf;
                unsigned cell = ((yy >> dsh) - r0) * WO + (xx >> dsh);
                atomicAdd(&sm[cell >> 1], 1u << ((cell & 1u) << 4));
              }
            }
          }
        }
      }
    }
  }
  __syncthreads();
  unsigned char* o = out + ((size_t)(wl * 20 + p * 10 + b) * HO + r0) * WO;
  if ((ncell & 3) == 0) {
    unsigned* o4 = (unsigned*)o;
    for (int i = threadIdx.x; i < (ncell >> 2); i += blockDim.x) {
      unsigned v = sm[2 * i], u = sm[2 * i + 1];
      unsigned pk = (v & 0xFFu) | ((v >> 8) & 0xFF00u) | ((u & 0xFFu) << 16) | ((u << 8) & 0xFF000000u);
      o4[i] = __vminu4(pk, 0x0A0A0A0Au);
    }
  } else {
    for (int i = threadIdx.x; i < ncell; i += blockDim.x) {
      unsigned v = (sm[i >> 1] >> ((i & 1) << 4)) & 0xFFu;
      o[i] = (unsigned char)min(v, 10u);
    }
  }
}
"""

_mod = None


def _kernels():
    global _mod
    if _mod is None:
        import cupy
        _mod = cupy.RawModule(code=_SRC, options=("-std=c++17",))
    return _mod.get_function("k_win"), _mod.get_function("k_fill")


def _p(t):
    return np.uint64(t.data_ptr())


_XST = {}


def _xst(ptr):
    import cupy
    st = _XST.get(ptr)
    if st is None:
        st = _XST[ptr] = cupy.cuda.ExternalStream(ptr)
    return st


class Filler:
    def __init__(self, H, W, ds=1, window_us=50000, R=None, threads=None, smem=46080):
        assert window_us % S == 0
        self.H, self.W, self.ds = H, W, ds
        self.dsh = {1: 0, 2: 1, 4: 2}[ds]
        self.HO, self.WO = -(-H // ds), -(-W // ds)
        self.L = window_us
        self.M = window_us // S
        if R is None:
            R = max(1, min(self.HO, (smem // 2) // self.WO))
        self.R = R
        self.nband = -(-self.HO // R)
        self.threads = threads or 256
        self.smem = ((R * self.WO + 1) >> 1) * 4
        self.cell = 20 * self.HO * self.WO

    def plan(self, dbuf, meta):
        import cupy
        cnt, tmm, gkey, goff, words = views(dbuf, meta)
        ngs = (cnt + (G - 1)) // G
        g0 = torch.cat([torch.zeros(1, dtype=torch.int32, device=dbuf.device), torch.cumsum(ngs, 0, dtype=torch.int32)])
        nw = -(-(meta["tlast"] + 1) // self.L)
        wlo = torch.empty(nw, dtype=torch.int32, device=dbuf.device)
        whi = torch.empty(nw, dtype=torch.int32, device=dbuf.device)
        kw, _ = _kernels()
        st = _xst(torch.cuda.current_stream().cuda_stream)
        with st:
            kw(((nw + 255) // 256,), (256,), (_p(cnt), _p(tmm), np.int32(meta["K"]), np.int32(nw), np.int32(self.M), np.int32(S), _p(wlo), _p(whi)))
        return dict(nw=nw, cnt=cnt, gkey=gkey, goff=goff, words=words, g0=g0, wlo=wlo, whi=whi, K=meta["K"], Wf=meta["Wf"])

    def fill(self, pl, j0, nwin, out):
        import cupy
        _, kf = _kernels()
        assert out.is_contiguous() and out.numel() >= nwin * self.cell and out.dtype == torch.uint8
        if self.smem > 48 * 1024 and getattr(kf, "max_dynamic_shared_size_bytes", 0) < self.smem:
            kf.max_dynamic_shared_size_bytes = self.smem
        st = _xst(torch.cuda.current_stream().cuda_stream)
        with st:
            kf((nwin * 20 * self.nband,), (self.threads,), (_p(pl["words"]), _p(pl["gkey"]), _p(pl["goff"]), _p(pl["cnt"]), _p(pl["g0"]), _p(pl["wlo"]), _p(pl["whi"]),
               np.int32(pl["K"]), np.int32(S), np.int32(j0), np.int32(pl["Wf"]), np.int32(self.dsh), np.int32(self.HO), np.int32(self.WO), np.int32(self.R), np.int32(self.nband),
               _p(out)), shared_mem=self.smem)
        return out[: nwin * self.cell].view(nwin, 20, self.HO, self.WO)


class StoreStream:
    def __init__(self, paths, height, width, batch=64, ds=1, window_us=50000, readers=8, depth=3, dev=None, piece=16 << 20, nslot=None, R=None, threads=None):
        from concurrent.futures import ThreadPoolExecutor
        self.paths = list(paths)
        self.B = batch
        self.dev = dev or torch.device("cuda")
        self.f = Filler(height, width, ds, window_us, R=R, threads=threads)
        self.piece = piece
        self.nslot = nslot or 2 * readers
        self.pool = ThreadPoolExecutor(readers)
        self.depth = depth
        self.cs = torch.cuda.Stream(self.dev)
        self.out = [torch.empty(batch * self.f.cell, dtype=torch.uint8, device=self.dev) for _ in range(2)]
        self.events = 0
        self.windows = 0

    def _loader(self, q):
        CH, NS = self.piece, self.nslot
        try:
            slots = [torch.empty(CH, dtype=torch.uint8, pin_memory=True) for _ in range(NS)]
            evs = [None] * NS
            pend = []

            def rd(fd, n, a, s):
                m = memoryview(slots[s].numpy())
                b = min(n, a + CH)
                got = 0
                while got < b - a:
                    r = os.preadv(fd, [m[got:b - a]], a + got)
                    assert r > 0
                    got += r
                return b - a

            def flush(keep):
                while len(pend) > keep:
                    fi, a0, s0, f0 = pend.pop(0)
                    m = f0.result()
                    with torch.cuda.stream(self.cs):
                        fi["db"][a0:a0 + m].copy_(slots[s0][:m], non_blocking=True)
                        e = torch.cuda.Event()
                        e.record(self.cs)
                    evs[s0] = e
                    fi["left"] -= 1
                    if fi["left"] == 0:
                        os.close(fi["fd"])
                        q.put((fi["i"], fi["hb"], fi["db"], e))

            si = 0
            for i, pth in enumerate(self.paths):
                n = os.path.getsize(pth)
                fd = os.open(pth, os.O_RDONLY)
                hb = torch.from_numpy(np.frombuffer(os.pread(fd, HDR, 0), dtype=np.uint8).copy())
                with torch.cuda.stream(self.cs):
                    db = torch.empty(n + 8, dtype=torch.uint8, device=self.dev)
                    db[n:].zero_()
                fi = dict(i=i, fd=fd, hb=hb, db=db, left=-(-n // CH))
                for a in range(0, n, CH):
                    s = si % NS
                    si += 1
                    flush(NS - 1)
                    if evs[s] is not None:
                        evs[s].synchronize()
                        evs[s] = None
                    pend.append((fi, a, s, self.pool.submit(rd, fd, n, a, s)))
            flush(0)
            q.put(None)
        except BaseException as e:
            q.put(e)

    def __iter__(self):
        q = queue.Queue(maxsize=self.depth)
        th = threading.Thread(target=self._loader, args=(q,), daemon=True)
        th.start()
        slot = 0
        while True:
            it = q.get()
            if it is None:
                break
            if isinstance(it, BaseException):
                raise it
            i, hb, db, ev = it
            torch.cuda.current_stream().wait_event(ev)
            meta = header(hb[:HDR].numpy())
            pl = self.f.plan(db, meta)
            self.events += meta["n"]
            for j0 in range(0, pl["nw"], self.B):
                nb = min(self.B, pl["nw"] - j0)
                o = self.f.fill(pl, j0, nb, self.out[slot])
                slot ^= 1
                self.windows += nb
                yield i, j0, o
            db.record_stream(torch.cuda.current_stream())
            del hb, db, pl
        th.join()
        self.pool.shutdown()
