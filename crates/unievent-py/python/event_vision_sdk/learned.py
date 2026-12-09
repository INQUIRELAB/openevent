import torch

from .gpu import _nvrtc_paths, _packed_kind


class Recording:
    def __init__(self, path, *, height, width, bins=10, window_us=50000, closed=False, device="cuda", downsample=1):
        from ._native import RvtGpu
        kind, pos = _packed_kind(path)
        if kind is None:
            raise ValueError(f"{path}: not an EVT3 or DAT file")
        with open(path, "rb") as f:
            f.seek(pos)
            body = f.read()
        self.dev = torch.device(device)
        self.raw = torch.frombuffer(bytearray(body), dtype=torch.uint8).to(self.dev)
        self.kind, self.bins, self.h, self.w = kind, bins, height // downsample, width // downsample
        self.k = RvtGpu(self.dev.index if self.dev.index is not None else torch.cuda.current_device(), _nvrtc_paths())
        st = torch.cuda.current_stream(self.dev).cuda_stream
        got, reason = self.k.plan(self.raw.data_ptr(), self.raw.numel(), kind, height, width, self.h, self.w, downsample, bins, 255, closed, window_us, st)
        if got is None:
            raise RuntimeError(f"{path}: GPU plan refused: {reason}")
        self.windows, self.events = got

    def histogram(self, first, count):
        out = torch.empty(count, 2 * self.bins, self.h, self.w, dtype=torch.uint8, device=self.dev)
        self.k.fill(out.data_ptr(), first, count, torch.cuda.current_stream(self.dev).cuda_stream)
        return out

    def dump(self, first, count, cap):
        cnt = torch.zeros(1, dtype=torch.int64, device=self.dev)
        cell = torch.empty(cap, dtype=torch.int64, device=self.dev)
        u = torch.empty(cap, dtype=torch.float64, device=self.dev)
        self.k.ldump(cnt.data_ptr(), cap, cell.data_ptr(), u.data_ptr(), first, count, torch.cuda.current_stream(self.dev).cuda_stream)
        n = int(cnt.item())
        if n > cap:
            raise RuntimeError(f"dump holds {n} entries, capacity {cap}")
        return cell[:n], u[:n]


class _Fill(torch.autograd.Function):
    @staticmethod
    def forward(ctx, theta, rec, first, count, radius):
        th = theta.detach().float().contiguous()
        knots = th.shape[1]
        out = torch.empty(count, 2 * rec.bins, rec.h, rec.w, dtype=torch.float32, device=rec.dev)
        rec.k.lfill(out.data_ptr(), th.data_ptr(), knots, radius, first, count, torch.cuda.current_stream(rec.dev).cuda_stream)
        ctx.rec, ctx.first, ctx.count, ctx.radius, ctx.shape, ctx.dtype = rec, first, count, radius, th.shape, theta.dtype
        return out

    @staticmethod
    def backward(ctx, g):
        rec = ctx.rec
        g = g.float().contiguous()
        gth = torch.empty(ctx.shape, dtype=torch.float64, device=rec.dev)
        rec.k.lgrad(g.data_ptr(), gth.data_ptr(), ctx.shape[1], ctx.radius, ctx.first, ctx.count, torch.cuda.current_stream(rec.dev).cuda_stream)
        return gth.to(ctx.dtype), None, None, None, None


def box_init(bins, knots=7, radius=1.5):
    d = torch.linspace(-radius, radius, knots, dtype=torch.float64)
    row = (d.abs() <= 0.5 + 1e-9).float()
    return row.repeat(2 * bins, 1)


class LearnedHistogram(torch.nn.Module):
    def __init__(self, bins=10, knots=7, radius=1.5):
        super().__init__()
        self.radius = float(radius)
        self.theta = torch.nn.Parameter(box_init(bins, knots, radius))

    def forward(self, rec, first, count):
        return _Fill.apply(self.theta, rec, first, count, self.radius)


def reference(theta, cell, u, bins, plane, radius):
    knots = theta.shape[1]
    th = theta.to(u.dtype)
    p = (cell // (bins * plane)) % 2
    b = torch.arange(bins, device=cell.device, dtype=u.dtype)
    q = (u[:, None] - (b[None, :] + 0.5) + radius) * ((knots - 1) / (2 * radius))
    ok = (q >= 0) & (q <= knots - 1)
    k0 = q.floor().clamp(0, knots - 2).long()
    a = q - k0.to(q.dtype)
    c = p[:, None] * bins + b.long()[None, :]
    v = th[c, k0] * (1 - a) + th[c, k0 + 1] * a
    v = torch.where(ok, v, torch.zeros_like(v))
    idx = cell[:, None] + b.long()[None, :] * plane
    return idx.reshape(-1), v.reshape(-1)


def lattice(bins, knots=7, radius=1.5):
    h = 2 * radius / (knots - 1)
    per = round(1 / h)
    if abs(per * h - 1) > 1e-9:
        raise ValueError("knot spacing must divide one bin")
    return knots + per * (bins - 1), 0.5 - radius, h, per


class LatticeHistogram(torch.nn.Module):
    def __init__(self, bins=10, knots=7, radius=1.5):
        super().__init__()
        self.bins, self.knots, self.radius = bins, knots, float(radius)
        self.J, self.u0, self.h, per = lattice(bins, knots, radius)
        self.theta = torch.nn.Parameter(box_init(bins, knots, radius))
        b = torch.arange(bins)[:, None]
        k = torch.arange(knots)[None, :]
        self.register_buffer("cols", (b * per + k).reshape(-1), persistent=False)
        self.register_buffer("rows", b.expand(bins, knots).reshape(-1), persistent=False)

    def nodes(self, rec, first, count):
        out = torch.empty(count, 2, self.J, rec.h, rec.w, dtype=torch.float32, device=rec.dev)
        rec.k.lsplat(out.data_ptr(), self.J, self.u0, self.h, first, count, torch.cuda.current_stream(rec.dev).cuda_stream)
        return out

    def mix(self, F):
        th = self.theta.view(2, self.bins, self.knots)
        M = torch.zeros(2, self.bins, self.J, dtype=th.dtype, device=th.device)
        M = M.index_put((torch.arange(2, device=th.device)[:, None], self.rows[None, :], self.cols[None, :]), th.reshape(2, -1))
        n, _, J, H, W = F.shape
        x = torch.matmul(M, F.reshape(n, 2, J, H * W))
        return x.reshape(n, 2 * self.bins, H, W)

    def forward(self, rec, first, count):
        return self.mix(self.nodes(rec, first, count))


def reference_hat(theta, cell, u, bins, plane, radius):
    knots = theta.shape[1]
    h = 2 * radius / (knots - 1)
    th = theta.to(u.dtype)
    p = (cell // (bins * plane)) % 2
    b = torch.arange(bins, device=cell.device, dtype=u.dtype)
    dk = -radius + h * torch.arange(knots, device=cell.device, dtype=u.dtype)
    d = u[:, None] - (b[None, :] + 0.5)
    phi = (1 - (d[:, :, None] - dk[None, None, :]).abs() / h).clamp_min(0)
    c = p[:, None] * bins + b.long()[None, :]
    v = (th[c] * phi).sum(-1)
    idx = cell[:, None] + b.long()[None, :] * plane
    return idx.reshape(-1), v.reshape(-1)
