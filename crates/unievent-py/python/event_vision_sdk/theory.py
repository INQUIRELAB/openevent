import math
from fractions import Fraction as _F
from itertools import product as _product

__all__ = ["minimax_iou_2d", "split_bits_iou", "max_safe_age", "fresh_bits_budget", "blackwell_ambiguous_pairs", "manski_interval_1d"]


def _exact(v):
    if isinstance(v, bool):
        raise TypeError("expected a number, got a bool")
    return v if isinstance(v, _F) else _F(v)


def _out(v, exact):
    return v if exact else float(v)


def _check_span(name, v):
    if v < 0:
        raise ValueError(f"{name} must be >= 0, got {float(v)}")


def _geometry(x, y):
    choices = [((1 + x) * (1 + y), "WW")]
    if x < 1:
        choices.append((y + 1 / (1 - x), "SW"))
    if y < 1:
        choices.append((x + 1 / (1 - y), "WS"))
    denominator, mode = min(choices, key=lambda pair: pair[0])
    return 1 / denominator, mode


def minimax_iou_2d(u, v, *, exact=False):
    u, v = _exact(u), _exact(v)
    _check_span("u", u)
    _check_span("v", v)
    iou, mode = _geometry(u, v)
    return _out(iou, exact), mode


def _bracket(limit, at_or_above):
    lo, hi = -1, limit + 1
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if at_or_above(mid):
            lo = mid
        else:
            hi = mid
    return [k for k in (lo, hi) if 0 <= k <= limit]


def _split(x, y, bits):
    if not x or not y:
        return 1 / (1 + (x + y) / 2**bits), (bits, 0) if x else (0, bits)
    area = x * y / 2**bits
    tests = (
        lambda u: u**2 >= area,
        lambda u: u >= 1 or u**2 >= area * (1 - u)**2,
        lambda u: u >= area and (u - area)**2 >= area,
    )
    candidates = set()
    for test in tests:
        candidates.update(_bracket(bits, lambda k: test(x / 2**k)))
    best = max(sorted(candidates), key=lambda k: _geometry(x / 2**k, y / 2**(bits - k))[0])
    return _geometry(x / 2**best, y / 2**(bits - best))[0], (best, bits - best)


def split_bits_iou(u, v, bits, *, exact=False):
    u, v = _exact(u), _exact(v)
    _check_span("u", u)
    _check_span("v", v)
    if int(bits) != bits or bits < 0:
        raise ValueError(f"bits must be a non-negative integer, got {bits}")
    iou, split = _split(u, v, int(bits))
    return _out(iou, exact), split


def _ceil_bits(ratio):
    if ratio <= 1:
        return 0
    power = ratio.numerator.bit_length() - ratio.denominator.bit_length()
    return power + (ratio.numerator > ratio.denominator << power)


def _boundary(mode, x, K):
    if mode == "SW":
        return K - 1 / (1 - x) if x < 1 - 1 / K else _F(0)
    if x >= K - 1:
        return _F(0)
    if mode == "WW":
        return (K - 1 - x) / (1 + x)
    return 1 - 1 / (K - x)


def _above_area_maximum(mode, x, K):
    if mode == "WW":
        return (1 + x)**2 >= K
    if mode == "SW":
        return x >= 1 or K * (1 - x)**2 <= 1
    return x >= K or (K - x)**2 <= K


def _minimum_bits(x, y, theta):
    if not theta or (not x and not y):
        return 0
    if theta == 1:
        return None
    K = 1 / theta
    if not x or not y:
        return _ceil_bits((x + y) / (K - 1))
    modes = ("WW", "SW", "WS")
    if any(_above_area_maximum(m, x, K) and _above_area_maximum(m[::-1], y, K) for m in modes):
        def exceeds_peak_area(k):
            area = x * y / 2**k
            gap = K - 1 - area
            return gap < 0 or gap**2 < 4 * area
        delta = (K - 1) / (K + 1)
        upper = _ceil_bits(x * y / delta**2)
        lower = _bracket(upper, exceeds_peak_area)[-1]
    else:
        max_height = max(_boundary(m, x, K) for m in modes)
        max_width = max(_boundary(m, y, K) for m in modes)
        area = max(x * min(y, max_height), y * min(x, max_width))
        lower = _ceil_bits(x * y / area)
    return lower + (_split(x, y, lower)[0] < theta)


def _theta(theta):
    theta = _exact(theta)
    if not 0 <= theta <= 1:
        raise ValueError(f"theta must lie in [0, 1], got {float(theta)}")
    return theta


def max_safe_age(w, h, ax, ay, theta=0.5, mode="resize"):
    w, h, ax, ay, theta = _exact(w), _exact(h), _exact(ax), _exact(ay), _theta(theta)
    if w <= 0 or h <= 0:
        raise ValueError("w and h must be positive")
    if ax < 0 or ay < 0:
        raise ValueError("ax and ay must be >= 0")
    if mode not in ("resize", "fixed"):
        raise ValueError(f"mode must be 'resize' or 'fixed', got {mode!r}")
    a, c = sorted((float(ax / w), float(ay / h)))
    if theta == 0 or c == 0:
        return math.inf
    if theta == 1:
        return 0.0
    if mode == "fixed":
        need = 2 * float(theta) / (1 + float(theta))
        if a == 0:
            return math.sqrt(2 * (1 - need) / c)
        qa, qb, qc = a * c / 4, -(a + c) / 2, 1 - need
        disc = max(qb * qb - 4 * qa * qc, 0.0)
        return math.sqrt((-qb - math.sqrt(disc)) / (2 * qa))
    K = 1 / float(theta)
    H = K - 1
    roots = ((a + c, (a + c)**2 + 4 * a * c * H), (c + K * a, (c - K * a)**2 + 4 * a * c))
    return math.sqrt(max(2 * H / (p + math.sqrt(d)) for p, d in roots))


def fresh_bits_budget(w, h, ax, ay, age_s, theta=0.5):
    w, h, ax, ay, age, theta = _exact(w), _exact(h), _exact(ax), _exact(ay), _exact(age_s), _theta(theta)
    if w <= 0 or h <= 0:
        raise ValueError("w and h must be positive")
    if ax < 0 or ay < 0 or age < 0:
        raise ValueError("ax, ay and age_s must be >= 0")
    u, v = ax * age * age / w, ay * age * age / h
    bits = _minimum_bits(u, v, theta)
    if bits is None:
        return {"bits": None, "bits_x": None, "bits_y": None, "iou": None, "u": float(u), "v": float(v), "theta": float(theta)}
    iou, (bx, by) = _split(u, v, bits)
    return {"bits": bits, "bits_x": bx, "bits_y": by, "iou": float(iou), "u": float(u), "v": float(v), "theta": float(theta)}


def _count_maps(plus, minus, c, m):
    return ((min(plus % m, c), min(minus % m, c)), min((plus + minus) % m, c), (min(plus, c), min(minus, c)), min(plus + minus, c))


def blackwell_ambiguous_pairs(cutoff=10, modulus=256):
    c, m = int(cutoff), int(modulus)
    if c < 1 or m <= c:
        raise ValueError("need cutoff >= 1 and modulus > cutoff")
    wrapped, saturated, first = {}, {}, {}
    for i, j in _product(range(m), repeat=2):
        signed, total, clean, clean_total = _count_maps(i, j, c, m)
        wrapped.setdefault(signed, set()).add(total)
        first.setdefault((signed, total), (i, j))
        saturated.setdefault(clean, set()).add(clean_total)
    ambiguous = sorted(k for k, v in wrapped.items() if len(v) > 1)
    witnesses = []
    for key in ambiguous:
        a, b = sorted(wrapped[key])[:2]
        witnesses.append({"display": key, "counts": [first[(key, a)], first[(key, b)]], "collapsed": [a, b]})
    return {
        "cutoff": c,
        "modulus": m,
        "displays": (c + 1) ** 2,
        "wrap_ambiguous": len(ambiguous),
        "saturate_ambiguous": sum(len(v) > 1 for v in saturated.values()),
        "witnesses": witnesses,
    }


def manski_interval_1d(x0, x1, t0, t1, t_query, v_max=None, a_max=None):
    x0, x1, t0, t1, tq = (float(v) for v in (x0, x1, t0, t1, t_query))
    if not t0 <= tq <= t1 or t1 <= t0:
        raise ValueError("need t0 < t1 and t0 <= t_query <= t1")
    T, t = t1 - t0, tq - t0
    lo, hi = -math.inf, math.inf
    if v_max is not None:
        s = float(v_max)
        lo = max(lo, x0 - s * t, x1 - s * (T - t))
        hi = min(hi, x0 + s * t, x1 + s * (T - t))
    if a_max is not None:
        chord = x0 + (x1 - x0) * t / T
        radius = float(a_max) * t * (T - t) / 2
        lo, hi = max(lo, chord - radius), min(hi, chord + radius)
    if lo > hi:
        raise ValueError("no motion within the bounds joins the two anchors")
    return lo, hi
