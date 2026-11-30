"""rANS stage models: one ``lcrans.Model`` per (window ``kexp``, shape), one row per scale
level, and the per-stage (shape, shift) choice (``choose_models``)."""

from __future__ import annotations

import functools
import sys
import threading
from collections import OrderedDict

import lcrans
import numpy as np
import torch

N_LEVELS = 64
PRECISION = 24
MAX_KEXP = 15  # 4-bit descriptor field


# Scale grid spans [eb / SCALE_LO_DIV, eb * SCALE_HI_MULT].
SCALE_LO_DIV = 16.0
SCALE_HI_MULT = 4096.0


_MIX_DELTAS = (4, 8, 16, 24)
_MIX_WEIGHTS = (0.02, 0.05, 0.12, 0.25, 0.45)

# Shape (D, w): p(level) = (1 - w) * p[level] + w * p[min(level + D, N_LEVELS - 1)].
SHAPES: tuple[tuple[int, float], ...] = ((0, 0.0),) + tuple(
    (d, w) for d in _MIX_DELTAS for w in _MIX_WEIGHTS
)
N_SHAPES = len(SHAPES)
assert N_SHAPES <= 1 << 5  # 5-bit descriptor field

# Stage row = clamp(level + shift), shift stored in SHIFT_BITS two's-complement bits.
SHIFT_BITS = 6
SHIFT_RANGE = 21
SHIFT_STEP = 3
assert SHIFT_RANGE % SHIFT_STEP == 0 and SHIFT_RANGE < 1 << (SHIFT_BITS - 1)


def pack_shift(shift: int) -> int:
    if not abs(int(shift)) <= SHIFT_RANGE:
        raise ValueError("rANS scale shift out of range")
    return int(shift) & ((1 << SHIFT_BITS) - 1)


def unpack_shift(field: int) -> int:
    field = int(field) & ((1 << SHIFT_BITS) - 1)
    return field - (1 << SHIFT_BITS) if field >> (SHIFT_BITS - 1) else field


# Costs are rounded to 2**-_COST_FRAC bits and summed as int64: device-independent picks.
_COST_FRAC = 16
_PRICE_CHUNK = 1 << 16
_NO_COST = np.iinfo(np.int64).max


@functools.lru_cache(maxsize=16)
def _device_weights(kexp: int, device: str):
    return torch.from_numpy(level_weights(kexp).astype(np.float32).reshape(-1)).to(device)


class _Pricer:
    """Prices every shape of every stage. Inputs: distinct (level, symbol) pairs and counts,
    int64 on one device, concatenated by stage (``n_pairs[t]`` each)."""

    def __init__(self, lv, sy, cnt, n_pairs, kexps):
        dev = self.dev = lv.device
        self.T, self.P = len(kexps), int(lv.numel())
        uk = sorted(set(kexps))
        self.W = torch.cat([_device_weights(k, str(dev)) for k in uk])
        w_off = np.cumsum([0] + [N_LEVELS * (2 << k) for k in uk])
        meta = torch.tensor(
            [[int(w_off[uk.index(k)]) for k in kexps], [2 << k for k in kexps]], device=dev
        )
        self.st = torch.repeat_interleave(
            torch.arange(self.T, device=dev), meta.new_tensor(n_pairs), output_size=self.P
        )
        # the weight of (level l, symbol) is W[base + l * row]
        self.base, self.row = meta[0][self.st] + sy, meta[1][self.st]
        self.lv, self.cnt = lv, cnt
        deltas = sorted({d for d, _w in SHAPES} | {0})
        self.deltas = torch.tensor(deltas, device=dev)[:, None]
        self.pick = torch.tensor([deltas.index(d) for d, _w in SHAPES], device=dev)
        self.mix_w = torch.tensor([w for _d, w in SHAPES], dtype=torch.float32, device=dev)

    def __call__(self, shift: np.ndarray) -> np.ndarray:
        """(T, N_SHAPES) int64 fixed-point bits, stage ``t`` shifted by ``shift[t]``."""
        out = torch.zeros(N_SHAPES, self.T, dtype=torch.int64, device=self.dev)
        sh = torch.from_numpy(np.asarray(shift, np.int64)).to(self.dev)
        w = self.mix_w[:, None]
        for a in range(0, self.P, _PRICE_CHUNK):
            s = slice(a, a + _PRICE_CHUNK)
            st, base, row = self.st[s], self.base[s], self.row[s]
            r = (self.lv[s] + sh[st]).clamp_(0, N_LEVELS - 1)
            g = self.W[base + (r + self.deltas).clamp_(max=N_LEVELS - 1) * row]
            p = (1.0 - w) * g[0] + w * g[self.pick]  # (N_SHAPES, pairs)
            # bits <= PRECISION, so exact in float32 after scaling
            q = torch.log2(p.clamp_(min=1.0 / (1 << PRECISION))).mul_(-(1 << _COST_FRAC))
            out.index_add_(1, st, q.round_().long().mul_(self.cnt[s]))
        return out.T.cpu().numpy()


def choose_models(lv, sy, cnt, n_pairs, kexps):
    """Per stage, the ``(shape, shift)`` minimizing its coded length, as two lists.
    Inputs as for ``_Pricer``."""
    T = len(kexps)
    price = _Pricer(lv, sy, cnt, n_pairs, kexps)
    # Ties: shift nearest zero (negative first), then lowest shape.
    R = SHIFT_RANGE
    order = np.argsort(np.abs(np.arange(-R, R + 1)), kind="stable")
    cost = np.full((T, 2 * R + 1, N_SHAPES), _NO_COST)
    for s in range(-R, R + 1, SHIFT_STEP):
        cost[:, s + R] = price(np.full(T, s))
    centre = order[np.argmin(cost[:, order].min(axis=2), axis=1)] - R
    for d in (-1, 1):
        c = centre + d
        ok = np.flatnonzero(np.abs(c) <= R)
        cost[ok, c[ok] + R] = price(np.clip(c, -R, R))[ok]
    e, shapes = np.divmod(np.argmin(cost[:, order].reshape(T, -1), axis=1), N_SHAPES)
    return shapes.tolist(), (order[e] - R).tolist()


@functools.lru_cache(maxsize=32)
def level_weights(kexp: int) -> np.ndarray:
    """(N_LEVELS, 2**(kexp + 1)) float64 Laplace bin probabilities per level,
    rows summing to 1; column 0 is the outlier symbol. Independent of eb."""
    span = (1 << kexp) - 1
    alphabet = 2 * span + 2
    eb = 1.0
    lo = eb / SCALE_LO_DIV
    hi = eb * SCALE_HI_MULT
    grid = np.exp(np.linspace(np.log(lo), np.log(hi), N_LEVELS)).astype(np.float64)
    q = np.arange(-span, span + 1, dtype=np.float64)
    left = q * (2.0 * eb) - eb
    right = q * (2.0 * eb) + eb
    w = np.empty((N_LEVELS, alphabet), np.float64)
    for i, b in enumerate(grid):
        w[i, 1:] = _laplace_cdf_np(right, b) - _laplace_cdf_np(left, b)
        w[i, 0] = w[i, 1:].max() * 1e-9
    w /= w.sum(1, keepdims=True)
    return w


def scale_to_level(scale: np.ndarray, eb: float) -> np.ndarray:
    """Laplace scales -> uint8 levels of the 64-level log grid for ``eb``."""
    scale = np.asarray(scale, np.float32)
    lo = float(eb) / SCALE_LO_DIV
    hi = float(eb) * SCALE_HI_MULT
    if eb <= 0:
        raise ValueError("eb must be > 0")
    t = (np.log(np.clip(scale, lo, hi)) - np.log(lo)) / (np.log(hi) - np.log(lo))
    return np.rint(t * (N_LEVELS - 1)).clip(0, N_LEVELS - 1).astype(np.uint8)


@functools.lru_cache(maxsize=32)
def _shaped_weights(kexp: int, shape: int) -> np.ndarray:
    weights = level_weights(kexp)
    d, w = SHAPES[shape]
    if not w:
        return weights
    broad = weights[np.minimum(np.arange(N_LEVELS) + d, N_LEVELS - 1)]
    return (1.0 - w) * weights + w * broad


# Thread-safe model LRU, bounded in bytes; evicts only unreferenced models.
_MODEL_BUDGET_BYTES = 1 << 30
_DEVICE_BUDGET_BYTES = 512 << 20
_models: "OrderedDict[tuple[int, ...], lcrans.Model]" = OrderedDict()
_model_sizes: dict[tuple[int, ...], int] = {}
_model_bytes = 0
_model_lock = threading.Lock()


def _nbytes(m: lcrans.Model) -> int:
    return sum(a.nbytes for a in (m.cdf, m.cost, m.lut, m.start, m.vmin, m.nsym))


def _refs(d, key) -> int:
    return sys.getrefcount(d[key])


_FREE_REFS = _refs({0: object()}, 0)


def stage_model(kexp: int, shape: int = 0) -> lcrans.Model:
    """Cached model of ``shape`` at window ``kexp``; independent of eb, symbol 0 = outlier."""
    key = (int(kexp), int(shape))
    with _model_lock:
        m = _models.get(key)
        if m is not None:
            _models.move_to_end(key)
            return m
    if not 1 <= key[0] <= MAX_KEXP:
        raise ValueError("rANS coder window out of range")
    if not 0 <= key[1] < N_SHAPES:
        raise ValueError("rANS shape id out of range")
    weights = _shaped_weights(key[0], key[1])
    m = lcrans.Model.from_pmf(weights, 0, precision=PRECISION)
    with _model_lock:
        if key in _models:
            _models.move_to_end(key)
            return _models[key]
        _models[key] = m
        _model_sizes[key] = _nbytes(m)
        _add_bytes(_model_sizes[key])
    return m


def _dev_nbytes(m: lcrans.Model) -> int:
    n = 0
    for t in getattr(m, "_dev", {}).values():
        for v in t.values() if isinstance(t, dict) else (t,):
            n += int(getattr(v, "nbytes", 0))
    return n


def _add_bytes(n: int) -> None:
    """Caller holds the lock."""
    global _model_bytes
    _model_bytes += n
    if _model_bytes > _MODEL_BUDGET_BYTES:
        _trim()


def _trim() -> None:
    """Evict free models and their device copies to budget. Caller holds the lock."""
    global _model_bytes
    free = [k for k in _models if _refs(_models, k) <= _FREE_REFS]
    spare = sum(_model_sizes[k] for k in free)
    target = _MODEL_BUDGET_BYTES - (_MODEL_BUDGET_BYTES >> 3)
    n = 0
    while n < len(free) and spare > target:
        key = free[n]
        n += 1
        del _models[key]
        b = _model_sizes.pop(key)
        _model_bytes -= b
        spare -= b
    dev = 0
    for key in reversed(free[n:]):
        tables = getattr(_models[key], "_dev", None)
        if tables:
            dev += _dev_nbytes(_models[key])
            if dev > _DEVICE_BUDGET_BYTES:
                tables.clear()


def trim_model_cache() -> None:
    with _model_lock:
        _trim()


def trims_model_cache(fn):
    """Decorator: trim the model cache after ``fn`` returns or raises."""

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        finally:
            trim_model_cache()

    return wrapper


def _laplace_cdf_np(x, b):
    z = np.clip(x / b, -700.0, 700.0)
    return np.where(x < 0, 0.5 * np.exp(z), 1.0 - 0.5 * np.exp(-z))
