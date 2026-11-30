"""Scale-gated classical fallback of the GNN codec (``compress(gate=True)``).
Torch reference of ``kernels.gate_kernels``, which must match it bit for bit."""

from __future__ import annotations

import numpy as np
import torch

from ..entropy.rans import SCALE_HI_MULT, SCALE_LO_DIV
from ..levels import slice_count
from ..quantizer import DEFAULT_RADIUS


_GATE_T = np.arange(2, 14, dtype=np.float64)
_GATE_SHIFTS = (0, 2, 4, 6)


# Gate word (uint16, one per coded chunk-stage in coding order): dir (bit 10) | kind (bits 8-9) |
# T (bits 4-7) | shift (bits 0-3). Kind 0 off, 1 cubic, 2/3 first/last-axis linear.
_GATE_DIR_SHIFT = 10


def gate_word(gk, gd, gt, gs):
    return (gd << _GATE_DIR_SHIFT) + gk * 256 + gt * 16 + gs


def gate_fields(g: int):
    """``(kind, T, shift, dir)`` of a packed gate word."""
    g = int(g)
    return (g >> 8) & 3, (g >> 4) & 15, g & 15, (g >> _GATE_DIR_SHIFT) & 1


_GATE_WORDS_OK: set = set()


def check_gate_word(g: int) -> int:
    """Return ``g`` if it is 0 or a word the encoder can emit, else ValueError."""
    g = int(g)
    if g == 0 or g in _GATE_WORDS_OK:
        return g
    kind, t, sh, _d = gate_fields(g)
    if (
        g >> (_GATE_DIR_SHIFT + 1)
        or not 1 <= kind <= 3
        or t not in _GATE_T
        or sh not in _GATE_SHIFTS
    ):
        raise ValueError(f"corrupt gate word {g:#x} in LATEC GNN stream")
    _GATE_WORDS_OK.add(g)
    return g


class GateWords:
    """Device buffer of gate words in coding order; only `tolist` syncs."""

    def __init__(self, dev, capacity: int):
        self.buf = torch.zeros(max(int(capacity), 1), dtype=torch.int64, device=dev)
        self.n = 0

    def slot(self) -> int:
        if self.n == self.buf.numel():
            self.buf = torch.cat([self.buf, torch.zeros_like(self.buf)])
        self.n += 1
        return self.n - 1

    def put(self, slot: int, word) -> None:
        self.buf.narrow(0, slot, 1).copy_(word.reshape(1))

    def tolist(self) -> list[int]:
        return [int(x) for x in self.buf[: self.n].cpu().tolist()] if self.n else []


# Tensors keep a leading channel axis: ``(1, npts)`` / ``(1, *cshape)``.


def stage_view(t, cl):
    """The class's slots of a ``(1, npts)`` stage tensor, as ``(1, *sizes)``."""
    return t.as_strided(
        (t.shape[0], *cl.sizes),
        (t.stride(0), *cl.strides),
        t.storage_offset() + cl.offset,
    )


def _grid_view(block, cl, axis=None, start=0, count=0):
    sl = [slice(None)]
    for j, (b, n) in enumerate(zip(cl.starts, cl.sizes)):
        if j == axis:
            sl.append(slice(start, start + cl.step * count, cl.step))
        else:
            sl.append(slice(b, b + cl.step * n, cl.step))
    return block[tuple(sl)]


def _axis_interp(block, cl, a, n_a, s, need_cubic, need_linear):
    """``(cubic, linear)`` f64 interpolations along odd axis ``a``; None if not requested."""
    cnt = cl.sizes[a]
    m, step = 1 + a, cl.step
    n_p1 = min(cnt, slice_count(n_a, 2 * s, 2 * s))  # targets with +s
    n_p3 = min(n_p1, slice_count(n_a, 4 * s, 2 * s))  # ... and +3s
    sizes = (block.shape[0], *cl.sizes)
    kw = {"dtype": torch.float64, "device": block.device}
    out_c = torch.empty(sizes, **kw) if need_cubic else None
    out_l = torch.empty(sizes, **kw) if need_linear and cnt != n_p1 else None

    def tap(lo, count, shift):
        return _grid_view(block, cl, a, step * (lo + shift), count).double()

    if n_p1:
        m1, p1 = tap(0, n_p1, 0), tap(0, n_p1, 1)
        lin = 0.5 * (m1 + p1)
        if need_linear:
            if out_l is None:
                out_l = lin
            else:
                out_l.narrow(m, 0, n_p1).copy_(lin)
        if need_cubic:
            if n_p3 > 1:
                out_c.narrow(m, 1, n_p3 - 1).copy_(
                    (
                        -tap(1, n_p3 - 1, -1)
                        + 9 * m1.narrow(m, 1, n_p3 - 1)
                        + 9 * p1.narrow(m, 1, n_p3 - 1)
                        - tap(1, n_p3 - 1, 2)
                    )
                    / 16.0
                )
            head = out_c.narrow(m, 0, 1)
            if n_p3:
                head.copy_(
                    (3 * m1.narrow(m, 0, 1) + 6 * p1.narrow(m, 0, 1) - tap(0, 1, 2))
                    / 8.0
                )
            else:
                head.copy_(lin.narrow(m, 0, 1))
            t0 = max(n_p3, 1)
            if t0 < n_p1:
                k = n_p1 - t0
                out_c.narrow(m, t0, k).copy_(
                    (-tap(t0, k, -1) + 6 * m1.narrow(m, t0, k) + 3 * p1.narrow(m, t0, k))
                    / 8.0
                )
    if cnt > n_p1:
        k = cnt - n_p1
        near = tap(n_p1, k, 0)
        if n_p1:
            near = 1.5 * near - 0.5 * tap(n_p1, k, -1)
        for out in (out_c, out_l):
            if out is not None:
                out.narrow(m, n_p1, k).copy_(near)
    return out_c, out_l


def _class_preds(block, cl, cshape, s, center, kinds):
    """``{kind: (1, *sizes) f64}`` candidates of one class; ``center`` 0 averages
    the odd axes' cubics, 1 uses the first odd axis."""
    axes = cl.axes
    first, last = axes[0], axes[-1]
    want_c: set = set()
    if 1 in kinds:
        want_c = set(axes) if center == 0 else {first}
    want_l = set()
    if 2 in kinds:
        want_l.add(first)
    if 3 in kinds:
        want_l.add(last)
    res: dict = {}
    for a in sorted(want_c | want_l):
        cub, lin = _axis_interp(
            block, cl, a, cshape[a], s, a in want_c, a in want_l
        )
        if a == first and 2 in kinds:
            res[2] = lin
        if a == last and 3 in kinds:
            res[3] = lin
        if a in want_c:
            res[1] = cub if 1 not in res else res[1] + cub
    if 1 in kinds and center == 0 and len(want_c) > 1:
        res[1] = res[1] / len(want_c)
    return res


def stage_interps(recon_t, geom, s, kinds):
    """Gate candidates ``{kind: (1, npts) f32}`` of stage ``s`` of a chunk."""
    lay = geom.layouts[s]
    block = recon_t[(slice(None), *geom.sls)]
    out = {
        k: torch.empty(
            (recon_t.shape[0], lay.size), dtype=torch.float32, device=recon_t.device
        )
        for k in kinds
    }
    for cl in lay.classes:
        if cl.size == 0:
            continue
        res = _class_preds(block, cl, geom.cshape, lay.stride, geom.center, kinds)
        for k, v in res.items():
            stage_view(out[k], cl).copy_(v)
    return out


def _laplace_bits_t(absr, b, eb, radius):
    """Per-point bits of residuals ``absr`` under a Laplace of scale ``b``."""
    b = _gate_quantized_scales(b, eb)
    k = torch.round(absr.double().abs() / (2 * eb))
    p = torch.where(
        k == 0,
        -torch.expm1(-eb / b),
        0.5 * torch.exp(-((2 * k - 1) * eb / b)) * -torch.expm1(-2 * eb / b),
    )
    regular = (-torch.log2(p)).clamp_max(24.0)
    return torch.where(k >= radius, torch.full_like(regular, 56.0), regular)


_GATE_CONST_CACHE: dict = {}

_GATE_TABLES: dict = {}


def _gate_consts(dev):
    c = _GATE_CONST_CACHE.get(dev)
    if c is None:
        GTf = torch.tensor(_GATE_T, dtype=torch.float64, device=dev)
        c = (
            GTf.to(torch.int64),
            torch.tensor(_GATE_SHIFTS, dtype=torch.int64, device=dev),
            torch.exp2(GTf),
        )
        _GATE_CONST_CACHE[dev] = c
    return c


def gate_tables(dev, eb: float):
    """Cached device tables ``(thresholds, grid, [eb, 2 eb])`` of one eb."""
    key = (str(dev), float(eb))
    hit = _GATE_TABLES.get(key)
    if hit is None:
        prepare_gate_scale_tables(dev, [eb])
        hit = _GATE_TABLES[key]
    return hit


def _gate_quantized_scales(scale, eb: float):
    thresholds, grid, _ebc = gate_tables(scale.device, eb)
    level = torch.bucketize(scale.float(), thresholds, right=True)
    return grid[level]


def _gate_scale_thresholds(eb: float) -> tuple[np.ndarray, float, float]:
    """``(thresholds, log_lo, log_step)``; ``thresholds[i]`` is the smallest
    float32 whose ``scale_to_level`` level is ``>= i + 1``."""
    lo_f = float(eb) / SCALE_LO_DIV
    hi_f = float(eb) * SCALE_HI_MULT
    log_lo = np.log(lo_f)
    log_step = (np.log(hi_f) - log_lo) / 63.0
    targets = np.arange(1, 64)
    lo_bits = np.zeros(63, dtype=np.uint32)
    hi_bit = np.asarray(np.float32(hi_f)).view(np.uint32)
    hi_bits = np.full(63, hi_bit, dtype=np.uint32)
    while np.any(lo_bits < hi_bits):
        mid = lo_bits + (hi_bits - lo_bits) // 2
        values = mid.view(np.float32).astype(np.float64)
        level = np.rint(
            (np.log(np.clip(values, lo_f, hi_f)) - log_lo) / log_step
        )
        upper = level >= targets
        hi_bits = np.where(upper, mid, hi_bits).astype(np.uint32)
        lo_bits = np.where(upper, lo_bits, mid + 1).astype(np.uint32)
    return np.ascontiguousarray(lo_bits.view(np.float32)), log_lo, log_step


def prepare_gate_scale_tables(device, ebs) -> None:
    """Upload the missing `gate_tables` of ``ebs`` in one batch."""
    missing = []
    seen = set()
    for eb in ebs:
        eb = float(eb)
        key = (str(device), eb)
        if key not in _GATE_TABLES and eb not in seen:
            missing.append(eb)
            seen.add(eb)
    if not missing:
        return
    host = [_gate_scale_thresholds(eb) for eb in missing]
    thresholds = torch.from_numpy(np.stack([x[0] for x in host])).to(device)
    log_lo = torch.tensor([x[1] for x in host], dtype=torch.float64, device=device)
    log_step = torch.tensor([x[2] for x in host], dtype=torch.float64, device=device)
    levels = torch.arange(64, dtype=torch.float64, device=device)
    grids = torch.exp(log_lo[:, None] + log_step[:, None] * levels)
    ebcs = torch.tensor(
        [[eb, 2 * eb] for eb in missing], dtype=torch.float64, device=device
    )
    for i, eb in enumerate(missing):
        _GATE_TABLES[(str(device), eb)] = (thresholds[i], grids[i], ebcs[i])


def gate_select_t(cvals, p, ips, b, eb, radius=DEFAULT_RADIUS):
    """Cheapest gate setting of one stage as 0-d int64 device tensors
    ``(kind, dir, T, shift)``; kind ``k > 0`` is ``ips[k - 1]``; ``dir`` 0 gates
    ``b < eb * 2**T``, 1 ``b >= eb * 2**T``. No host sync."""
    r_g = (cvals - p).abs()
    r_is = tuple((cvals - ip).abs() for ip in ips)
    A = torch.stack([r_g] + [r for r in r_is for _ in _GATE_SHIFTS])  # (R, C, n)
    Bb = torch.stack(
        [b] + [b * 2.0**-sh for _ in r_is for sh in _GATE_SHIFTS]
    ).unsqueeze(1)  # (R, 1, n)
    W = _laplace_bits_t(A, Bb, eb, radius).sum(1)  # (R, n)
    return _gate_choose(W, b, eb, len(r_is))


# Rate sums are int64 multiples of 2**-_GATE_FX_BITS bits so kernel atomics match.
_GATE_FX_BITS = 24


def _gate_choose(W, b, eb, n_cand):
    """Cheapest (side, candidate, shift, T) from ``(1 + 4 * n_cand, n)`` rate
    rows, first on ties, if below the model alone; any NaN keeps the gate off."""
    dev = b.device
    GTi, SHi, GT2 = _gate_consts(dev)
    nb = _GATE_T.size + 1
    bucket = torch.bucketize(b.double(), eb * GT2)
    bad = torch.isnan(W).any()
    fx = torch.round(torch.nan_to_num(W, nan=0.0) * float(1 << _GATE_FX_BITS))
    bins = torch.zeros((W.shape[0], nb), dtype=torch.int64, device=dev)
    bins.index_add_(1, bucket, fx.to(torch.int64))
    nsh = len(_GATE_SHIFTS)
    cums = torch.cumsum(bins, -1)

    base = cums[0]
    tot = base[-1]
    ci = cums[1:]
    low = tot - base[:-1] + ci[:, :-1]
    high = base[:-1] + (ci[:, -1:] - ci[:, :-1])
    costs = torch.cat([low, high])
    mv, fi = costs.reshape(-1).min(0)
    fired = (mv < tot) & ~bad
    ncol = nb - 1
    n_side = n_cand * nsh
    z = torch.zeros((), dtype=torch.int64, device=dev)
    row = fi // ncol
    gate_dir = torch.where(fired, (row >= n_side).to(torch.int64), z)
    side_row = row % n_side
    gate_kind = torch.where(fired, side_row // nsh + 1, z)
    gate_t = torch.where(fired, GTi.index_select(0, (fi % ncol).reshape(1))[0], z)
    gate_sh = torch.where(
        fired, SHi.index_select(0, (side_row % nsh).reshape(1))[0], z
    )
    return gate_kind, gate_dir, gate_t, gate_sh


def gate_apply_t(pred_bi, scale_bi, ip, eb, gate_t, gate_sh, gate_dir):
    """``(pred, coded scale)`` f32 under a `gate_select_t` gate. No host sync."""
    active = gate_t > 0
    below = scale_bi < eb * torch.exp2(gate_t.double())
    m = active & torch.where(gate_dir > 0, ~below, below)
    p = torch.where(m.unsqueeze(0), ip, pred_bi.unsqueeze(0))
    sc = torch.where(
        m, scale_bi * torch.exp2(-gate_sh.double()).to(scale_bi.dtype), scale_bi
    )
    return p.to(torch.float32), sc.to(torch.float32)


def gate_mask_scale(scale_bi, eb, gate_t: int, gate_sh: int, gate_dir: int):
    """``(mask, coded scale)`` of a host-known gate (``gate_t > 0``)."""
    below = scale_bi < eb * (2.0**gate_t)
    m = ~below if gate_dir > 0 else below
    sc = torch.where(m, scale_bi * (2.0**-gate_sh), scale_bi)
    return m, sc.to(torch.float32)


def gate_pred(pred_bi, ip, m):
    return torch.where(m.unsqueeze(0), ip, pred_bi.unsqueeze(0)).to(torch.float32)
