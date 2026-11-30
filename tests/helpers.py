"""Shared test data, oracles and spies."""

import numpy as np
import torch

from latec.entropy import rans


def field(shape, seed=0, dtype=np.float32):
    """Smooth n-D field plus a little noise (integer dtypes: scaled and
    rounded), so the predictors have something to predict."""
    rng = np.random.RandomState(seed)
    grids = np.meshgrid(*[np.linspace(0, 3, n) for n in shape], indexing="ij")
    x = sum(np.sin(g * (i + 1)) for i, g in enumerate(grids)) + 0.05 * rng.randn(*shape)
    if np.dtype(dtype).kind in "iu":
        return np.round(x * 200).astype(dtype)
    return np.asarray(x).astype(dtype)


def interp_axis_ref(flat_field, flat, coords, shape, axis, s, order):
    """SZ3's 1-D interpolation of the points ``flat`` (flat indices, with
    their ``coords``) along ``axis`` at lattice step ``s``, from the C-order
    field ``flat_field``: the numpy oracle of the codec gate's candidates
    (``gnn.gate.stage_interps``). ``order`` "cubic" weighs the four nearest
    same-line samples [-1, 9, 9, -1] / 16, "linear" the two nearest.

    Line ends follow SZ3's ``Interpolators.hpp``: with one far (``+-3s``)
    sample missing, the quadratic through the other three (cubic only); with
    one near (``+-s``) sample missing, ``1.5 b - 0.5 a`` from the two behind
    (``interp_linear1``), or a copy of ``b`` when ``a`` is off the line too."""
    ca, n = coords[axis], shape[axis]
    stride = int(np.prod(shape[axis + 1 :], dtype=np.int64))

    def gather(off):
        t = ca + off
        valid = (t >= 0) & (t < n)
        t = np.clip(t, 0, n - 1)
        return flat_field[flat + (t - ca) * stride].astype(np.float64), valid

    Lm1, vm1 = gather(-s)
    Lp1, vp1 = gather(+s)
    Lm3, vm3 = gather(-3 * s)
    Lp3, vp3 = gather(+3 * s)
    pred = 0.5 * (Lm1 + Lp1)
    if order == "cubic":
        one_far = np.where(
            vp3 & ~vm3,
            (3 * Lm1 + 6 * Lp1 - Lp3) / 8.0,  # interp_quad_1 (leading end)
            np.where(vm3 & ~vp3, (-Lm3 + 6 * Lm1 + 3 * Lp1) / 8.0, pred),  # quad_2
        )
        pred = np.where(vm3 & vp3, (-Lm3 + 9 * Lm1 + 9 * Lp1 - Lp3) / 16.0, one_far)
    left = np.where(vm3, 1.5 * Lm1 - 0.5 * Lm3, Lm1)
    right = np.where(vp3, 1.5 * Lp1 - 0.5 * Lp3, Lp1)
    return np.where(vm1 & vp1, pred, np.where(vm1 & ~vp1, left, right))


def maxerr(y, x):
    """Max abs error in float64 (no rounding of its own)."""
    y = y.numpy() if hasattr(y, "numpy") else np.asarray(y)
    return float(np.abs(y.astype(np.float64) - np.asarray(x).astype(np.float64)).max())


def span(x):
    """``max - min`` of a field as the GNN codec measures it (float32 extremes)."""
    return float(np.float32(np.max(x))) - float(np.float32(np.min(x)))


def capture_recons(monkeypatch):
    """Record every device reconstruction buffer the GNN codec allocates: the
    encoder's (complete once compress returns) and a snapshot of each
    decoder's, taken before ``uncompress`` denormalizes it (in place on CPU)."""
    import latec.gnn.codec as gc

    seen = []
    orig, orig_dec = gc.anchor_recon_device, gc._decompress_chunked

    def spy(*a, **k):
        out = orig(*a, **k)
        seen.append(out)
        return out

    def dec_spy(*a, **k):
        out = orig_dec(*a, **k)
        seen[-1] = seen[-1].detach().clone()
        return out

    monkeypatch.setattr(gc, "anchor_recon_device", spy)
    monkeypatch.setattr(gc, "_decompress_chunked", dec_spy)
    return seen


def scale_grid(eb):
    """The 64 Laplace scales of the rANS level grid at ``eb`` (float32), as
    ``rans.scale_to_level`` quantizes them."""
    from latec.entropy.rans import N_LEVELS, SCALE_HI_MULT, SCALE_LO_DIV

    lo, hi = eb / SCALE_LO_DIV, eb * SCALE_HI_MULT
    return np.exp(np.linspace(np.log(lo), np.log(hi), N_LEVELS)).astype(np.float32)


def stage_kexp(codes, radius):
    """The smallest window holding a stage's codes, as the segment encoder
    sizes it (outlier markers, code 0, always fit)."""
    c = np.asarray(codes, np.int64).ravel()
    peak = np.abs(c[c != 0] - radius).max(initial=-1)
    return 1 if peak < 0 else max(1, int(peak).bit_length())


def stage_symbols(codes, levels64, radius, kexp, shift=0):
    """``(symbols, model rows)`` of a stage: code ``c`` codes as ``c - radius +
    2**kexp`` (0, the outlier marker, stays 0) under row ``clamp(level +
    shift)``, as ``entropy.gpu_rans`` codes it."""
    c = np.asarray(codes, np.int64).ravel()
    syms = np.where(c == 0, 0, c - radius + (1 << kexp))
    rows = np.clip(np.asarray(levels64, np.int64).ravel() + shift, 0, 63)
    return syms, rows


def model_bits(codes, levels64, radius, *, kexp, shape=0, shift=0):
    """A stage's ideal length under its rANS model, ``sum(-log2 p)`` in bits
    (the lcrans stream adds its lane framing)."""
    from latec.entropy.rans import PRECISION, stage_model

    syms, rows = stage_symbols(codes, levels64, radius, kexp, shift)
    m = stage_model(kexp, shape)
    at = m.start[rows] + syms
    freq = (m.cdf[at + 1] - m.cdf[at]).astype(np.float64)
    return float(PRECISION * len(freq) - np.log2(freq).sum())


# --- reference packing of eager geometry for the fused kernels ---------------


def _pack(nb, logd, cos, query_idx, M, sort):
    """``GeomPack`` of dense ``nb``/``logd``; with ``sort`` the points are
    stably sorted by their per-line (+valid, -valid) pattern, the order
    ``triton_gnn.axial_stage_pack`` emits."""
    import torch

    from latec.kernels.triton_gnn import GeomPack

    L = nb.shape[1]
    perm = None
    if sort and M > 1 and L <= 31:
        w = 4 ** torch.arange(L, device=nb.device, dtype=torch.int64)
        key = ((nb[0] >= 0).long() + 2 * (nb[1] >= 0).long()).mul(w[:, None]).sum(0)
        perm = torch.sort(key, stable=True).indices
        nb, logd = nb[:, :, perm], logd[:, :, perm]
    return GeomPack(nb, logd, cos, query_idx, M, perm=perm)


def pack_compact_geom(geom, sort=True):
    """Reference ``triton_gnn.GeomPack`` of a predictor frame's
    ``_CompactGeom`` (frames are built without dense lines), from
    ``geom.message_blocks`` alone: per query tile, the live pairs with
    both-side rows / log-distances (``log2(dist)`` in fp32 rounded to fp16, as
    the eager message pass computes it) and the one-sided subset."""
    import torch

    blocks = geom.message_blocks
    dev = geom.query_idx.device
    L = int(blocks[0].L) if blocks else int(geom.cos.shape[0])
    M = int(geom.M)
    nb = torch.full((2, L, M), -1, dtype=torch.int32, device=dev)
    logd = torch.zeros((2, L, M), dtype=torch.float16, device=dev)
    m0 = 0
    for blk in blocks:
        m = int(blk.M)
        if blk.n_live:
            live = blk.live_idx
            vp = torch.ones_like(live, dtype=torch.bool)
            vn = torch.ones_like(vp)
            if blk.n_side:
                vp[blk.side_idx] = blk.side_positive
                vn[blk.side_idx] = ~blk.side_positive
            li, pt = live // m, live % m + m0
            nb[0, li, pt] = torch.where(vp, blk.ip, -1).to(torch.int32)
            nb[1, li, pt] = torch.where(vn, blk.in_, -1).to(torch.int32)
            logd[0, li, pt] = torch.where(vp, blk.logdp, 0.0).to(torch.float16)
            logd[1, li, pt] = torch.where(vn, blk.logdn, 0.0).to(torch.float16)
        m0 += m
    return _pack(nb, logd, geom.cos, geom.query_idx, M, sort)


def clear_model_cache() -> None:
    """Drop every cached rANS model (tests that measure construction cost)."""
    with rans._model_lock:
        rans._models.clear()
        rans._model_sizes.clear()
        rans._model_bytes = 0


def stage_pairs(codes, levels, radius: int, kexp: int):
    """The stage's distinct (level, symbol) pairs, ascending, and their counts.

    ``codes`` are full-alphabet codes, 0 marking an outlier. A code's symbol is
    ``code - radius + 2**kexp``; an outlier's is 0."""
    codes = np.asarray(codes, np.int64).ravel()
    levels = np.asarray(levels, np.int64).ravel()
    if codes.shape != levels.shape:
        raise ValueError("codes and levels must have the same flattened length")
    if levels.size and not 0 <= levels.min() <= levels.max() < rans.N_LEVELS:
        raise ValueError("scale level exceeds the model's level count")
    a = 2 << int(kexp)
    sym = np.where(codes == 0, 0, codes - radius + (a >> 1))
    if np.any((codes != 0) & ((sym < 1) | (sym >= a))):
        raise ValueError("code outside the narrowed rANS alphabet")
    key, cnt = np.unique(levels * a + sym, return_counts=True)
    return key // a, key % a, cnt


def choose_model(
    codes: np.ndarray, levels64: np.ndarray, radius: int, kexp: int
) -> tuple[int, int]:
    """One stage's ``(shape, shift)``; see ``rans.choose_models``."""
    pairs = [torch.from_numpy(a) for a in stage_pairs(codes, levels64, radius, kexp)]
    (shape,), (shift,) = rans.choose_models(*pairs, [len(pairs[0])], [int(kexp)])
    return shape, shift
