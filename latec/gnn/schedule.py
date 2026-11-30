"""Coding schedule of the GNN codec: depth, per-stage error bounds, chunk edges,
anchors and per-chunk stage layouts. The decoder rebuilds it from the header."""

from __future__ import annotations

import operator

import numpy as np

from ..levels import gate_center, row_major_strides, stage_layouts


_AUTO_CHUNK_THRESHOLD = 1 << 21

_RANK_LEVELS = {2: 8, 3: 7, 4: 5, 5: 4}


def auto_levels(shape: tuple[int, ...]) -> int:
    """Depth for ``levels="auto"``; capped so ``2**levels <= max(shape) / 2``, >= 1."""
    ndim = len(shape)
    if ndim in _RANK_LEVELS:
        rank_levels = _RANK_LEVELS[ndim]
    else:
        budget_log2 = _AUTO_CHUNK_THRESHOLD.bit_length() - 1
        rank_levels = budget_log2 // ndim
    max_axis = int(max(shape))
    size_cap = max(1, (max_axis.bit_length() - 1) - 1)
    return max(1, min(rank_levels, size_cap))


_GNN_EB_COARSE_FACTOR = 0.9

_GNN_EB_COARSE_SMOOTH = 0.5
_SMOOTH_FRAC = 0.9
_SMOOTH_BLOCKS = 16
_FLAT_RESIDUAL = 1e-7


def per_step_eb_ratio(coarse_factor: float, levels: int) -> float:
    if levels <= 1:
        return 1.0
    return float(coarse_factor) ** (1.0 / (levels - 1))


def auto_coarse_factor(values: np.ndarray, span: float, eb: float) -> float:
    """Coarsest-level bound factor: 0.5 on smooth data, else 0.9."""
    if _smooth_fraction(values, span, eb) > _SMOOTH_FRAC:
        return _GNN_EB_COARSE_SMOOTH
    return _GNN_EB_COARSE_FACTOR


def _smooth_fraction(values: np.ndarray, span: float, eb: float) -> float:
    ndim = values.ndim
    edge = max(7, int(round(33 ** (3 / ndim))))
    rng = np.random.default_rng(0)
    tol = eb * span
    flat = _FLAT_RESIDUAL * span
    below = total = sampled = 0
    for _ in range(_SMOOTH_BLOCKS):
        sl = []
        for n in values.shape:
            e = min(edge, int(n))
            o = int(rng.integers(0, int(n) - e + 1))
            sl.append(slice(o, o + e))
        block = np.asarray(values[tuple(sl)], dtype=np.float64)
        for ax in range(ndim):
            n = block.shape[ax]
            if n < 7:
                continue
            t = np.moveaxis(block, ax, 0)
            i = np.arange(3, n - 3, 2)
            pred = (9.0 * (t[i - 1] + t[i + 1]) - (t[i - 3] + t[i + 3])) / 16.0
            r = np.abs(t[i] - pred)
            r = r[r > flat]
            below += int(np.count_nonzero(r < tol))
            total += r.size
            sampled += 1
    if not sampled:
        return 0.0
    return below / total if total else 1.0


def chunk_edges(
    shape: tuple[int, ...],
    anchor_stride: int,
    cs: int | tuple[int, ...] | None,
) -> tuple[int, ...]:
    """Chunk edges, one per axis, for ``chunk_size`` ``cs`` (None: automatic).
    Explicit edges must be positive multiples of ``anchor_stride`` (ValueError)."""
    if cs is None:
        if int(np.prod(shape)) <= _AUTO_CHUNK_THRESHOLD:
            return tuple(-(-n // anchor_stride) * anchor_stride for n in shape)
        return auto_chunk_edges(shape, anchor_stride)
    edges = _chunk_ints(cs, len(shape))
    if len(edges) != len(shape):
        raise ValueError(
            f"chunk_size must be an int or one entry per axis: got {cs!r} "
            f"for shape {tuple(shape)}"
        )
    for e in edges:
        if e < anchor_stride or e % anchor_stride:
            raise ValueError(
                f"chunk_size edges must be positive multiples of the anchor "
                f"stride 2**levels = {anchor_stride}, got {edges} (the levels "
                f"argument sets the stride)"
            )
    return edges


def _chunk_ints(cs, ndim: int) -> tuple[int, ...]:
    try:
        items = (cs,) * ndim if np.isscalar(cs) else tuple(cs)
        if any(isinstance(e, (bool, np.bool_)) for e in items):
            raise TypeError
        return tuple(operator.index(e) for e in items)
    except TypeError:
        raise TypeError(
            f"chunk_size must be an int or a tuple of ints, got {cs!r}"
        ) from None


def auto_chunk_edges(shape: tuple[int, ...], stride: int) -> tuple[int, ...]:
    """Near-isotropic chunk edges (multiples of ``stride``) for a budget of
    ``_AUTO_CHUNK_THRESHOLD`` points."""
    target = _AUTO_CHUNK_THRESHOLD
    ndim = len(shape)
    fixed = 1
    remaining = ndim
    full_axes: set[int] = set()
    for axis in sorted(range(ndim), key=shape.__getitem__):
        if int(shape[axis]) ** remaining * fixed > target:
            break
        full_axes.add(axis)
        fixed *= int(shape[axis])
        remaining -= 1
        if not remaining:
            break
    free_edge = _iroot(target // fixed, remaining) if remaining else 0
    edges = [
        max(stride, -(-n // stride) * stride)
        if axis in full_axes
        else max(stride, free_edge // stride * stride)
        for axis, n in enumerate(shape)
    ]

    def extent(axis: int, edge: int) -> int:
        return min(edge, int(shape[axis]))

    points = int(np.prod([extent(a, e) for a, e in enumerate(edges)]))
    while True:
        best = None
        for axis in range(ndim):
            if axis in full_axes:
                continue
            n, edge = int(shape[axis]), edges[axis]
            count = -(-n // edge)
            if count <= 1:
                continue
            grown = -(-(-(-n // (count - 1))) // stride) * stride
            if -(-n // grown) >= count:
                continue
            grown_points = points // extent(axis, edge) * extent(axis, grown)
            if grown_points > target:
                continue
            cand = (grown_points, edge, axis, grown)
            if best is None or cand < best:
                best = cand
        if best is None:
            break
        points, _edge, axis, edges[axis] = best
    return tuple(edges)


def _iroot(value: int, k: int) -> int:
    """Largest integer ``e >= 0`` with ``e**k <= value``, exact."""
    value, k = int(value), int(k)
    if value <= 0:
        return 0
    e = int(round(value ** (1.0 / k)))
    while e > 0 and e**k > value:
        e -= 1
    while (e + 1) ** k <= value:
        e += 1
    return e


def anchor_axes(shape: tuple[int, ...], stride: int) -> list[np.ndarray]:
    """Per-axis anchor coordinates; the anchor set is their ``np.ix_`` product."""
    return [np.arange(0, n, stride) for n in shape]


def anchor_flat_indices(axes, shape) -> np.ndarray:
    """Flat C-order int64 indices of the anchor set ``axes``, in ``np.ix_`` order."""
    strides = row_major_strides(shape)
    idx = np.zeros(1, np.int64)
    for axis, st in zip(axes, strides):
        idx = (idx[:, None] + axis.astype(np.int64) * st).reshape(-1)
    return idx


class ChunkGeom:
    """One chunk's schedule as strided stage layouts.

    ``layouts``: coded stages (without ``low_axes`` faces); ``full_layouts``: the
    stages the model predicts over (same object when ``low_axes`` is empty).
    """

    __slots__ = (
        "cshape", "sls", "origins", "layouts", "full_layouts", "counts",
        "full_counts", "center", "key",
    )

    def __init__(self, cshape, sls, levels, stride, low_axes=()):
        self.cshape = cshape
        self.sls = tuple(sls)
        self.origins = tuple(sl.start for sl in sls)
        (self.key, self.layouts, self.full_layouts, self.counts,
         self.full_counts) = _chunk_layouts(cshape, levels, stride, low_axes)
        self.center = gate_center(len(cshape))


def chunk_geom(predictor, ci) -> ChunkGeom:
    """Schedule of chunk ``ci`` of the predictor's current tensor."""
    sls = predictor.chunk_slices(ci)
    return ChunkGeom(
        tuple(sl.stop - sl.start for sl in sls), sls, predictor.levels,
        predictor.anchor_stride, predictor.low_axes(ci),
    )


_LAYOUT_CACHE: dict = {}


def _chunk_layouts(cshape, levels, stride, low_axes):
    """Memoised ``(key, layouts, full_layouts, counts, full_counts)``; the cached
    layouts are shared and must not be mutated."""
    key = (tuple(int(n) for n in cshape), int(levels), int(stride),
           tuple(sorted(set(low_axes))))
    hit = _LAYOUT_CACHE.get(key)
    if hit is None:
        layouts = stage_layouts(cshape, levels, stride, low_axes)
        full = stage_layouts(cshape, levels, stride) if low_axes else layouts
        if len(_LAYOUT_CACHE) >= 1024:
            _LAYOUT_CACHE.clear()
        hit = _LAYOUT_CACHE[key] = (
            key, layouts, full, [lay.size for lay in layouts],
            [lay.size for lay in full],
        )
    return hit
