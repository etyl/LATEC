"""Dyadic coarse-to-fine schedule: anchors, then per level ``2 * ndim - 1`` sub-stages
(one per single odd axis, then one per odd-axis count 2..ndim)."""

from __future__ import annotations

import itertools

import numpy as np


def _combo_slices(axes: tuple[int, ...], s: int, ndim: int) -> tuple[slice, ...]:
    """Points at odd multiples of ``s`` on exactly ``axes``, multiples of ``2s`` elsewhere."""
    return tuple(
        slice(s, None, 2 * s) if j in axes else slice(0, None, 2 * s)
        for j in range(ndim)
    )


def _check_schedule(ndim: int, levels: int, anchor_stride: int) -> None:
    if ndim < 1:
        raise ValueError("shape must have at least one axis")
    if levels < 1:
        raise ValueError("levels must be >= 1")
    if anchor_stride < 2 or anchor_stride & (anchor_stride - 1):
        raise ValueError("anchor_stride must be a power of two >= 2")
    if (1 << levels) < anchor_stride:
        raise ValueError(
            f"levels={levels} too small for anchor_stride="
            f"{anchor_stride}: need levels >= log2(anchor_stride) = "
            f"{anchor_stride.bit_length() - 1} to densify to stride 1"
        )


def check_plan(
    shape: tuple[int, ...], levels: int, anchor_stride: int
) -> tuple[int, ...]:
    """Validate schedule parameters and return the normalized shape."""
    shape = tuple(int(n) for n in shape)
    _check_schedule(len(shape), levels, anchor_stride)
    return shape


def iter_stage_plan(shape: tuple[int, ...], levels: int, anchor_stride: int):
    """Yield sub-stages in coding order as ``(full-shape bool mask, stride, axes)``.

    ``axes``: ``()`` for anchors, ``(axis,)`` for single-odd-axis, ``range(ndim)`` otherwise.
    Levels past ``log2(anchor_stride)`` repeat stride 1 and are empty."""
    shape = check_plan(shape, levels, anchor_stride)
    ndim = len(shape)
    covered = np.zeros(shape, bool)

    anchor = np.zeros(shape, bool)
    anchor[tuple(slice(0, None, anchor_stride) for _ in range(ndim))] = True
    covered |= anchor
    yield (anchor, anchor_stride, ())
    del anchor

    for k in range(1, levels + 1):
        s = max(anchor_stride >> k, 1)
        # Ascending odd-axis count, so neighbours along odd axes are decoded first.
        for axis in range(ndim):
            mask = np.zeros(shape, bool)
            mask[_combo_slices((axis,), s, ndim)] = True
            mask &= ~covered
            covered |= mask
            yield (mask, s, (axis,))
            del mask

        for w in range(2, ndim + 1):
            mask = np.zeros(shape, bool)
            for axes in itertools.combinations(range(ndim), w):
                mask[_combo_slices(axes, s, ndim)] = True
            mask &= ~covered
            covered |= mask
            yield (mask, s, tuple(range(ndim)))
            del mask


def row_major_strides(shape) -> np.ndarray:
    return np.cumprod((1,) + tuple(shape)[:0:-1])[::-1].astype(np.int64)


def n_stages(ndim: int, levels: int) -> int:
    return 1 + levels * (2 * ndim - 1)


def gate_center(ndim: int) -> int:
    """Gate cubic rule: 0 (rank <= 3) averages all odd axes, 1 uses the first odd axis."""
    return 1 if ndim >= 4 else 0


def slice_count(n: int, start: int, step: int) -> int:
    """Number of indices ``start::step`` selects from an axis of extent ``n``."""
    return 0 if n <= start else (n - start + step - 1) // step


def stage_masks(
    shape: tuple[int, ...], levels: int, anchor_stride: int
) -> list[np.ndarray]:
    """Every ``iter_stage_plan`` mask, as a list."""
    return [mask for mask, _, _ in iter_stage_plan(shape, levels, anchor_stride)]


def stage_strides(ndim: int, levels: int, anchor_stride: int) -> list[int]:
    """Per-stage lattice stride, in schedule order."""
    _check_schedule(ndim, levels, anchor_stride)
    per_level = 2 * ndim - 1
    strides = [anchor_stride]
    for k in range(1, levels + 1):
        strides += [max(anchor_stride >> k, 1)] * per_level
    return strides


def point_levels(
    coords: "list[np.ndarray] | tuple[np.ndarray, ...]",
    levels: int,
    anchor_stride: int,
) -> np.ndarray:
    """Level (int8) of the stage revealing each point; ``coords`` is one int array per axis."""
    coords = [np.asarray(c, np.int64) for c in coords]
    out = np.full(coords[0].shape, levels, np.int8)
    anchor = np.ones(coords[0].shape, bool)
    for c in coords:
        anchor &= (c % anchor_stride) == 0
    for k in range(levels - 1, 0, -1):
        s = max(anchor_stride >> k, 1)
        on = np.ones(coords[0].shape, bool)
        for c in coords:
            on &= (c % s) == 0
        out[on] = k
    out[anchor] = 0
    return out


def stage_ebs(
    ndim: int, levels: int, anchor_stride: int, eb: float, eb_ratio: float
) -> list[float]:
    """Per-stage bound ``eb * eb_ratio ** log2(stride / finest stride)``, in schedule order."""
    strides = stage_strides(ndim, levels, anchor_stride)
    finest = min(strides)
    return [eb * eb_ratio ** np.log2(stride / finest) for stride in strides]


# A sub-stage is a union of parity classes, each a strided view of the grid and of the
# stage array (flat grid order).


class ClassLayout:
    """One parity class: ``starts``/``step``/``sizes`` address the grid, ``offset``/``strides``
    the stage array; ``parity[j]`` is 1 on its odd (interpolated) ``axes``."""

    __slots__ = ("parity", "axes", "starts", "step", "sizes", "strides", "offset")

    def __init__(self, parity, starts, step, sizes, strides, offset):
        self.parity = parity
        self.axes = tuple(j for j, p in enumerate(parity) if p)
        self.starts, self.step, self.sizes = starts, step, sizes
        self.strides, self.offset = strides, offset

    @property
    def size(self) -> int:
        return int(np.prod(self.sizes)) if self.sizes else 1

    def slices(self, origins=None) -> tuple[slice, ...]:
        """Grid slices of this class, optionally shifted by ``origins``."""
        if origins is None:
            return tuple(
                slice(b, b + self.step * n, self.step)
                for b, n in zip(self.starts, self.sizes)
            )
        return tuple(
            slice(o + b, o + b + self.step * n, self.step)
            for o, b, n in zip(origins, self.starts, self.sizes)
        )


class StageLayout:
    """A sub-stage as its parity classes plus the schedule metadata."""

    __slots__ = ("stride", "weight", "axes", "classes", "size")

    def __init__(self, stride, weight, axes, classes, size):
        self.stride, self.weight, self.axes = stride, weight, axes
        self.classes, self.size = classes, size


def _single_class(parity, starts, step, sizes):
    strides = [1] * len(sizes)
    for j in range(len(sizes) - 2, -1, -1):
        strides[j] = strides[j + 1] * sizes[j + 1]
    return ClassLayout(parity, tuple(starts), step, tuple(sizes), tuple(strides), 0)


def _fused_classes(shape, s, weight, low_axes):
    """``(classes, size)`` of the weight-``weight`` sub-stage at step ``s``."""
    ndim = len(shape)
    lo, cnt = [], []
    for j, n in enumerate(shape):
        base = 2 * s if j in low_axes else 0
        lo.append((1 if j in low_axes else 0, 0))
        cnt.append((slice_count(n, base, 2 * s), slice_count(n, s, 2 * s)))
    # F[j][r]: stage points in axes j.. with r odd axes left; G: same with axis j fixed.
    F = [[0] * (weight + 1) for _ in range(ndim + 1)]
    F[ndim][0] = 1
    G = [[0] * (weight + 1) for _ in range(ndim + 1)]
    for j in range(ndim - 1, -1, -1):
        for r in range(weight + 1):
            odd = F[j + 1][r - 1] if r else 0
            F[j][r] = cnt[j][0] * F[j + 1][r] + cnt[j][1] * odd
            G[j][r] = F[j + 1][r] + odd
    out = []
    for combo in itertools.combinations(range(ndim), weight):
        parity = tuple(1 if j in combo else 0 for j in range(ndim))
        starts, sizes, strides = [], [], []
        offset, r = 0, weight
        for j, p in enumerate(parity):
            strides.append(G[j][r])
            starts.append(s if p else (2 * s if j in low_axes else 0))
            sizes.append(cnt[j][p])
            offset += lo[j][p] * G[j][r]
            if j in low_axes:
                if not p:
                    offset -= F[j + 1][r]
            elif p:
                offset += F[j + 1][r]
            r -= p
        out.append(
            ClassLayout(parity, tuple(starts), 2 * s, tuple(sizes), tuple(strides), offset)
        )
    return out, F[0][weight]


def stage_layouts(
    shape: tuple[int, ...],
    levels: int,
    anchor_stride: int,
    low_axes: tuple[int, ...] = (),
) -> list[StageLayout]:
    """The schedule as class layouts, points in the masks' ``flatnonzero`` order.

    ``low_axes`` drop their coordinate-0 hyperplane (a chunk's low face, coded by its neighbour).
    """
    shape = check_plan(shape, levels, anchor_stride)
    ndim = len(shape)
    low_axes = tuple(sorted(set(low_axes)))
    zero = tuple(0 for _ in range(ndim))
    anchor_starts = [anchor_stride if j in low_axes else 0 for j in range(ndim)]
    out = [
        StageLayout(
            anchor_stride,
            0,
            (),
            [
                _single_class(
                    zero,
                    anchor_starts,
                    anchor_stride,
                    [slice_count(n, b, anchor_stride) for n, b in zip(shape, anchor_starts)],
                )
            ],
            0,
        )
    ]
    out[0].size = out[0].classes[0].size
    prev_s = None
    for k in range(1, levels + 1):
        s = max(anchor_stride >> k, 1)
        if s == prev_s:  # repeated stride 1: empty
            out += [StageLayout(s, w, (), [], 0) for w in [1] * ndim + list(range(2, ndim + 1))]
            continue
        prev_s = s
        for axis in range(ndim):
            parity = tuple(1 if j == axis else 0 for j in range(ndim))
            starts = [
                s if j == axis else (2 * s if j in low_axes else 0) for j in range(ndim)
            ]
            sizes = [slice_count(n, b, 2 * s) for n, b in zip(shape, starts)]
            cl = _single_class(parity, starts, 2 * s, sizes)
            out.append(StageLayout(s, 1, (axis,), [cl], cl.size))
        for w in range(2, ndim + 1):
            classes, size = _fused_classes(shape, s, w, low_axes)
            out.append(StageLayout(s, w, tuple(range(ndim)), classes, size))
    return out
