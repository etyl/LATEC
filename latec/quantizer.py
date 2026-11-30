"""Residual quantization: code 0 is an outlier (float32 value kept in scan order),
else code = round((x - pred) / (2*eb)) + radius, in [1, 2*radius)."""

from __future__ import annotations

import numpy as np

DEFAULT_RADIUS = 1 << 15

_TILE = 1 << 20


def quantize(
    x: np.ndarray,
    pred: np.ndarray,
    eb: float,
    radius: int = DEFAULT_RADIUS,
    round_output: tuple[float, float, str] | None = None,
    x_raw: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Quantize ``x`` against ``pred``; returns ``(uint32 codes, float32 outlier values)``.

    A code is kept only if the decoder's output meets ``|x - recon| <= float32(eb)`` or, with
    ``round_output=(span, offset, kind)`` and ``x_raw`` (source minus offset, float64),
    ``|x_raw - (cast_output(recon, ...) - offset)| <= eb * span``.
    """
    if eb <= 0:
        raise ValueError(f"error bound must be > 0, got {eb}")
    x = np.asarray(x, dtype=np.float32).ravel()
    pred = np.asarray(pred, dtype=np.float32).ravel()
    if x.shape != pred.shape:
        raise ValueError(f"shape mismatch: x {x.shape} vs pred {pred.shape}")
    exact = round_output is not None
    if exact:
        if x_raw is None:
            raise ValueError("a (span, offset, kind) round_output needs x_raw")
        x_raw = np.asarray(x_raw, dtype=np.float64).ravel()
        span, offset, kind = round_output
        eb_raw = np.float64(eb) * np.float64(span)

    w = np.float64(2.0 * eb)
    codes = np.empty(len(x), np.uint32)
    parts = []
    for a in range(0, len(x), _TILE):
        b = min(a + _TILE, len(x))
        xt, pt = x[a:b], pred[a:b]
        q = np.rint((xt.astype(np.float64) - pt.astype(np.float64)) / w).astype(
            np.int64
        )

        in_range = np.abs(q) < radius
        block = np.where(in_range, q + radius, 0).astype(np.uint32)

        # Decoder's arithmetic; violators become outliers.
        recon = _recon_from_codes(pt, block, eb, radius)
        if exact:
            out = cast_output(recon, span, offset, kind)
            ok = in_range & (np.abs(x_raw[a:b] - (out - offset)) <= eb_raw)
            block[~ok] = 0
            codes[a:b] = block
            parts.append(xt[block == 0].copy())
            continue
        ok = in_range & (np.abs(xt - recon) <= np.float32(eb))
        block[~ok] = 0
        codes[a:b] = block
        parts.append(xt[block == 0].copy())
    outlier_vals = (
        parts[0] if len(parts) == 1 else np.concatenate(parts) if parts else
        np.empty(0, np.float32)
    )
    return codes, outlier_vals


def cast_output(
    recon: np.ndarray, span: float, offset: float, kind: str
) -> np.ndarray:
    """Decoder output in raw units, as float64; shared by encoder and decoder.

    "int": ``rint(recon * span + offset)``, unclipped; "f16": ``float16(float32(...))``."""
    v = np.asarray(recon).astype(np.float64) * np.float64(span) + np.float64(offset)
    if kind == "int":
        return np.rint(v)
    if kind == "f16":
        with np.errstate(over="ignore"):
            return v.astype(np.float32).astype(np.float16).astype(np.float64)
    raise ValueError(f"unknown output kind {kind!r}")


def dequantize(
    pred: np.ndarray,
    codes: np.ndarray,
    outlier_vals: np.ndarray,
    eb: float,
    radius: int = DEFAULT_RADIUS,
) -> np.ndarray:
    """Float32 values from codes and outliers; ValueError on an outlier count mismatch."""
    pred = np.asarray(pred, dtype=np.float32).ravel()
    codes = np.asarray(codes, dtype=np.uint32).ravel()
    recon = np.empty(len(pred), np.float32)
    for a in range(0, len(pred), _TILE):
        b = min(a + _TILE, len(pred))
        recon[a:b] = _recon_from_codes(pred[a:b], codes[a:b], eb, radius)
    is_outlier = codes == 0
    n_out = int(np.count_nonzero(is_outlier))
    if n_out != len(outlier_vals):
        raise ValueError(
            f"outlier count mismatch: {n_out} zeros vs {len(outlier_vals)} values"
        )
    recon[is_outlier] = np.asarray(outlier_vals, dtype=np.float32)
    return recon


def _recon_from_codes(
    pred: np.ndarray, codes: np.ndarray, eb: float, radius: int
) -> np.ndarray:
    """``pred + 2*eb*(code - radius)`` in float64, rounded to float32; shared by both sides."""
    q = codes.astype(np.int64) - radius
    return (pred.astype(np.float64) + np.float64(2.0 * eb) * q).astype(np.float32)
