"""Per-chunk-stage coding: `StageEncoder`, `StageDecoder`, anchor stage, normalization.

Torch helpers are bit-identical fallbacks for the Triton kernels.
"""

from __future__ import annotations

import numpy as np
import torch

from ..entropy.rans import SCALE_HI_MULT, scale_to_level
from ..kernels import gate_kernels as _gk
from ..kernels import stage_kernels as _sk
from ..quantizer import dequantize, quantize
from .gate import (
    GateWords,
    gate_apply_t,
    gate_fields,
    gate_mask_scale,
    gate_pred,
    gate_select_t,
    gate_tables,
    gate_word,
    stage_interps,
    stage_view,
)
from .geometry import to_device_async
from .schedule import anchor_flat_indices


_OUTPUT_BLOCK = 1 << 22


def output_kind(dtype: np.dtype) -> str | None:
    """Exact-checked output cast: "int" for int/bool, "f16" for sub-float32 floats, else None."""
    dtype = np.dtype(dtype)
    if dtype.kind in "biu":
        return "int"
    if dtype.kind == "f" and dtype.itemsize < 4:
        return "f16"
    return None


def output_from_device(
    recon: torch.Tensor,
    vmin: float,
    vmax: float,
    dtype: np.dtype,
    block: int = _OUTPUT_BLOCK,
) -> np.ndarray:
    """Denormalize float32 ``recon`` into a fresh flat host array of ``dtype``.

    float64 ``recon * span + vmin``, one rounding to ``dtype``; must match
    ``quantizer.cast_output``."""
    dtype = np.dtype(dtype)
    kind = output_kind(dtype)
    flat = recon.reshape(-1)
    n = flat.numel()
    span = vmax - vmin
    if kind is None:
        out = np.empty(n, dtype)
        tdt = torch.float32 if dtype == np.float32 else torch.float64
        for a in range(0, n, block):
            v = flat[a : a + block].double()
            v.mul_(float(span)).add_(float(vmin))  # separate kernels: no FMA
            out[a : a + block] = v.to(tdt).cpu().numpy()
        return out
    out = np.empty(n, dtype)
    lo = hi = None
    if dtype.kind == "b":
        lo, hi = 0, 1
    elif kind == "int":
        info = np.iinfo(dtype)
        lo, hi = int(info.min), int(info.max)
    for a in range(0, n, block):
        v = flat[a : a + block].double() * float(span) + float(vmin)
        if kind == "int":
            v = torch.round(v)  # half-to-even, == np.rint
            v = v.clamp_(float(lo), float(hi))
        else:
            v = v.to(torch.float32).to(torch.float16)
        out[a : a + block] = v.cpu().numpy()
    return out


_F32_U = float(np.finfo(np.float32).eps) / 2


def float_quant_eb(eb: float, vmin: float, vmax: float, f32_out: bool) -> float:
    """Normalized bound keeping the float output within ``eb * span``, rounding included.

    Raises ValueError when ``eb`` is below the data's float32 resolution."""
    span = float(vmax) - float(vmin)
    r = max(abs(float(vmin)), abs(float(vmax))) / span
    u = _F32_U
    q = eb - u * (1.0 + 2.0 * u * r) - 2.0**-52 * (3.0 + r)
    if f32_out:
        q -= u * (r + eb)
    q = q / (1.0 + u) ** 2 * (1.0 - 2.0**-40)
    if q <= 0:
        raise ValueError(
            f"error_bound={eb} is below the float32 resolution of this data "
            f"(values up to {r:.3g}x their range); use a larger bound"
        )
    return q


def _normalize_block(block: np.ndarray, norm: tuple[float, float]) -> np.ndarray:
    """Fresh float32 copy of ``block`` in [0, 1]: float64 math, one float32 rounding."""
    vmin, span = norm
    tmp = block.astype(np.float64, order="C")
    tmp -= vmin
    tmp /= span
    return tmp.astype(np.float32)


def normalize_block_exact(
    block: np.ndarray, norm: tuple[float, float]
) -> tuple[np.ndarray, np.ndarray]:
    """``(float32(raw / span), raw)`` with ``raw = float64(block) - vmin`` (exact check)."""
    vmin, span = norm
    raw = block.astype(np.float64, order="C")
    raw -= vmin
    return (raw / span).astype(np.float32), raw


def upload_block(block: np.ndarray, norm: tuple[float, float], dev) -> torch.Tensor:
    """`_normalize_block` on ``dev``."""
    dev = torch.device(dev)
    if dev.type != "cuda":
        return torch.from_numpy(_normalize_block(block, norm)).to(dev)
    host = torch.empty(block.shape, dtype=torch.float32, pin_memory=True)
    np.copyto(host.numpy(), _normalize_block(block, norm))
    return host.to(dev, non_blocking=True)


def upload_chunk(values, sls, norm, exact: bool, dev):
    """``(x float32 (1, *cshape), raw float64 or None)`` of one chunk on ``dev``."""
    block = values[sls][None]
    if exact:
        xb, rb = normalize_block_exact(block, norm)
        return torch.from_numpy(xb).to(dev), torch.from_numpy(rb).to(dev)
    return upload_block(block, norm, dev), None


def code_anchor_stage(
    values, axes, eb0, radius, round_output: tuple[float, float, str] | None, norm
):
    """Encode the anchor lattice ``axes`` against prediction 0 at bound ``eb0``.

    Returns ``((codes, levels, x), anchor_recon float32 (1, n))``; code 0 is an outlier."""
    sub = np.ix_(*axes)
    raw = None
    if round_output is not None:
        avals, raw = normalize_block_exact(values[sub], norm)
        avals = avals.reshape(1, -1)
    else:
        avals = _normalize_block(values[sub], norm).reshape(1, -1)
    n = avals.shape[1]
    pred = np.zeros((1, n), np.float32)
    codes, outliers = quantize(
        avals, pred, eb0, radius, round_output=round_output, x_raw=raw
    )
    anchor_recon = dequantize(pred, codes, outliers, eb0, radius).reshape(1, n)
    stage = (codes.view(np.int32), _anchor_levels(n, eb0), avals.reshape(-1))
    return stage, anchor_recon


def _anchor_levels(n: int, eb0: float) -> np.ndarray:
    return scale_to_level(np.full(n, eb0, np.float32), eb0)


def decode_anchor_stage(decoder, axes, eb0, radius):
    """Decoder twin of `code_anchor_stage`; returns the anchor recon ``(1, n)``."""
    n = int(np.prod([len(a) for a in axes]))
    levels = torch.from_numpy(_anchor_levels(n, eb0)).to(decoder.device)
    codes, outl = decoder.decode(levels)
    codes = codes.cpu().numpy().view(np.uint32)
    outliers = np.zeros(0, np.float32) if outl is None else outl.cpu().numpy()
    pred = np.zeros((1, n), np.float32)
    return dequantize(pred, codes, outliers, eb0, radius).reshape(1, n)


def anchor_recon_device(dev, shape, axes, anchor_recon):
    """Float32 ``(1, *shape)`` on ``dev``, zero except at the anchors."""
    recon_t = torch.zeros((1, *shape), dtype=torch.float32, device=dev)
    idx = torch.from_numpy(anchor_flat_indices(axes, shape)).to(dev)
    recon_t.reshape(1, -1).index_copy_(
        1, idx, torch.from_numpy(np.ascontiguousarray(anchor_recon)).to(dev)
    )
    return recon_t


def _stage_values(vblock, geom, s):
    """Stage ``s``'s compact ``(1, n)`` values from the ``(1, *cshape)`` block."""
    lay = geom.layouts[s]
    out = torch.empty(
        (vblock.shape[0], lay.size), dtype=vblock.dtype, device=vblock.device
    )
    for cl in lay.classes:
        if cl.size:
            stage_view(out, cl).copy_(vblock[(slice(None), *cl.slices())])
    return out


def _write_stage(recon_t, geom, s, values):
    for cl in geom.layouts[s].classes:
        if cl.size:
            recon_t[(slice(None), *cl.slices(geom.origins))] = stage_view(values, cl)


def _split_rows(geom, s, t):
    """Coded columns of full-layout ``(C, M)`` ``t`` (decoded low faces trimmed), or ``t``."""
    lay, full = geom.layouts[s], geom.full_layouts[s]
    if lay is full:
        return t
    out = torch.empty((t.shape[0], lay.size), dtype=t.dtype, device=t.device)
    for cl, fcl in zip(lay.classes, full.classes):
        if cl.size == 0:
            continue
        src = stage_view(t, fcl)
        for j, (b, fb) in enumerate(zip(cl.starts, fcl.starts)):
            if b != fb or cl.sizes[j] != fcl.sizes[j]:
                src = src.narrow(1 + j, (b - fb) // cl.step, cl.sizes[j])
        stage_view(out, cl).copy_(src)
    return out


_SCALE_THRESHOLD_CACHE: dict = {}


def _scale_level_thresholds(eb: float) -> np.ndarray:
    """The 63 smallest float32s of `scale_to_level`'s levels 1..63 at ``eb``."""
    key = ("host", float(eb))
    hit = _SCALE_THRESHOLD_CACHE.get(key)
    if hit is not None:
        return hit
    targets = np.arange(1, 64, dtype=np.uint8)
    lo = np.zeros(63, dtype=np.uint32)
    hi_bits = np.asarray(np.float32(eb * SCALE_HI_MULT)).view(np.uint32)
    hi = np.full(63, hi_bits, dtype=np.uint32)
    while np.any(lo < hi):
        mid = lo + (hi - lo) // 2
        values = mid.view(np.float32)
        upper = scale_to_level(values, eb) >= targets
        hi = np.where(upper, mid, hi).astype(np.uint32)
        lo = np.where(upper, lo, mid + 1).astype(np.uint32)
    out = np.ascontiguousarray(lo.view(np.float32))
    _SCALE_THRESHOLD_CACHE[key] = out
    return out


def _level_thresholds_t(dev, eb: float):
    dev_key = (str(dev), float(eb))
    thresholds = _SCALE_THRESHOLD_CACHE.get(dev_key)
    if thresholds is None:
        thresholds = to_device_async(_scale_level_thresholds(eb), dev)
        _SCALE_THRESHOLD_CACHE[dev_key] = thresholds
    return thresholds


def _scale_to_level_t(scale, eb: float):
    """Bit-identical to NumPy ``scale_to_level``."""
    thresholds = _level_thresholds_t(scale.device, eb)
    return torch.bucketize(scale.float(), thresholds, right=True).to(torch.uint8)


def _quantize_t(
    x, pred, eb, radius, round_output: tuple[float, float, str] | None, x_raw=None
):
    """Device ``quantize`` + ``dequantize``, bit-identical to numpy.

    Returns flat ``(codes int64, recon float32, x float32)``; outliers are code 0, recon x."""
    x = x.reshape(-1).to(torch.float32)
    pred = pred.reshape(-1).to(torch.float32)
    w = 2.0 * eb
    q = torch.round((x.double() - pred.double()) / w).to(torch.int64)
    in_range = q.abs() < radius
    z = torch.zeros_like(q)
    codes = torch.where(in_range, q + radius, z)
    recon_candidate = (
        pred.double() + w * (codes - radius).double()
    ).to(torch.float32)
    if round_output is not None:
        # Must cast as quantizer.cast_output does.
        span, offset, kind = round_output
        v = recon_candidate.double() * float(span) + float(offset)
        if kind == "int":
            out = torch.round(v)  # half-to-even, == np.rint
        elif kind == "f16":
            out = v.to(torch.float32).to(torch.float16).double()
        else:
            raise ValueError(f"unknown output kind {kind!r}")
        err = (x_raw.reshape(-1) - (out - float(offset))).abs()
        ok = in_range & (err <= float(np.float64(eb) * np.float64(span)))
    else:
        ok = in_range & ((x - recon_candidate).abs() <= float(np.float32(eb)))
    codes = torch.where(ok, codes, z)
    recon = torch.where(codes == 0, x, recon_candidate)
    return codes, recon, x


def _dequantize_t(pred, codes, outliers, eb, radius, err=None):
    """Device ``dequantize``, bit-identical to `_quantize_t`'s recon.

    An outlier-count mismatch sets device int32 ``err`` (no host sync)."""
    pred = pred.reshape(-1).to(torch.float32)
    recon = (pred.double() + (2.0 * eb) * (codes - radius).double()).to(torch.float32)
    is_out = codes == 0
    n_out = 0 if outliers is None else outliers.numel()
    if err is not None:
        err |= (is_out.sum() != n_out).to(err.dtype)
    if not n_out:
        return recon
    idx = (torch.cumsum(is_out, 0) - 1).clamp_(0, n_out - 1)
    return torch.where(is_out, outliers[idx], recon)


_EXACT_KIND = {"int": _sk.EXACT_INT, "f16": _sk.EXACT_F16}


class StageEncoder:
    """Encoder tail of a chunk-stage: gate, quantize, recon write, scale levels.

    Gate words accumulate on the device in ``gates``, one per coded chunk-stage."""

    def __init__(
        self,
        dev,
        ndim,
        radius,
        round_output: tuple[float, float, str] | None,
        gate,
        n_words,
        *,
        sink=None,
    ):
        self.dev = torch.device(dev)
        self.radius = int(radius)
        self.round_output = round_output
        self.exact = round_output is not None
        self.gate = bool(gate)
        self.triton_tail = _sk.is_available(self.dev, ndim)
        self.gates = GateWords(self.dev, n_words) if gate else None
        self._zero = torch.zeros(1, dtype=torch.int64, device=self.dev)
        self._exact_kind = 0
        if self.exact:
            self._exact_kind = _EXACT_KIND.get(self.round_output[2])
            if self._exact_kind is None:
                raise ValueError(f"unknown output kind {self.round_output[2]!r}")
        self._ck = None
        self._ck_key = None
        self._ws = None
        self._eb_args: dict = {}
        self.sink = sink

    def start_chunk(self, geom, recon_t, vblock, rblock=None) -> None:
        if self.triton_tail:
            self._chunk(geom, recon_t, vblock, rblock)

    def _chunk(self, geom, recon_t, vblock, rblock):
        ck, key = self._ck, self._ck_key
        if (
            ck is None
            or key[0] is not geom
            or key[1] is not recon_t
            or key[2] is not vblock
            or key[3] is not rblock
        ):
            ck = self._ck = _sk.Chunk(
                _sk.geom_table(geom, self.dev), recon_t, geom.origins, vblock,
                rblock if self.exact else None,
            )
            self._ck_key = (geom, recon_t, vblock, rblock)
        return ck

    def _stage_args(self, eb):
        hit = self._eb_args.get(eb)
        if hit is None:
            dev = self.dev
            hit = self._eb_args[eb] = (
                _sk.stage_consts(dev, eb, self.round_output),
                _level_thresholds_t(dev, eb),
                gate_tables(dev, eb) if self.gate else None,
            )
        return hit

    def encode(self, recon_t, geom, s, vblock, rblock, pred, scale, eb):
        """Code stage ``s`` from full-layout ``(1, M)`` ``pred``/``scale``; write ``recon_t``.

        Returns ``(codes, levels uint8, x float32)``, or None when ``sink`` takes the stage."""
        if self.triton_tail:
            return self._encode_fused(recon_t, geom, s, vblock, rblock, pred, scale, eb)
        return self._encode_torch(recon_t, geom, s, vblock, rblock, pred, scale, eb)

    def _encode_fused(self, recon_t, geom, s, vblock, rblock, pred, scale, eb):
        ck = self._chunk(geom, recon_t, vblock, rblock)
        consts, thr, gate_tabs = self._stage_args(eb)
        p, b = pred.contiguous(), scale.contiguous()
        ips = None
        g_buf, g_slot = self._zero, 0
        if self.gate:
            ip = _gk.interp_chunk(ck, s, geom.layouts[s].size, geom.center, (1, 2, 3))
            ips = (ip[1], ip[2], ip[3])
            words = self.gates
            g_slot = words.slot()
            if self._ws is None:
                self._ws = _gk.workspace(self.dev)
            thresholds, grid, ebc = gate_tabs
            _gk.gate_select(
                ck.table, s, vblock=vblock, p=p, b=b, ips=ips, thresholds=thresholds,
                grid=grid, ebc=ebc, radius=self.radius, g_buf=words.buf,
                g_slot=g_slot, vstr=ck.vstr, ws=self._ws,
            )
            g_buf = words.buf
        return _sk.encode_chunk(
            ck, s, geom.counts[s], p=p, b=b, ips=ips, g_buf=g_buf, g_slot=g_slot,
            consts=consts, thr=thr, radius=self.radius, exact=self._exact_kind,
            sink=self.sink,
        )

    def _encode_torch(self, recon_t, geom, s, vblock, rblock, pred, scale, eb):
        radius = self.radius
        cvals = _stage_values(vblock, geom, s)  # (1, n)
        base = _split_rows(geom, s, pred)[0]
        sc = _split_rows(geom, s, scale)[0]
        p = base[None, :]
        if self.gate:
            ips = stage_interps(recon_t, geom, s, (1, 2, 3))
            gk, gd, gt, gs = gate_select_t(
                cvals, p, (ips[1], ips[2], ips[3]), sc, eb, radius
            )
            self.gates.put(self.gates.slot(), gate_word(gk, gd, gt, gs))
            ip = torch.where(gk == 2, ips[2], torch.where(gk == 3, ips[3], ips[1]))
            p, sc = gate_apply_t(base, sc, ip, eb, gt, gs, gd)
        codes, recon_stage, x_flat = _quantize_t(
            cvals,
            p,
            eb,
            radius,
            self.round_output,
            _stage_values(rblock, geom, s) if self.exact else None,
        )
        _write_stage(recon_t, geom, s, recon_stage.reshape(cvals.shape[0], -1))
        return codes, _scale_to_level_t(sc, eb), x_flat


class StageDecoder:
    """Decoder twin of `StageEncoder`.

    Per stage: ``rows``, ``levels`` (for the entropy decode), ``interp``, ``finish``;
    ``check`` once at the end."""

    def __init__(self, dev, ndim, radius):
        self.dev = torch.device(dev)
        self.radius = int(radius)
        self.triton_tail = _sk.is_available(self.dev, ndim)
        self._err = torch.zeros(1, dtype=torch.int32, device=self.dev)
        self._ck = None
        self._ck_key = None
        self._eb_args: dict = {}

    def start_chunk(self, geom, recon_t) -> None:
        if self.triton_tail:
            self._chunk(geom, recon_t)

    def _chunk(self, geom, recon_t):
        ck = self._ck
        if ck is None or self._ck_key[0] is not geom or self._ck_key[1] is not recon_t:
            ck = self._ck = _sk.Chunk(_sk.geom_table(geom, self.dev), recon_t, geom.origins)
            self._ck_key = (geom, recon_t)
        return ck

    def _stage_args(self, eb):
        hit = self._eb_args.get(eb)
        if hit is None:
            hit = self._eb_args[eb] = (
                _sk.stage_consts(self.dev, eb), _level_thresholds_t(self.dev, eb)
            )
        return hit

    def rows(self, geom, s, pred, scale):
        """Stage ``s``'s ``(pred, scale)`` rows, as ``levels`` and ``finish`` take them."""
        if self.triton_tail:
            return pred.contiguous(), scale.contiguous()
        return _split_rows(geom, s, pred), _split_rows(geom, s, scale)[0]

    def levels(self, recon_t, geom, s, rows, eb, g: int):
        """The stage's uint8 scale levels under gate word ``g``."""
        p, b = rows
        if self.triton_tail:
            consts, thr = self._stage_args(eb)
            return _sk.levels_chunk(
                self._chunk(geom, recon_t), s, geom.counts[s], b=b, g_host=int(g),
                consts=consts, thr=thr,
            )
        _k, gt, gs, gd = gate_fields(g)
        sc = b
        if gt > 0:
            _m, sc = gate_mask_scale(b, eb, gt, gs, gd)
        return _scale_to_level_t(sc, eb)

    def interp(self, recon_t, geom, s, g: int):
        """The stored gate's candidate, or None when the gate is off."""
        gk, gt, _gs, _gd = gate_fields(g)
        if gt <= 0:
            return None
        if self.triton_tail:
            return _gk.interp_chunk(
                self._chunk(geom, recon_t), s, geom.layouts[s].size, geom.center, (gk,)
            )[gk]
        return stage_interps(recon_t, geom, s, (gk,))[gk]

    def finish(self, recon_t, geom, s, rows, eb, g: int, ip, codes, outl):
        """Reconstruct stage ``s`` from ``codes`` and outliers ``outl`` (or None)."""
        p, b = rows
        if self.triton_tail:
            consts, thr = self._stage_args(eb)
            if codes.dtype != torch.int32:
                codes = codes.to(torch.int32)
            _sk.decode_chunk(
                self._chunk(geom, recon_t), s, p=p, b=b, ip=ip, g_host=int(g),
                consts=consts, thr=thr, codes=codes.contiguous(), outl=outl,
                radius=self.radius, err=self._err,
            )
            return
        _k, gt, gs, gd = gate_fields(g)
        if gt > 0:
            m, _sc = gate_mask_scale(b, eb, gt, gs, gd)
            p = gate_pred(p.reshape(-1), ip, m)
        recon_stage = _dequantize_t(p, codes, outl, eb, self.radius, self._err)
        _write_stage(recon_t, geom, s, recon_stage.reshape(1, -1))

    def check(self) -> None:
        """Raise ValueError on a corrupt stream (one host sync; call after the decode)."""
        if int(self._err.item()):
            raise ValueError("corrupt LATEC GNN stream (outlier count)")
