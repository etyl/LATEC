"""``GNNCodec``: error-bounded lossy compression of any-rank tensors with a GNN predictor."""

from __future__ import annotations

import contextlib
import functools
import math
import operator
import os
import struct
import sys
import warnings
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Literal

import lcrans.tune
import numpy as np
import torch
import zstandard

from ..entropy import gpu_rans as _gr
from ..entropy.rans import trims_model_cache
from ..levels import n_stages, stage_ebs
from ..quantizer import DEFAULT_RADIUS
from .gate import check_gate_word, prepare_gate_scale_tables
from .geometry import M_TILE
from .model import DEFAULT_MODEL, file_sha256, load_model, model_path
from .predictor import ChunkedGNNPredictor
from .schedule import (
    anchor_axes,
    auto_coarse_factor,
    auto_levels,
    chunk_edges,
    chunk_geom,
    per_step_eb_ratio,
)
from .stages import (
    StageDecoder,
    StageEncoder,
    anchor_recon_device,
    code_anchor_stage,
    decode_anchor_stage,
    float_quant_eb,
    output_from_device,
    output_kind,
    upload_chunk,
)
from .stream import encode_meta, read_meta, read_stream, write_stream


def _on_codec_device(fn):
    """Run with the codec's CUDA device current, then trim the rANS model cache."""

    @functools.wraps(fn)
    @trims_model_cache
    def wrapper(self, *args, **kwargs):
        dev = torch.device(self.device)
        if dev.type == "cuda" and dev.index is not None:
            with torch.cuda.device(dev):
                return fn(self, *args, **kwargs)
        return fn(self, *args, **kwargs)

    return wrapper


class GNNCodec:
    """Error-bounded lossy compression of tensors with a trained GNN predictor.

    ``model``: ``"default"``, ``"fast"`` or a checkpoint path; only a codec with
    the same checkpoint decodes a stream. ``device``: None picks cuda if available.
    """

    def __init__(
        self,
        model: str | Path = DEFAULT_MODEL,
        device: str | torch.device | None = None,
    ):
        self.checkpoint_path = model_path(model)
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        _check_device(device)
        self.device = device
        if torch.device(device).type == "cuda" and _gr.is_available(device):
            lcrans.tune.steps(device)
        self.checkpoint_hash = file_sha256(self.checkpoint_path)[:16]
        self._chunked_predictors: OrderedDict[
            tuple[int, bool, int, bool], ChunkedGNNPredictor
        ] = OrderedDict()

    @_on_codec_device
    def compress(
        self,
        x: np.ndarray | torch.Tensor,
        error_bound: float = 1e-2,
        *,
        levels: int | Literal["auto"] = "auto",
        radius: int = DEFAULT_RADIUS,
        zstd_level: int = 9,
        eb_ratio: float | None = None,
        chunk_size: int | tuple[int, ...] | None = None,
        fp16: bool = True,
        gate: bool = True,
        fused: bool | Literal["auto"] = "auto",
    ) -> bytes:
        """Compress a finite, float32-range array or tensor of any rank into bytes.

        ``error_bound``: > 0, relative to ``max(x) - min(x)``; holds on the output.
        ``levels``: dyadic schedule depth ("auto": from the rank).
        ``eb_ratio``: coarsest-level bound factor in (0, 1]; None: from the data.
        ``chunk_size``: chunk edges, multiples of ``2**levels``; None: auto.
        ``fp16``: fp16 message-passing matmuls (CUDA only).
        ``fused``: fused Triton forward (CUDA + fp16); True requires it.
        Decode must run the same forward path.
        ``gate``: allow classical interpolation where it lowers the rate.
        ``radius``: quantizer radius in [1, 2**30].
        ``zstd_level``: outer zstd frame level.
        Raises ValueError/TypeError on invalid input or options, RuntimeError when
        ``fused`` is True and unavailable.
        """
        eb = float(error_bound)
        if not (math.isfinite(eb) and eb > 0):
            raise ValueError(f"error_bound must be a finite number > 0, got {error_bound!r}")
        levels, fused, radius, zstd_level = _check_options(levels, fused, radius, zstd_level)
        gate = bool(gate)

        arr = np.asarray(_as_numpy(x))
        if arr.size == 0:
            raise ValueError("cannot compress an empty tensor")
        if arr.dtype.kind not in "biuf":
            raise TypeError(f"unsupported dtype {arr.dtype}; expected numeric data")

        dtype = np.dtype(arr.dtype)
        original_shape = tuple(int(n) for n in arr.shape)
        shape = original_shape if original_shape else (1,)
        values = arr.reshape(shape)
        # float32-rounded extremes, as stored in the header.
        with np.errstate(over="ignore"):
            vmin = float(np.float32(values.min()))
            vmax = float(np.float32(values.max()))
        if not (math.isfinite(vmin) and math.isfinite(vmax)):
            raise ValueError(
                "input must be finite and within the float32 range "
                "(found NaN, Inf or |x| > 3.4e38)"
            )
        if vmax <= vmin:
            vmax = vmin + 1.0
        norm = (vmin, vmax - vmin)
        out_kind = output_kind(dtype)
        round_output = (vmax - vmin, vmin, out_kind) if out_kind else None
        # Float outputs: bound shrunk by the normalize/denormalize rounding.
        quant_eb = (
            eb if out_kind
            else float_quant_eb(eb, vmin, vmax, dtype != np.float64)
        )

        if eb_ratio is not None:
            if not 0.0 < float(eb_ratio) <= 1.0:
                raise ValueError(f"eb_ratio must be in (0, 1], got {eb_ratio}")
            coarse = float(eb_ratio)
        else:
            coarse = auto_coarse_factor(values, vmax - vmin, eb)
        levels = auto_levels(shape) if levels == "auto" else levels
        anchor_stride = 1 << levels
        ratio = per_step_eb_ratio(coarse, levels)
        use_fused = self._use_fused(fused, fp16)
        edges = chunk_edges(shape, anchor_stride, chunk_size)
        predictor = self._chunked_predictor(levels, bool(fp16), use_fused, M_TILE)
        ebs = stage_ebs(len(shape), levels, anchor_stride, quant_eb, ratio)
        payload, gates = _compress_chunked(
            values, norm, ebs, radius, round_output, predictor, edges,
            gate=gate,
        )
        if gates is not None and not any(gates):
            gates = None
        meta = encode_meta(
            shape=original_shape,
            dtype=dtype,
            error_bound=eb,
            quant_eb=quant_eb,
            levels=levels,
            radius=radius,
            vmin=vmin,
            vmax=vmax,
            eb_ratio=ratio,
            checkpoint_hash=self.checkpoint_hash.hex(),
            chunks=edges,
            fp16=fp16,
            fused=use_fused,
            m_tile=predictor.m_tile,
            dev=torch.device(self.device).type,
            gates=gates,
        )
        return write_stream(meta, payload, zstd_level)

    @_on_codec_device
    def uncompress(self, stream: bytes | bytearray | memoryview) -> torch.Tensor:
        """Decompress ``compress`` output to a tensor of the original shape and dtype.

        Zero copy: ``stream`` must stay unchanged during the call.
        Raises ValueError on a corrupt stream or checkpoint mismatch, RuntimeError
        when this codec cannot replay the stream's forward path.
        """
        meta, payload = read_stream(stream)
        try:
            return self._uncompress(read_meta(meta), payload)
        except struct.error as exc:
            raise ValueError("truncated or corrupt LATEC GNN payload") from exc

    def _uncompress(self, m, payload: memoryview):
        if m.checkpoint_hash != self.checkpoint_hash.hex():
            raise ValueError("checkpoint hash differs from the stream metadata")
        shape = m.shape or (1,)
        self._check_decode_path(m)
        predictor = self._chunked_predictor(
            m.levels, m.fp16, m.fused, M_TILE if m.m_tile is None else m.m_tile
        )
        ebs = stage_ebs(len(shape), m.levels, 1 << m.levels, m.quant_eb, m.eb_ratio)
        values = _decompress_chunked(
            payload, shape, ebs, m.radius, predictor, m.chunks,
            gates=m.gates,
        )
        out = output_from_device(values, m.vmin, m.vmax, m.dtype)
        return torch.as_tensor(out.reshape(m.shape))

    def _use_fused(self, fused: bool | str, fp16: bool) -> bool:
        if fused is False:
            return False
        use = bool(fp16) and _fused_available(
            self.device, load_model(self.checkpoint_path, self.device)
        )
        if fused is True and not use:
            raise RuntimeError(
                "fused=True needs fp16 and the Triton GNN kernels on a CUDA "
                "device (latec.kernels.triton_gnn.is_available() is False)"
            )
        if not use:
            why = "fp16 is off" if not fp16 else (
                f"device {self.device} has no usable Triton GNN kernels"
            )
            warnings.warn(
                f"Not using the fused Triton forward ({why}): the eager torch "
                f"path is much slower. Needs CUDA + Triton + fp16.",
                RuntimeWarning,
                stacklevel=3,
            )
        return use

    def _check_decode_path(self, m) -> None:
        here = torch.device(self.device).type
        if not m.fused and m.dev is not None and m.dev != here:
            raise RuntimeError(
                f"this stream was encoded with the eager GNN forward on "
                f"{m.dev}; its float results are device-specific, so it "
                f"must be decoded on {m.dev} too (this codec runs on {here})"
            )
        if m.fused and not (
            m.fp16
            and _fused_available(
                self.device, load_model(self.checkpoint_path, self.device)
            )
        ):
            raise RuntimeError(
                "this stream was encoded with the fused Triton GNN forward, "
                "which is unavailable here (needs CUDA, Triton and fp16; "
                "LATEC_TRITON_GNN=0 disables it, and GPUs below compute "
                "capability 8.0 skip it unless LATEC_TRITON_GNN=1). The "
                "eager forward rounds differently and cannot decode it."
            )

    def _chunked_predictor(
        self, levels: int, fp16: bool = True, fused: bool = False, m_tile: int = M_TILE
    ) -> ChunkedGNNPredictor:
        key = (int(levels), bool(fp16), int(m_tile), bool(fused))
        predictor = self._chunked_predictors.get(key)
        if predictor is None:
            predictor = ChunkedGNNPredictor(
                self.checkpoint_path, self.device, levels, fp16=fp16, fused=fused,
                m_tile=m_tile,
            )
            self._chunked_predictors[key] = predictor
            while len(self._chunked_predictors) > 1:
                self._chunked_predictors.popitem(last=False)
        else:
            self._chunked_predictors.move_to_end(key)
        return predictor


# Codes span [0, 2 * radius), which must fit int32.
_MAX_RADIUS = 1 << 30


def _as_int(value, what: str) -> int:
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{what}, got {value!r}")
    try:
        return operator.index(value)
    except TypeError:
        raise TypeError(f"{what}, got {value!r}") from None


def _as_mode(value, name: str) -> bool | str:
    if isinstance(value, str) and value == "auto":
        return value
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    raise ValueError(f"{name} must be True, False or 'auto', got {value!r}")


def _check_options(levels, fused, radius, zstd_level):
    if not (isinstance(levels, str) and levels == "auto"):
        if isinstance(levels, str):
            raise ValueError(f"levels must be a positive int or 'auto', got {levels!r}")
        levels = _as_int(levels, "levels must be a positive int or 'auto'")
        if levels < 1:
            raise ValueError(f"levels must be >= 1, got {levels}")
    fused = _as_mode(fused, "fused")
    radius = _as_int(radius, "radius must be an int in [1, 2**30]")
    if not 1 <= radius <= _MAX_RADIUS:
        raise ValueError(f"radius must be an int in [1, 2**30], got {radius}")
    zstd_level = _as_int(zstd_level, "zstd_level must be an int")
    if zstd_level > zstandard.MAX_COMPRESSION_LEVEL:
        raise ValueError(
            f"zstd_level must be <= {zstandard.MAX_COMPRESSION_LEVEL}, got {zstd_level}"
        )
    return levels, fused, radius, zstd_level


def _check_device(device) -> None:
    try:
        dev = torch.device(device)
    except (RuntimeError, TypeError) as exc:
        raise ValueError(f"invalid device {device!r}") from exc
    if dev.type == "cuda":
        if not torch.cuda.is_available():
            raise ValueError(f"device {device!r}: CUDA is not available")
        if dev.index is not None and dev.index >= torch.cuda.device_count():
            raise ValueError(
                f"device {device!r}: only {torch.cuda.device_count()} CUDA device(s)"
            )


def _fused_available(device, model) -> bool:
    dev = torch.device(device)
    if dev.type != "cuda":
        return False
    from ..kernels import triton_gnn

    if not triton_gnn.supports_model(model):
        return False
    return triton_gnn.is_available(dev)


def _compress_chunked(
    values: np.ndarray,
    norm: tuple[float, float],
    ebs: list[float],
    radius: int,
    round_output: tuple[float, float, str] | None,
    predictor: ChunkedGNNPredictor,
    edges: tuple[int, ...],
    gate: bool = False,
) -> tuple[list, list[int] | None]:
    """Code the anchors, then each chunk's stages; returns ``(parts, gate words | None)``."""
    dev = predictor.device
    exact = round_output is not None
    shape = values.shape
    axes = anchor_axes(shape, predictor.anchor_stride)
    _log(
        f"encode: shape={shape} edges={edges} device={predictor.device} "
        f"coding anchors..."
    )
    anchors, anchor_recon = _anchor_pass(
        predictor, shape, edges, "encode",
        lambda: code_anchor_stage(values, axes, ebs[0], radius, round_output, norm),
    )
    segments = _gr.StageEncoder(
        dev, radius, total_points=int(np.prod(shape))
    )
    segments.add(*(torch.from_numpy(a).to(dev) for a in anchors))
    del anchors
    recon_t = anchor_recon_device(dev, shape, axes, anchor_recon)
    del anchor_recon
    n_chunks = predictor.n_chunks
    _log(f"encode: anchors done, {n_chunks} chunks")
    if gate:
        prepare_gate_scale_tables(dev, ebs)
    coder = StageEncoder(
        dev, len(shape), radius, round_output, gate, n_chunks * (len(ebs) - 1),
        sink=segments,
    )
    bar = _progress_bar("encode", n_chunks)
    for ci in range(n_chunks):  # raster order, mirrored by decode
        geom = chunk_geom(predictor, ci)
        full_counts, counts = geom.full_counts, geom.counts
        vblock, rblock = upload_chunk(values, geom.sls, norm, exact, dev)
        coder.start_chunk(geom, recon_t, vblock, rblock)
        predictor.start_chunk(ci, recon_t)
        for s in range(1, len(full_counts)):
            if full_counts[s] == 0:
                continue
            pred, scale = predictor.predict_stage(s, recon_t, ebs[s])
            if counts[s] == 0:
                continue
            out = coder.encode(recon_t, geom, s, vblock, rblock, pred, scale, ebs[s])
            if out is not None:
                segments.add(*out)
        predictor.finish_chunk()
        _chunk_done(bar, predictor)
    recon_t = vblock = rblock = None
    parts = segments.finish_parts()
    bar.close()
    gates = coder.gates.tolist() if coder.gates is not None else None
    return parts, gates


def _decompress_chunked(
    payload: bytes,
    shape: tuple[int, ...],
    ebs: list[float],
    radius: int,
    predictor: ChunkedGNNPredictor,
    edges: tuple[int, ...],
    gates: list[int] | None = None,
) -> torch.Tensor:
    """Mirror of `_compress_chunked`; returns the normalized float32 recon on device."""
    axes = anchor_axes(shape, predictor.anchor_stride)
    dev = predictor.device
    segments = _gr.StageDecoder(payload, 0, dev, radius)
    _log(f"decode: shape={shape} edges={edges} decoding anchors...")

    def anchors():
        with _on_device(dev):
            return decode_anchor_stage(segments, axes, ebs[0], radius)

    anchor_recon = _anchor_pass(predictor, shape, edges, "decode", anchors)
    recon_t = anchor_recon_device(dev, shape, axes, anchor_recon)
    del anchor_recon
    n_chunks = predictor.n_chunks
    _log(f"decode: anchors done, {n_chunks} chunks")
    gi = 0
    coder = StageDecoder(dev, len(shape), radius)
    bar = _progress_bar("decode", n_chunks)
    for ci in range(n_chunks):
        geom = chunk_geom(predictor, ci)
        full_counts, counts = geom.full_counts, geom.counts
        coder.start_chunk(geom, recon_t)
        predictor.start_chunk(ci, recon_t)
        for s in range(1, len(full_counts)):
            if full_counts[s] == 0:
                continue
            pred, scale = predictor.predict_stage(s, recon_t, ebs[s])
            if counts[s] == 0:
                continue
            g = 0
            if gates is not None:
                if gi >= len(gates):
                    raise ValueError("gate list length does not match the stream")
                g = check_gate_word(gates[gi])
                gi += 1
            rows = coder.rows(geom, s, pred, scale)
            levels_d = coder.levels(recon_t, geom, s, rows, ebs[s], g)
            codes_d, outl_d = segments.decode(levels_d)
            ip = coder.interp(recon_t, geom, s, g)
            coder.finish(recon_t, geom, s, rows, ebs[s], g, ip, codes_d, outl_d)
        predictor.finish_chunk()
        _chunk_done(bar, predictor)
    bar.close()
    off = segments.finish()
    coder.check()
    if off != len(payload):
        raise ValueError("trailing bytes in LATEC GNN payload")
    if gates is not None and gi != len(gates):
        raise ValueError("gate list length does not match the stream")
    out = recon_t[0]
    predictor.clear_runtime_cache()
    return out


def _on_device(dev):
    if dev.type == "cuda":
        return torch.cuda.device(dev)
    return contextlib.nullcontext()


def _anchor_pass(predictor, shape, edges, tag, code_anchors):
    """Run ``code_anchors()`` alongside ``predictor.begin``; returns its result."""
    anchor_bar = _progress_bar(f"{tag} anchors", 1, unit="stage")
    geom_bar = _progress_bar(
        f"{tag} geometry", n_stages(len(shape), predictor.levels), unit="stage"
    )
    if not predictor.builds_geometry:
        out = code_anchors()
        anchor_bar.update(1)
        anchor_bar.close()
        predictor.begin(shape, edges, geometry_progress=geom_bar.update)
    else:
        with ThreadPoolExecutor(max_workers=1) as pool:
            geometry = pool.submit(
                predictor.begin, shape, edges, geometry_progress=geom_bar.update
            )
            out = code_anchors()
            anchor_bar.update(1)
            anchor_bar.close()
            geometry.result()
    geom_bar.close()
    return out


def _as_numpy(x: Any) -> np.ndarray:
    if isinstance(x, np.ndarray):
        return x
    detach = getattr(x, "detach", None)
    cpu = getattr(x, "cpu", None)
    numpy = getattr(x, "numpy", None)
    if detach is not None and cpu is not None:
        return x.detach().cpu().numpy()
    if numpy is not None:
        return x.numpy()
    return np.asarray(x)


def _progress_on() -> bool:
    return bool(os.environ.get("LATEC_PROGRESS"))


def _log(msg):
    if _progress_on():
        sys.stderr.write(msg + "\n")
        sys.stderr.flush()


class _NoBar:
    disable = True

    def update(self, n=1):
        pass

    def set_postfix_str(self, s):
        pass

    def close(self):
        pass


def _progress_bar(tag, n, unit="chunk"):
    if _progress_on():
        try:
            from tqdm import tqdm
        except ImportError:
            pass
        else:
            return tqdm(total=n, desc=tag, unit=unit, file=sys.stderr)
    return _NoBar()


def _chunk_done(bar, predictor) -> None:
    """Tick the bar with peak GPU memory; never resets the peak counter."""
    if not bar.disable:
        dev = predictor.device
        if dev.type == "cuda":
            peak = torch.cuda.max_memory_allocated(dev)
            if peak:
                bar.set_postfix_str(f"peak {peak / 1e9:.2f}GB")
    bar.update(1)
