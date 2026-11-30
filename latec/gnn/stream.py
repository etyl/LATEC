"""GNN stream container: ``prefix "<8sII" (magic, version, header len) | JSON header |
payload``. The payload is the ``entropy.gpu_rans`` segment block (anchor stage, then
each coded chunk-stage, chunks in raster order), optionally one zstd frame."""

from __future__ import annotations

import base64
import json
import struct
from typing import Any, NamedTuple

import numpy as np
import zstandard


_MAGIC = b"LATECGNN"
_VERSION = 22
_PREFIX = "<8sII"
_PREFIX_SIZE = struct.calcsize(_PREFIX)

_ZSTD_MIN_GAIN = 0.002
_ZSTD_SCOUT_WINDOWS = 64
_ZSTD_SCOUT_BYTES = 16 << 10


def write_stream(meta: dict[str, Any], parts, zstd_level: int = 9) -> bytes:
    """Assemble ``prefix | header | payload`` from bytes-like ``parts``. A zstd-framed
    payload is marked by header key ``"z"``. ``meta`` is not modified."""
    if isinstance(parts, (bytes, bytearray, memoryview)):
        parts = (parts,)
    parts = [p for p in parts if len(p)]
    total = sum(len(p) for p in parts)
    if total:
        scout = _payload_scout(parts, total)
        small = zstandard.ZstdCompressor(level=1).compress(scout)
        if len(small) <= (1.0 - _ZSTD_MIN_GAIN) * len(scout):
            framed = zstandard.ZstdCompressor(level=int(zstd_level)).compress(
                b"".join(parts) if len(parts) > 1 else parts[0]
            )
            if len(framed) <= (1.0 - _ZSTD_MIN_GAIN) * total:
                meta = {**meta, "z": 1}
                parts = [framed]
    header = json.dumps(meta, sort_keys=True, separators=(",", ":")).encode("utf-8")
    prefix = struct.pack(_PREFIX, _MAGIC, _VERSION, len(header))
    return b"".join([prefix, header, *parts])


def read_header(stream) -> dict[str, Any]:
    """The header dict of a stream, without touching its payload."""
    return _read_header(stream)[0]


def read_stream(stream) -> tuple[dict[str, Any], memoryview]:
    """``(meta, payload)``; a raw payload is a zero-copy view into ``stream``.
    Raises ValueError on a malformed stream."""
    meta, view, end = _read_header(stream)
    payload = view[end:]
    if meta.pop("z", None):
        dec = zstandard.ZstdDecompressor()
        try:
            raw = dec.decompress(payload, allow_extra_data=False)
        except zstandard.ZstdError as exc:
            raise ValueError("corrupt LATEC GNN stream payload frame") from exc
        payload = memoryview(raw)
    return meta, payload


def _read_header(stream) -> tuple[dict[str, Any], memoryview, int]:
    try:
        view = memoryview(stream)
    except TypeError:
        raise ValueError("not a LATEC GNN stream (not a bytes-like object)") from None
    if not view.c_contiguous:
        view = memoryview(view.tobytes())
    if view.ndim != 1 or view.itemsize != 1:
        view = view.cast("B")
    if len(view) < _PREFIX_SIZE:
        raise ValueError("not a LATEC GNN stream (truncated prefix)")
    magic, version, header_len = struct.unpack_from(_PREFIX, view, 0)
    if magic != _MAGIC:
        raise ValueError(f"not a LATEC GNN stream (bad magic {magic!r})")
    if version != _VERSION:
        raise ValueError(f"unsupported LATEC GNN stream version {version}")
    end = _PREFIX_SIZE + header_len
    if end > len(view):
        raise ValueError("truncated LATEC GNN stream (header runs past the end)")
    try:
        meta = json.loads(bytes(view[_PREFIX_SIZE:end]).decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("corrupt LATEC GNN stream header") from exc
    if not isinstance(meta, dict):
        raise ValueError("corrupt LATEC GNN stream header (not an object)")
    return meta, view, end


def _payload_scout(parts, total: int) -> bytes:
    win, k = _ZSTD_SCOUT_BYTES, _ZSTD_SCOUT_WINDOWS
    if total <= win * k:
        return b"".join(parts)
    ends = np.cumsum([len(p) for p in parts])
    out = []
    for pos in np.linspace(0, total - win, k).astype(np.int64):
        i = int(np.searchsorted(ends, pos, side="right"))
        lo = int(pos - (ends[i - 1] if i else 0))
        need = win
        while need:
            piece = memoryview(parts[i])[lo : lo + need]
            out.append(piece)
            need -= len(piece)
            i, lo = i + 1, 0
    return b"".join(out)


def encode_meta(
    *,
    shape: tuple[int, ...],
    dtype: np.dtype,
    error_bound: float,
    quant_eb: float,
    levels: int,
    radius: int,
    vmin: float,
    vmax: float,
    eb_ratio: float,
    checkpoint_hash: str,
    chunks: tuple[int, ...],
    fp16: bool,
    fused: bool,
    m_tile: int,
    dev: str,
    gates: list[int] | None,
) -> dict[str, Any]:
    """Header dict: the `StreamMeta` fields plus ``error_bound`` (relative to
    ``vmax - vmin``)."""
    meta = {
        "shape": list(shape),
        "dtype": np.dtype(dtype).str,
        "error_bound": error_bound,
        "quant_eb": quant_eb,
        "levels": levels,
        "radius": radius,
        "vmin": vmin,
        "vmax": vmax,
        "eb_ratio": eb_ratio,
        "checkpoint_hash": checkpoint_hash,
        "chunks": list(chunks),
        "fp16": bool(fp16),
        "fwd": "triton" if fused else "eager",
    }
    if not fused:
        meta["m_tile"] = m_tile
        meta["dev"] = dev
    if gates is not None:
        meta["gates"] = pack_gates(gates)
    return meta


class StreamMeta(NamedTuple):
    """A parsed header (`read_meta`)."""

    shape: tuple[int, ...]
    dtype: np.dtype
    quant_eb: float  # normalized bound the quantizer enforces
    eb_ratio: float
    levels: int  # anchor stride is 2 ** levels
    radius: int
    vmin: float  # float32-rounded; normalization maps vmin, vmax to 0, 1
    vmax: float
    checkpoint_hash: str
    chunks: tuple[int, ...]  # chunk edges, one per axis
    fp16: bool
    fused: bool  # Triton forward, else eager; decode must use the same one
    m_tile: int | None  # eager only
    dev: str | None  # eager only
    gates: list[int] | None  # one gate word per coded chunk-stage, in coding order


def read_meta(meta: dict[str, Any]) -> StreamMeta:
    """Parse and validate a header dict; raises ValueError if malformed.
    ``vmax <= vmin`` is read as ``vmin + 1``."""
    try:
        return _parse_meta(meta)
    except (KeyError, TypeError, ValueError, zstandard.ZstdError) as exc:
        detail = f"missing key {exc}" if isinstance(exc, KeyError) else str(exc)
        raise ValueError(f"corrupt LATEC GNN stream header: {detail}") from exc


def _parse_meta(meta: dict[str, Any]) -> StreamMeta:
    fwd = meta.get("fwd")
    if fwd not in ("triton", "eager"):
        raise ValueError(f"unknown forward path {fwd!r} in stream meta")
    vmin = float(meta["vmin"])
    vmax = float(meta["vmax"])
    if vmax <= vmin:
        vmax = vmin + 1.0
    dtype = np.dtype(meta["dtype"])
    if dtype.kind not in "biuf":
        raise ValueError(f"non-numeric dtype {dtype}")
    m_tile = meta.get("m_tile")
    packed_gates = meta.get("gates")
    return StreamMeta(
        shape=tuple(int(n) for n in meta["shape"]),
        dtype=dtype,
        quant_eb=float(meta["quant_eb"]),
        eb_ratio=float(meta["eb_ratio"]),
        levels=int(meta["levels"]),
        radius=int(meta["radius"]),
        vmin=vmin,
        vmax=vmax,
        checkpoint_hash=meta["checkpoint_hash"],
        chunks=tuple(int(e) for e in meta["chunks"]),
        fp16=bool(meta["fp16"]),
        fused=fwd == "triton",
        m_tile=None if m_tile is None else int(m_tile),
        dev=meta.get("dev"),
        gates=None if packed_gates is None else unpack_gates(packed_gates),
    )


def pack_gates(gates: list[int]) -> str:
    """Gate words as uint16, zstd-compressed, base64."""
    raw = np.asarray(gates, dtype=np.uint16).tobytes()
    comp = zstandard.ZstdCompressor(level=19).compress(raw)
    return base64.b64encode(comp).decode("ascii")


def unpack_gates(blob: str) -> list[int]:
    raw = zstandard.ZstdDecompressor().decompress(base64.b64decode(blob))
    return np.frombuffer(raw, dtype=np.uint16).tolist()
