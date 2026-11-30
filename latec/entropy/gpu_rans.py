"""Segment rANS: the GNN codec's entropy coder.

Stages are grouped into segments, each coded as one device-independent ``lcrans`` stream.
"""

from __future__ import annotations

import struct
import threading
from concurrent.futures import ThreadPoolExecutor

import lcrans
import numpy as np
import torch

from ..kernels._triton_env import setup_env as _setup_env
from ..quantizer import DEFAULT_RADIUS
from .rans import (
    MAX_KEXP,
    N_LEVELS,
    N_SHAPES,
    choose_models as choose_models_pairs,
    pack_shift,
    stage_model,
    unpack_shift,
)

_setup_env()

try:
    import triton
    import triton.language as tl

    _HAVE_TRITON = True
except Exception:  # pragma: no cover - depends on the install
    triton = tl = None
    _HAVE_TRITON = False

# Max points per segment; a larger stage forms its own.
SEGMENT_POINTS = 1 << 22

_HEAD = struct.Struct("<II")
_NSEG = struct.Struct("<I")
_SHAPE_SHIFT = 4
_OUT_SHIFT = 9
_SHIFT_SHIFT = 10


def _cdiv(a: int, b: int) -> int:
    return -(-int(a) // int(b))


def _triton_on(dev: torch.device) -> bool:
    return _HAVE_TRITON and dev.type == "cuda"


def stage_rows(levels: torch.Tensor, shift: int) -> torch.Tensor:
    """Flat int32 model rows ``clamp(level + shift, 0, N_LEVELS - 1)``."""
    rows = levels.reshape(-1).to(torch.int32, copy=True)
    return rows.add_(int(shift)).clamp_(0, N_LEVELS - 1)


if _HAVE_TRITON:

    @triton.jit(do_not_specialize=["t", "n", "base", "radius", "noff"])
    def _add_kernel(
        code_in,  # int32/int64 codes (0 = outlier)
        lvl_in,  # uint8
        x_in,  # float32
        code_out,  # int16/int32: code - noff
        lvl_out,
        x_out,
        stats_ptr,  # int32 (stages, 2): max |code - radius| over non-outliers, outlier count
        t,
        n,
        base,
        radius,
        noff,
        BLOCK: tl.constexpr,
    ):
        i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        m = i < n
        o = base + i
        c = tl.load(code_in + i, mask=m, other=0).to(tl.int32)
        tl.store(code_out + o, (c - noff).to(code_out.dtype.element_ty), mask=m)
        tl.store(lvl_out + o, tl.load(lvl_in + i, mask=m, other=0), mask=m)
        tl.store(x_out + o, tl.load(x_in + i, mask=m, other=0.0), mask=m)
        reg = m & (c != 0)
        tl.atomic_max(stats_ptr + 2 * t, tl.max(tl.where(reg, tl.abs(c - radius), 0), 0))
        tl.atomic_add(stats_ptr + 2 * t + 1, tl.sum((m & (c == 0)).to(tl.int32), 0))


def choose_models(codes, levels, sizes, kexps, soffs, zc):
    """Per stage (shape, level shift), from (level, symbol) histograms on ``codes``' device.

    ``codes``: stored codes back to back (``sizes[t]`` per stage, outlier ``zc``);
    stage ``t``'s symbol is code + ``soffs[t]``."""
    dev, n = codes.device, codes.numel()
    a = np.array([2 << k for k in kexps], np.int64)
    base = np.concatenate([[0], np.cumsum(N_LEVELS * a)])
    meta = torch.from_numpy(np.stack([a, base[:-1], np.asarray(soffs, np.int64)])).to(dev)
    stage = torch.repeat_interleave(
        torch.arange(len(sizes), device=dev), meta.new_tensor(sizes), output_size=n
    )
    c = codes.to(torch.int64)
    key = torch.where(c == zc, 0, c + meta[2][stage])
    del c
    key += levels.to(torch.int64).clamp_(max=N_LEVELS - 1).mul_(meta[0][stage]).add_(meta[1][stage])
    del stage
    key, cnt = torch.unique(key, return_counts=True)
    cut = torch.searchsorted(key, torch.from_numpy(base).to(dev)).cpu().numpy()
    n_pairs = np.diff(cut).tolist()
    st = torch.repeat_interleave(
        torch.arange(len(sizes), device=dev), meta.new_tensor(n_pairs), output_size=len(key)
    )
    key -= meta[1][st]
    a_st = meta[0][st]
    return choose_models_pairs(key // a_st, key % a_st, cnt, n_pairs, kexps)


# Codes in [0, 2 * _NARROW_RADIUS) are stored as int16, offset by it.
_NARROW_RADIUS = 1 << 15
_ADD_BLOCK = 1024
_STATS_STAGES = 256


class _OpenSegment:
    __slots__ = ("codes", "levels", "x", "stats", "sizes", "fill", "cap")

    def __init__(self):
        self.codes = self.levels = self.x = self.stats = None
        self.sizes: list[int] = []
        self.fill = 0
        self.cap = 0


def _code_segment(
    seg: _OpenSegment, radius: int, noff: int, n_max, dev, backend: str
) -> bytes:
    """Code a closed segment (syncs; frees ``seg``'s buffers) and return its bytes."""
    sizes = seg.sizes
    T = len(sizes)
    N = seg.fill
    codes, levels = seg.codes[:N], seg.levels[:N]
    stats = seg.stats[: 2 * T].view(T, 2).cpu().numpy()
    seg.stats = None
    peak_h, n_out_h = stats[:, 0].tolist(), stats[:, 1].tolist()
    kexps = [max(1, int(p).bit_length()) for p in peak_h]
    if max(kexps) > MAX_KEXP:
        raise ValueError("code outside the rANS window range")
    zc = -noff
    n_out = int(sum(n_out_h))
    if n_out:
        outliers = seg.x[:N][codes == zc].cpu().numpy()
        if outliers.size != n_out:
            raise RuntimeError("segment rANS outlier count mismatch")
    else:
        outliers = np.zeros(0, np.float32)
    seg.x = None
    # stage symbol = stored code + noff + 2**kexp - radius
    soffs = [noff + (1 << k) - radius for k in kexps]
    shapes, shifts = choose_models(codes, levels, sizes, kexps, soffs, zc)
    enc = lcrans.Encoder(lanes=n_max, backend=backend)
    a = 0
    for n, k, sh, d, so in zip(sizes, kexps, shapes, shifts, soffs):
        c = codes[a : a + n].to(torch.int32)
        rows = stage_rows(levels[a : a + n], d)
        enc.add(torch.where(c == zc, 0, c + so), rows, stage_model(k, sh))
        a += n
    del codes, levels, c, rows
    seg.codes = seg.levels = None
    stream = enc.finish()
    del enc
    desc = np.array(
        [
            k | (s << _SHAPE_SHIFT) | (int(o > 0) << _OUT_SHIFT) | (pack_shift(d) << _SHIFT_SHIFT)
            for k, s, o, d in zip(kexps, shapes, n_out_h, shifts)
        ],
        "<u2",
    )
    counts = np.array([o for o in n_out_h if o], "<u4")
    return b"".join(
        (
            _HEAD.pack(T, len(outliers)),
            desc.tobytes(),
            counts.tobytes(),
            outliers.astype("<f4", copy=False).tobytes(),
            stream,
        )
    )


_CODER_POOL: list = []
_CODER_LOCK = threading.Lock()
_SIDE_STREAMS: dict = {}


def _coder_pool() -> ThreadPoolExecutor:
    with _CODER_LOCK:
        if not _CODER_POOL:
            _CODER_POOL.append(
                ThreadPoolExecutor(max_workers=1, thread_name_prefix="latec-gpu-rans")
            )
        return _CODER_POOL[0]


def _side_stream(dev) -> "torch.cuda.Stream":
    key = str(dev)
    with _CODER_LOCK:
        s = _SIDE_STREAMS.get(key)
        if s is None:
            s = _SIDE_STREAMS[key] = torch.cuda.Stream(device=dev)
        return s


def _code_segment_async(seg, radius, noff, n_max, dev, backend, ready) -> bytes:
    """``_code_segment`` on the side stream, after event ``ready``."""
    side = _side_stream(dev)
    with torch.cuda.device(dev), torch.cuda.stream(side):
        side.wait_event(ready)
        for t in (seg.codes, seg.levels, seg.x, seg.stats):
            t.record_stream(side)
        return _code_segment(seg, radius, noff, n_max, dev, backend)


class StageEncoder:
    """Collects the GNN encoder's stages on the device and codes them segment by segment.

    A stage that would push the open segment past ``segment_points`` closes it first.

    Block layout (little endian)::

        u32 n_segments
        per segment, in stage order:
            u32 n_stages (>= 1), u32 n_outliers
            u16 desc[n_stages]        kexp | shape << 4 | has_outliers << 9
                                      | (shift & 63) << 10
            u32 count[#has_outliers]  outlier count of each such stage
            f32 outliers[n_outliers]  scan order
            lcrans stream             per stage: symbol code - radius + 2**kexp
                                      (0 = outlier) under row clamp(level + shift)

    Empty stages are not listed. ``add`` does not sync with the device. The bytes are
    the same on every device."""

    def __init__(
        self,
        device,
        radius: int,
        n_max: int | None = None,
        segment_points: int | None = None,
        total_points: int | None = None,
    ):
        """``n_max``: lanes per segment (capped at its symbol count). ``total_points``:
        expected point count, only sizes buffers. lcrans picks the GPU or the host per
        segment where the GPU path is available (``is_available``)."""
        dev = torch.device(device)
        if dev.type == "cuda" and dev.index is None:
            dev = torch.device("cuda", torch.cuda.current_device())
        self.device = dev
        self.radius = int(radius)
        if n_max is not None and int(n_max) < 1:
            raise ValueError("n_max must be >= 1")
        self.n_max = None if n_max is None else int(n_max)
        self.segment_points = int(segment_points or SEGMENT_POINTS)
        if self.segment_points < 1:
            raise ValueError("segment_points must be >= 1")
        self.total_points = None if total_points is None else int(total_points)
        self.backend = "auto" if is_available(dev) else "numba"
        self.overlap = self.device.type == "cuda"
        self._narrow = self.radius <= _NARROW_RADIUS
        self._noff = _NARROW_RADIUS if self._narrow else 0  # stored = code - noff
        self._cdtype = torch.int16 if self._narrow else torch.int32
        self._parts: list[bytes] = []
        self._pending = None
        self._added = 0
        self._seg = _OpenSegment()

    def _reserve(self, n: int) -> None:
        sg = self._seg
        need = sg.fill + n
        if sg.codes is None or need > sg.cap:
            left = self.segment_points
            if self.total_points is not None:
                left = min(left, max(1, self.total_points - self._added + sg.fill))
            cap = max(need, min(self.segment_points, max(left, 2 * sg.cap)))
            dev, f = self.device, sg.fill
            codes = torch.empty(cap, dtype=self._cdtype, device=dev)
            levels = torch.empty(cap, dtype=torch.uint8, device=dev)
            x = torch.empty(cap, dtype=torch.float32, device=dev)
            if f:
                codes[:f] = sg.codes[:f]
                levels[:f] = sg.levels[:f]
                x[:f] = sg.x[:f]
            sg.codes, sg.levels, sg.x, sg.cap = codes, levels, x, cap
        T = len(sg.sizes)
        if sg.stats is None or 2 * (T + 1) > sg.stats.numel():
            stats = torch.zeros(
                2 * max(_STATS_STAGES, 2 * (T + 1)), dtype=torch.int32, device=self.device
            )
            if T:
                stats[: 2 * T] = sg.stats[: 2 * T]
            sg.stats = stats

    def sink(self, n: int):
        """Open a stage of ``n > 0`` points that the caller stores itself.

        Returns ``(codes, levels, x, stats, t, base, noff)``. Before the next call the
        caller must store point ``i`` at ``base + i`` as ``add`` would (``code - noff``,
        uint8 level, float32 value) and atomically fold max ``|code - radius|`` over
        non-outliers into ``stats[2 t]`` and the outlier count into ``stats[2 t + 1]``."""
        n = int(n)
        if n <= 0:
            raise ValueError("empty stages are not coded")
        if self._seg.fill and self._seg.fill + n > self.segment_points:
            self._close()
        self._reserve(n)
        sg = self._seg
        t, base = len(sg.sizes), sg.fill
        sg.sizes.append(n)
        sg.fill += n
        self._added += n
        return sg.codes, sg.levels, sg.x, sg.stats, t, base, self._noff

    def add(self, codes, levels, x) -> None:
        """Add one non-empty stage: codes (0 = outlier), uint8 levels, values.

        The inputs are copied."""
        n = int(codes.numel())
        codes, lv, xv = codes.reshape(-1), levels.reshape(-1), x.reshape(-1)
        if codes.dtype not in (torch.int32, torch.int64):
            codes = codes.to(torch.int32)
        if lv.dtype != torch.uint8:
            lv = lv.to(torch.uint8)
        if xv.dtype != torch.float32:
            xv = xv.to(torch.float32)
        sc, sl, sx, stats, t, f, noff = self.sink(n)
        if _triton_on(self.device):
            _add_kernel[(_cdiv(n, _ADD_BLOCK),)](
                codes.contiguous(),
                lv.contiguous(),
                xv.contiguous(),
                sc,
                sl,
                sx,
                stats,
                t,
                n,
                f,
                self.radius,
                noff,
                BLOCK=_ADD_BLOCK,
                num_warps=4,
            )
            return
        c = codes.to(torch.int64)
        sc[f : f + n] = (c - noff).to(sc.dtype)
        sl[f : f + n] = lv
        sx[f : f + n] = xv
        out = c == 0
        peak = torch.where(out, 0, (c - self.radius).abs()).max().to(torch.int32)
        stats[2 * t] = torch.maximum(stats[2 * t], peak)
        stats[2 * t + 1] += out.sum(dtype=torch.int32)

    def _drain(self) -> None:
        if self._pending is not None:
            fut, self._pending = self._pending, None
            self._parts.append(fut.result())

    def _close(self) -> None:
        seg = self._seg
        if not seg.sizes:
            return
        self._seg = _OpenSegment()
        args = (seg, self.radius, self._noff, self.n_max, self.device, self.backend)
        if not self.overlap:
            self._parts.append(_code_segment(*args))
            return
        ready = torch.cuda.Event()
        ready.record()
        self._drain()
        self._pending = _coder_pool().submit(_code_segment_async, *args, ready)

    def finish_parts(self) -> list[bytes]:
        """Code the last segment; return byte strings that join to ``finish()``."""
        self._close()
        self._drain()
        parts, self._parts = self._parts, []
        return [_NSEG.pack(len(parts))] + parts

    def finish(self) -> bytes:
        return b"".join(self.finish_parts())


class _Segment:
    __slots__ = ("T", "kexp", "shape", "shift", "outl_count", "outl_off", "n_outl", "dec")


def _parse_segment(payload, off: int, lc_dev, backend) -> tuple[_Segment, int]:
    """Parse the segment at ``off``; return it and the offset past it."""
    end = len(payload)
    if off + _HEAD.size > end:
        raise ValueError("truncated segment rANS header")
    sg = _Segment()
    T, n_outl = _HEAD.unpack_from(payload, off)
    off += _HEAD.size
    if T < 1:
        raise ValueError("corrupt segment rANS header")
    if off + 2 * T > end:
        raise ValueError("truncated segment rANS header")
    desc = np.frombuffer(payload, "<u2", count=T, offset=off).astype(np.int64)
    off += 2 * T
    has_out = (desc >> _OUT_SHIFT) & 1
    n_cnt = int(has_out.sum())
    if off + 4 * n_cnt > end:
        raise ValueError("truncated segment rANS header")
    counts = np.frombuffer(payload, "<u4", count=n_cnt, offset=off).astype(np.int64)
    off += 4 * n_cnt
    if int(counts.sum()) != n_outl or (n_cnt and int(counts.min()) == 0):
        raise ValueError("corrupt segment rANS outlier table")
    if off + 4 * n_outl > end:
        raise ValueError("truncated segment rANS block")
    sg.outl_off, sg.n_outl = off, int(n_outl)
    off += 4 * n_outl
    sg.kexp = (desc & 0xF).tolist()
    sg.shape = ((desc >> _SHAPE_SHIFT) & 0x1F).tolist()
    sg.shift = [unpack_shift(f) for f in (desc >> _SHIFT_SHIFT).tolist()]
    if any(k < 1 for k in sg.kexp) or any(s >= N_SHAPES for s in sg.shape):
        raise ValueError("corrupt segment rANS stage descriptor")
    cnt = iter(counts.tolist())
    sg.outl_count = [next(cnt) if h else 0 for h in has_out.tolist()]
    sg.T = int(T)
    sg.dec = lcrans.Decoder(payload, off, device=lc_dev, backend=backend)
    return sg, sg.dec.end


# 0-d CPU int32: a scalar operand on any device.
_ZERO = torch.zeros((), dtype=torch.int32)


class StageDecoder:
    """Replays ``StageEncoder`` one stage at a time on ``device``.

    Segments decode on ``coder_device`` if given, else on the GPU or host per segment.
    GPU-decoded segments never sync with the host; ``finish`` checks the streams."""

    def __init__(self, payload, off: int, device, radius: int, coder_device=None):
        dev = torch.device(device)
        if dev.type == "cuda" and dev.index is None:
            dev = torch.device("cuda", torch.cuda.current_device())
        self.device = dev
        self.radius = int(radius)
        self.payload = payload
        if coder_device is not None:
            lc_dev = torch.device(coder_device)
        elif dev.type == "cuda" and is_available(dev):
            lc_dev = dev
        else:
            lc_dev = torch.device("cpu")
        backend = "triton" if coder_device is not None and lc_dev.type == "cuda" else "auto"
        if off + _NSEG.size > len(payload):
            raise ValueError("truncated segment rANS block")
        (n_seg,) = _NSEG.unpack_from(payload, off)
        off += _NSEG.size
        if n_seg > (len(payload) - off) // _HEAD.size:
            raise ValueError("corrupt segment rANS segment count")
        self.segments: list[_Segment] = []
        for _ in range(n_seg):
            sg, off = _parse_segment(payload, off, lc_dev, backend)
            self.segments.append(sg)
        self.end = off
        self.models = {}
        for sg in self.segments:
            for k, s in zip(sg.kexp, sg.shape):
                m = self.models.get((k, s))
                if m is None:
                    m = self.models[(k, s)] = stage_model(k, s)
                if sg.dec.on_gpu:
                    m.device_tables(sg.dec.device)
        self.k = -1
        self.t = 0
        self._seg = None
        self._ok = None

    def _open(self, k: int) -> None:
        sg = self.segments[k]
        dev = self.device
        no = sg.n_outl
        self.outliers = None
        if no:
            h = torch.empty(no, dtype=torch.float32, pin_memory=dev.type == "cuda")
            h.numpy()[:] = np.frombuffer(self.payload, "<f4", count=no, offset=sg.outl_off)
            self.outliers = h.to(dev, non_blocking=True)
        self.o = 0
        self.k, self.t, self._seg = k, 0, sg

    def decode(self, levels):
        """Next stage's int32 codes (0 = outlier) given its uint8 ``levels``, and its
        float32 outliers (None if none). ValueError if the stream has no more stages."""
        if self._seg is None or self.t >= self._seg.T:
            if self.k + 1 >= len(self.segments):
                raise ValueError("segment rANS stream has fewer stages than the geometry")
            self._open(self.k + 1)
        sg = self._seg
        t = self.t
        self.t += 1
        kexp = sg.kexp[t]
        syms = sg.dec.decode(stage_rows(levels, sg.shift[t]), self.models[(kexp, sg.shape[t])])
        if self.t == sg.T:
            ok = sg.dec.close()
            if ok is False:
                raise ValueError("corrupt segment rANS stream")
            self._ok = ok if self._ok is None else self._ok & ok
            sg.dec = None
        # Symbol 0 is the outlier (code 0); else code = symbol + radius - 2**kexp.
        zero = syms == 0
        syms.add_(self.radius - (1 << kexp))
        codes = torch.where(zero, _ZERO, syms, out=syms)
        del zero
        k = sg.outl_count[t]
        outl = None
        if k:
            outl = self.outliers[self.o : self.o + k]
            self.o += k
        return codes, outl

    def finish(self) -> int:
        """Check the stream was consumed exactly (else ValueError); return its end offset."""
        if self._seg is not None and self.t != self._seg.T:
            raise ValueError("segment rANS stream has more stages than the geometry")
        if self.k + 1 != len(self.segments):
            raise ValueError("segment rANS stream has more stages than the geometry")
        if self._ok is not None and not bool(self._ok):
            raise ValueError("corrupt segment rANS stream")
        self.segments = []
        self._seg = self.outliers = None
        self.models = {}
        return self.end


_AVAIL: dict = {}
_AVAIL_LOCK = threading.RLock()


def is_available(device=None) -> bool:
    """Whether the GPU path runs on ``device`` (probed once per device)."""
    if not _HAVE_TRITON or not torch.cuda.is_available():
        return False
    dev = torch.device(device if device is not None else "cuda")
    if dev.type != "cuda":
        return False
    if dev.index is None:
        dev = torch.device("cuda", torch.cuda.current_device())
    key = str(dev)
    with _AVAIL_LOCK:
        if key not in _AVAIL:
            _AVAIL[key] = False  # during the probe, which codes on the host
            try:
                _probe(dev)
                _AVAIL[key] = True
            except Exception as exc:  # pragma: no cover - environment specific
                import warnings

                warnings.warn(f"GPU rANS unavailable ({exc!r}); coding on the host")
                _AVAIL[key] = False
        return _AVAIL[key]


def _probe(dev) -> None:
    g = np.random.default_rng(0)
    radius = DEFAULT_RADIUS
    with torch.cuda.device(dev):
        enc = StageEncoder(dev, radius, n_max=72, segment_points=400)
        stages = []
        for n, b in ((5, 0.5), (300, 3.0), (70, 40.0), (2000, 3.0)):
            q = np.rint(g.laplace(0, b, n)).astype(np.int64)
            c = np.where(np.abs(q) < 200, q + radius, 0).astype(np.int32)
            lv = g.integers(0, N_LEVELS, n).astype(np.uint8)
            x = g.standard_normal(n).astype(np.float32)
            stages.append((c, lv, x))
            enc.add(
                torch.from_numpy(c).to(dev),
                torch.from_numpy(lv).to(dev),
                torch.from_numpy(x).to(dev),
            )
        blob = enc.finish()
        dec = StageDecoder(blob, 0, dev, radius, coder_device=dev)
        for c, lv, x in stages:
            got, outl = dec.decode(torch.from_numpy(lv).to(dev))
            want = x[c == 0]
            if not np.array_equal(got.cpu().numpy(), c) or not np.array_equal(
                np.zeros(0, np.float32) if outl is None else outl.cpu().numpy(), want
            ):
                raise RuntimeError("GPU rANS probe round trip mismatch")
        if dec.finish() != len(blob):
            raise RuntimeError("GPU rANS probe length mismatch")


if _HAVE_TRITON:
    from ..kernels.fast_launch import accelerate as _accelerate

    _accelerate(_add_kernel)
