"""Fused Triton per-chunk-stage kernel (CUDA only), bit-identical to ``gnn.stages``."""
from __future__ import annotations

import torch

from ._triton_env import setup_env as _setup_env
from .fast_launch import fast as _fast
from ..levels import slice_count

_setup_env()

try:
    import triton
    import triton.language as tl
    from triton.language.extra import libdevice

    _HAVE_TRITON = True
except Exception:  # pragma: no cover - depends on the install
    triton = tl = libdevice = None
    _HAVE_TRITON = False

_HEAD = 8
_PER_AXIS = 8
_BLOCK = 256
_WARPS = 4

MODE_ENCODE = 0
MODE_LEVELS = 1
MODE_DECODE = 2

EXACT_INT, EXACT_F16 = 1, 2  # ``exact`` output-kind check (0: none)


def row_width(ndim: int) -> int:
    return _HEAD + _PER_AXIS * ndim


if _HAVE_TRITON:

    @triton.jit
    def class_addr(row, offs, vstr_ptr, rstr_ptr, rbase, nd):
        """(source offset, recon offset, coded slot, full-layout row) of ``offs``."""
        step = tl.load(row + 2)
        cidx = tl.load(row + 0) + offs * 0
        fidx = tl.load(row + 7) + offs * 0
        vaddr = offs * 0
        raddr = rbase + offs * 0
        for j in range(nd):
            col = row + 8 + 8 * j
            m = (offs // tl.load(col + 2)) % tl.load(col + 1)
            g = tl.load(col + 0) + step * m
            vaddr += g * tl.load(vstr_ptr + j)
            raddr += g * tl.load(rstr_ptr + j)
            cidx += m * tl.load(col + 3)
            fidx += m * tl.load(col + 7)
        return vaddr, raddr, cidx, fidx

    @triton.jit
    def upper_count(thr_ptr, v, mask):
        """``torch.bucketize(v, thr, right=True)`` for sorted float32 ``thr`` (63,);
        NaN lands on the top level, as in torch."""
        lo = tl.zeros(v.shape, dtype=tl.int32)
        hi = tl.full(v.shape, 63, tl.int32)
        for _ in tl.static_range(6):
            live = lo < hi
            mid = (lo + hi) // 2
            t = tl.load(thr_ptr + mid, mask=mask & live, other=0.0)
            go = (t > v) == 0
            lo = tl.where(live & go, mid + 1, lo)
            hi = tl.where(live & (go == 0), mid, hi)
        return lo

    @triton.jit
    def _scale_level(sc, thr_ptr, mask):
        return upper_count(thr_ptr, sc, mask)

    @triton.jit(
        do_not_specialize=[
            "row0", "rbase", "g_slot", "g_host",
            "outl_ptr", "has_out", "n_out", "radius", "mode", "exact", "nd", "W",
            "sbase", "cofs", "t", "has_stats",
        ]
    )
    def _stage_kernel(
        desc_ptr,  # int64 (rows, W)
        row0,
        vstr_ptr,  # int64 (ND,) strides of v and raw
        v_ptr,  # float32 chunk block
        raw_ptr,  # float64 raw-unit chunk block
        rstr_ptr,  # int64 (ND,)
        rec_ptr,  # float32 field reconstruction
        rbase,
        p_ptr,  # float32 full-layout rows
        b_ptr,
        ip1_ptr,
        ip2_ptr,
        ip3_ptr,  # float32 compact
        g_ptr,  # int64
        g_slot,
        g_host,  # gate word = g_ptr[g_slot] | g_host
        k_ptr,  # float64 ``stage_consts``
        thr_ptr,  # float32 (63,)
        codes_ptr,  # int16/int32 compact
        lev_ptr,  # uint8 compact
        xc_ptr,  # float32 compact
        sbase,
        cofs,  # stored code = code - cofs
        stats_ptr,  # int32 (stages, 2)
        t,
        has_stats,
        outl_ptr,  # float32 outliers in scan order
        rank_ptr,  # int64 inclusive outlier counts
        has_out,
        n_out,
        err_ptr,  # int32
        radius,
        mode,
        exact,
        nd,
        W,
        BLOCK: tl.constexpr,
    ):
        """Replays the torch helpers op for op: float64 where they use it, no fp
        contraction, ``x * (1 / w)`` for division by a scalar."""
        pid = tl.program_id(0)
        row = desc_ptr + (row0 + tl.program_id(1)) * W
        size = tl.load(row + 1)
        start = pid.to(tl.int64) * BLOCK
        if start < size:
            offs = start + tl.arange(0, BLOCK).to(tl.int64)
            mask = offs < size
            vaddr, raddr, cidx, fidx = class_addr(
                row, offs, vstr_ptr, rstr_ptr, rbase, nd
            )
            b = tl.load(b_ptr + fidx, mask=mask, other=1.0)
            gw = tl.load(g_ptr + g_slot) | g_host
            gt = (gw >> 4) & 15
            gsh = gw & 15
            gdir = (gw >> 10) & 1
            gkind = (gw >> 8) & 3
            eb = tl.load(k_ptr + 0)
            one = tl.full([], 1, tl.int64)
            thr = (eb * (one << gt).to(tl.float64)).to(tl.float32)
            below = b < thr
            gm = mask & (gt > 0) & (below != (gdir != 0))
            pw = (1.0 / (one << gsh).to(tl.float64)).to(tl.float32)
            sc = tl.where(gm, b * pw, b)
            if mode != 2:
                lvl = _scale_level(sc, thr_ptr, mask)
                tl.store(lev_ptr + sbase + cidx, lvl.to(tl.uint8), mask=mask)
            if mode != 1:
                p = tl.load(p_ptr + fidx, mask=mask, other=0.0)
                if gt > 0:
                    if gkind == 2:
                        ipv = tl.load(ip2_ptr + cidx, mask=gm, other=0.0)
                    elif gkind == 3:
                        ipv = tl.load(ip3_ptr + cidx, mask=gm, other=0.0)
                    else:
                        ipv = tl.load(ip1_ptr + cidx, mask=gm, other=0.0)
                    p = tl.where(gm, ipv, p)
                w = tl.load(k_ptr + 1)
                pd = p.to(tl.float64)
                if mode == 0:
                    x = tl.load(v_ptr + vaddr, mask=mask, other=0.0)
                    inv_w = tl.load(k_ptr + 2)
                    q = libdevice.rint((x.to(tl.float64) - pd) * inv_w)
                    in_range = tl.abs(q) < radius
                    qi = tl.where(in_range, q, 0.0).to(tl.int64)
                    codes = tl.where(in_range, qi + radius, 0)
                    rc = (pd + w * (codes - radius).to(tl.float64)).to(tl.float32)
                    if exact != 0:
                        # must match quantizer.cast_output
                        span = tl.load(k_ptr + 4)
                        off = tl.load(k_ptr + 5)
                        v = rc.to(tl.float64) * span + off
                        if exact == 1:
                            out = libdevice.rint(v)
                        else:
                            out = v.to(tl.float32).to(tl.float16).to(tl.float64)
                        raw = tl.load(raw_ptr + vaddr, mask=mask, other=0.0)
                        err = tl.abs(raw - (out - off))
                        ok = in_range & (err <= tl.load(k_ptr + 6))
                    else:
                        ebf = tl.load(k_ptr + 3).to(tl.float32)
                        ok = in_range & (tl.abs(x - rc) <= ebf)
                    codes = tl.where(ok, codes, 0)
                    rec = tl.where(codes == 0, x, rc)
                    tl.store(
                        codes_ptr + sbase + cidx,
                        (codes - cofs).to(codes_ptr.dtype.element_ty),
                        mask=mask,
                    )
                    tl.store(xc_ptr + sbase + cidx, x, mask=mask)
                    if has_stats != 0:
                        # (max |code - radius| over regular codes, outlier count)
                        reg = mask & (codes != 0)
                        peak = tl.max(tl.where(reg, tl.abs(codes - radius), 0), 0)
                        tl.atomic_max(stats_ptr + 2 * t, peak.to(tl.int32))
                        n0 = tl.sum((mask & (codes == 0)).to(tl.int32), 0)
                        tl.atomic_add(stats_ptr + 2 * t + 1, n0)
                else:
                    codes = tl.load(codes_ptr + cidx, mask=mask, other=0).to(tl.int64)
                    rec = (pd + w * (codes - radius).to(tl.float64)).to(tl.float32)
                    is_out = mask & (codes == 0)
                    if has_out != 0:
                        k = tl.load(rank_ptr + cidx, mask=is_out, other=1)
                        have = k <= n_out
                        o = tl.load(outl_ptr + (k - 1), mask=is_out & have, other=0.0)
                        rec = tl.where(is_out, o, rec)
                        short = is_out & (have == 0)
                    else:
                        short = is_out
                    if tl.max(short.to(tl.int32), axis=0) != 0:
                        tl.atomic_max(err_ptr, 1, sem="relaxed")
                tl.store(rec_ptr + raddr, rec, mask=mask)


    _STAGE = _fast(
        _stage_kernel, BLOCK=_BLOCK, num_warps=_WARPS, enable_fp_fusion=False
    )


def class_rows(lay, full, cshape, center):
    """(rows, max class size) of one sub-stage; ``full``: the model rows' layout
    (None: ``lay``). An int64 row is::

        head  : coded offset, size, step, s, first odd axis, last odd axis,
                n_cubic, full-layout offset
        axis j: start, size, div, coded stride, parity, n_p1, n_p3,
                full-layout stride
    """
    ndim = len(cshape)
    s = lay.stride
    rows, max_size = [], 0
    fulls = lay.classes if full is None else full.classes
    for cl, fcl in zip(lay.classes, fulls):
        if cl.size == 0:
            continue
        axes = cl.axes
        divs = [1] * ndim
        for j in range(ndim - 2, -1, -1):
            divs[j] = divs[j + 1] * cl.sizes[j + 1]
        n_cubic = len(axes) if center == 0 else 1
        foff = fcl.offset + sum(
            ((b - fb) // cl.step) * fst
            for b, fb, fst in zip(cl.starts, fcl.starts, fcl.strides)
        )
        row = [cl.offset, cl.size, cl.step, s, axes[0], axes[-1], n_cubic, foff]
        for j in range(ndim):
            cnt = cl.sizes[j]
            n_p1 = min(cnt, slice_count(cshape[j], 2 * s, 2 * s))
            n_p3 = min(n_p1, slice_count(cshape[j], 4 * s, 2 * s))
            row += [
                cl.starts[j], cnt, divs[j], cl.strides[j], cl.parity[j], n_p1, n_p3,
                fcl.strides[j],
            ]
        rows.append(row)
        max_size = max(max_size, cl.size)
    return rows, max_size


def to_device(t, device):
    return t.pin_memory().to(device, non_blocking=True)


class GeomTable:
    """Device descriptor rows of a chunk geometry; ``stages[s]`` is
    ``(row0, n_classes, max_class_size)``."""

    __slots__ = ("desc", "stages", "ndim")

    def __init__(self, layouts, full_layouts, cshape, center, device):
        rows, stages = [], [(0, 0, 0)]
        for s in range(1, len(layouts)):
            full = None if full_layouts is layouts else full_layouts[s]
            r, mx = class_rows(layouts[s], full, cshape, center)
            stages.append((len(rows), len(r), mx))
            rows += r
        self.ndim = len(cshape)
        self.stages = stages
        self.desc = (
            to_device(torch.tensor(rows, dtype=torch.int64), device)
            if rows
            else torch.zeros((1, row_width(self.ndim)), dtype=torch.int64, device=device)
        )


_TABLES: dict = {}


def geom_table(geom, device) -> GeomTable:
    key = (str(device), geom.key, int(geom.center))
    hit = _TABLES.get(key)
    if hit is None:
        if len(_TABLES) >= 1024:
            _TABLES.clear()
        hit = _TABLES[key] = GeomTable(
            geom.layouts, geom.full_layouts, geom.cshape, geom.center, device
        )
    return hit


_STRIDES: dict = {}


def strides_of(t) -> torch.Tensor:
    """Device int64 strides of ``t``'s spatial axes (axis 0 is C)."""
    st = tuple(t.stride()[1:])
    key = (str(t.device), st)
    hit = _STRIDES.get(key)
    if hit is None:
        if len(_STRIDES) >= 256:
            _STRIDES.clear()
        hit = _STRIDES[key] = to_device(torch.tensor(st, dtype=torch.int64), t.device)
    return hit


_CONSTS: dict = {}


def stage_consts(device, eb: float, exact=None) -> torch.Tensor:
    """Device float64 ``[eb, 2 eb, 1 / (2 eb), float32(eb), span, offset,
    eb * span]``; ``exact``: the ``round_output`` triple or None."""
    import numpy as np

    span, off = (exact[0], exact[1]) if exact else (1.0, 0.0)
    key = (str(device), float(eb), float(span), float(off))
    hit = _CONSTS.get(key)
    if hit is None:
        w = 2.0 * float(eb)
        vals = [
            float(eb), w, 1.0 / w, float(np.float32(eb)), float(span), float(off),
            float(np.float64(eb) * np.float64(span)),
        ]
        if len(_CONSTS) >= 1024:
            _CONSTS.clear()
        hit = _CONSTS[key] = to_device(torch.tensor(vals, dtype=torch.float64), device)
    return hit


_DUMMY: dict = {}


def dummy(device, dtype) -> torch.Tensor:
    key = (str(device), dtype)
    hit = _DUMMY.get(key)
    if hit is None:
        hit = _DUMMY[key] = torch.zeros(1, dtype=dtype, device=device)
    return hit


def _err_sink(device) -> torch.Tensor:
    key = (str(device), "err_sink")
    hit = _DUMMY.get(key)
    if hit is None:
        hit = _DUMMY[key] = torch.zeros(1, dtype=torch.int32, device=device)
    return hit


def dummy_strides(device, ndim) -> torch.Tensor:
    key = (str(device), "strides", int(ndim))
    hit = _DUMMY.get(key)
    if hit is None:
        hit = _DUMMY[key] = torch.zeros(ndim, dtype=torch.int64, device=device)
    return hit


class _Dev:
    __slots__ = ("f32", "f64", "i64", "i32", "u8", "err")

    def __init__(self, device):
        self.f32 = dummy(device, torch.float32)
        self.f64 = dummy(device, torch.float64)
        self.i64 = dummy(device, torch.int64)
        self.i32 = dummy(device, torch.int32)
        self.u8 = dummy(device, torch.uint8)
        self.err = _err_sink(device)


_DEVS: dict = {}


def _dev(device) -> _Dev:
    hit = _DEVS.get(device)
    if hit is None:
        hit = _DEVS[device] = _Dev(device)
    return hit


class Chunk:
    """One chunk's launch context; encoder only: float32 ``vblock``, float64
    ``raw``."""

    __slots__ = ("table", "recon", "rstr", "rbase", "vblock", "vstr", "raw", "d")

    def __init__(self, table, recon_t, origins, vblock=None, raw=None):
        dev = recon_t.device
        self.table = table
        self.recon = recon_t
        self.rstr = strides_of(recon_t)
        self.rbase = _rbase(recon_t, origins)
        self.vblock = vblock
        self.vstr = (
            strides_of(vblock) if vblock is not None else dummy_strides(dev, table.ndim)
        )
        self.raw = raw
        self.d = _dev(dev)


def _launch(ck, s, mode, *, p, b, ip1=None, ip2=None, ip3=None, g_buf=None,
            g_slot=0, g_host=0, consts, thr, codes=None, levels=None, xc=None,
            sbase=0, cofs=0, stats=None, t=0, outl=None, rank=None, radius=0,
            exact=0, err=None):
    table = ck.table
    row0, n_cls, max_size = table.stages[s]
    if not n_cls:
        return
    d = ck.d
    f32 = d.f32
    enc = mode == MODE_ENCODE
    nd = table.ndim
    _STAGE(
        (triton.cdiv(max_size, _BLOCK), n_cls),
        table.desc, row0, ck.vstr,
        ck.vblock if enc else f32,
        ck.raw if (enc and ck.raw is not None) else d.f64,
        ck.rstr, ck.recon, ck.rbase,
        f32 if p is None else p, b,
        f32 if ip1 is None else ip1,
        f32 if ip2 is None else ip2,
        f32 if ip3 is None else ip3,
        d.i64 if g_buf is None else g_buf, g_slot, g_host,
        consts, thr,
        d.i32 if codes is None else codes,
        d.u8 if levels is None else levels,
        f32 if xc is None else xc,
        sbase, cofs,
        d.i32 if stats is None else stats, t, int(stats is not None),
        f32 if outl is None else outl,
        d.i64 if rank is None else rank,
        int(outl is not None),
        0 if outl is None else outl.numel(),
        d.err if err is None else err,
        radius, mode, exact, nd, row_width(nd),
    )  # fmt: skip


def _rbase(recon_t, origins):
    return sum(int(o) * int(st) for o, st in zip(origins, recon_t.stride()[1:]))


def encode_chunk(ck, s, n, *, p, b, ips, g_buf, g_slot, consts, thr, radius, exact,
                 sink=None):
    """Gate apply, quantize, recon scatter and levels for stage ``s`` (``n``
    points); returns compact ``(codes int32, levels uint8, x float32)``, or None
    with ``sink`` (a ``gpu_rans.StageEncoder``, written as ``add`` would)."""
    ip1, ip2, ip3 = ips if ips else (None, None, None)
    if sink is not None:
        codes, levels, xc, stats, t, base, cofs = sink.sink(n)
        _launch(
            ck, s, MODE_ENCODE, p=p, b=b, ip1=ip1, ip2=ip2, ip3=ip3, g_buf=g_buf,
            g_slot=g_slot, consts=consts, thr=thr, codes=codes, levels=levels,
            xc=xc, sbase=base, cofs=cofs, stats=stats, t=t, radius=radius,
            exact=exact,
        )
        return None
    dev = ck.recon.device
    codes = torch.empty(n, dtype=torch.int32, device=dev)
    levels = torch.empty(n, dtype=torch.uint8, device=dev)
    xc = torch.empty(n, dtype=torch.float32, device=dev)
    _launch(
        ck, s, MODE_ENCODE, p=p, b=b, ip1=ip1, ip2=ip2, ip3=ip3, g_buf=g_buf,
        g_slot=g_slot, consts=consts, thr=thr, codes=codes, levels=levels, xc=xc,
        radius=radius, exact=exact,
    )
    return codes, levels, xc


def levels_chunk(ck, s, n, *, b, g_host, consts, thr):
    """Decoder's compact uint8 scale levels."""
    levels = torch.empty(n, dtype=torch.uint8, device=b.device)
    _launch(
        ck, s, MODE_LEVELS, p=None, b=b, g_host=g_host, consts=consts, thr=thr,
        levels=levels,
    )
    return levels


def decode_chunk(ck, s, *, p, b, ip, g_host, consts, thr, codes, outl, radius,
                 err=None):
    """Gated prediction, dequantize, outliers and recon scatter for stage ``s``.
    Sets device int32 ``err`` to 1 if ``outl`` is too short. No host sync."""
    rank = None
    if outl is not None:
        rank = torch.cumsum(codes == 0, 0)
    _launch(
        ck, s, MODE_DECODE, p=p, b=b, ip1=ip, ip2=ip, ip3=ip, g_host=g_host,
        consts=consts, thr=thr, codes=codes, outl=outl, rank=rank, radius=radius,
        err=err,
    )


def is_available(device, ndim: int = 1) -> bool:
    """True when this module's and ``gate_kernels``' kernels run on ``device``."""
    device = torch.device(device)
    if device.type != "cuda" or not _HAVE_TRITON:
        return False
    key = (str(device), int(ndim))
    ok = _AVAILABLE.get(key)
    if ok is None:
        ok = _AVAILABLE[key] = _probe(device, int(ndim))
    return ok


_AVAILABLE: dict = {}


class _ToyGeom:
    def __init__(self, cshape):
        from ..levels import gate_center, stage_layouts

        self.cshape = cshape
        self.origins = (0,) * len(cshape)
        self.layouts = self.full_layouts = stage_layouts(cshape, 1, 2)
        self.counts = [lay.size for lay in self.layouts]
        self.center = gate_center(len(cshape))
        self.key = ("probe", cshape)


class _ProbeSink:
    def __init__(self, device):
        self.device = device

    def sink(self, n):
        dev = self.device
        return (
            torch.zeros(n, dtype=torch.int16, device=dev),
            torch.zeros(n, dtype=torch.uint8, device=dev),
            torch.zeros(n, dtype=torch.float32, device=dev),
            torch.zeros(2, dtype=torch.int32, device=dev),
            0, 0, 1 << 15,
        )


def _probe(device, ndim: int) -> bool:
    try:
        from . import gate_kernels as gk

        geom = _ToyGeom((3,) * ndim)
        table = geom_table(geom, device)
        n = geom.counts[1]
        recon = torch.zeros((1, *geom.cshape), dtype=torch.float32, device=device)
        x = torch.rand((1, *geom.cshape), device=device)
        p = torch.zeros((1, n), device=device)
        b = torch.ones((1, n), device=device)
        thr = torch.linspace(0.1, 2.0, 63, device=device)
        grid = torch.linspace(0.1, 2.0, 64, dtype=torch.float64, device=device)
        ebc = torch.tensor([0.1, 0.2], dtype=torch.float64, device=device)
        g = torch.zeros(1, dtype=torch.int64, device=device)
        ck = Chunk(table, recon, geom.origins, x)
        ips = gk.interp_chunk(ck, 1, n, geom.center, (1, 2, 3))
        ips = (ips[1], ips[2], ips[3])
        gk.gate_select(
            table, 1, vblock=x, p=p, b=b, ips=ips, thresholds=thr, grid=grid,
            ebc=ebc, radius=8, g_buf=g, g_slot=0,
        )
        consts = stage_consts(device, 0.1)
        codes, _lv, _x = encode_chunk(
            ck, 1, n, p=p, b=b, ips=ips, g_buf=g, g_slot=0, consts=consts, thr=thr,
            radius=8, exact=0,
        )
        encode_chunk(
            ck, 1, n, p=p, b=b, ips=ips, g_buf=g, g_slot=0, consts=consts, thr=thr,
            radius=8, exact=0, sink=_ProbeSink(device),
        )
        levels_chunk(ck, 1, n, b=b, g_host=0, consts=consts, thr=thr)
        decode_chunk(
            ck, 1, p=p, b=b, ip=ips[0], g_host=0, consts=consts, thr=thr,
            codes=codes, outl=None, radius=8,
        )
        torch.cuda.synchronize(device)
        return True
    except Exception:  # pragma: no cover - depends on the install
        return False
