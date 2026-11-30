"""Triton kernels of the codec gate (CUDA only), bit-identical to ``gnn.gate``."""
from __future__ import annotations

import threading

import torch

from ._triton_env import setup_env as _setup_env

from . import stage_kernels as _sk
from .fast_launch import fast as _fast


_setup_env()

try:
    import triton
    import triton.language as tl
    from triton.language.extra import libdevice

    _HAVE_TRITON = True
except Exception:  # pragma: no cover - depends on the install
    triton = tl = libdevice = None
    _HAVE_TRITON = False

_class_addr = _sk.class_addr if _HAVE_TRITON else None
_upper_count = _sk.upper_count if _HAVE_TRITON else None

_BLOCK = 256
_WARPS = 4


if _HAVE_TRITON:

    @triton.jit(
        do_not_specialize=[
            "rbase", "rstride_c", "row0", "ostride_c", "kmask", "center", "nd", "W"
        ]
    )
    def _gate_interp_kernel(
        rec_ptr,  # float32 (C, *shape)
        rstr_ptr,  # int64 (ND,)
        rbase,
        rstride_c,
        desc_ptr,  # int64 (rows, W)
        row0,
        out1_ptr,
        out2_ptr,
        out3_ptr,  # float32 (C, n_stage)
        ostride_c,
        kmask,  # bit k-1: write kind k
        center,  # cubic: 0 average of the odd axes, 1 first odd axis, 2 last
        nd,
        W,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        cls = tl.program_id(1)
        ch = tl.program_id(2).to(tl.int64)
        row = desc_ptr + (row0 + cls) * W
        k1 = (kmask & 1) != 0
        k2 = (kmask & 2) != 0
        k3 = (kmask & 4) != 0
        size = tl.load(row + 1)
        start = pid.to(tl.int64) * BLOCK
        if start < size:
            offs = start + tl.arange(0, BLOCK).to(tl.int64)
            mask = offs < size
            step = tl.load(row + 2)
            s = tl.load(row + 3)
            first = tl.load(row + 4)
            last = tl.load(row + 5)
            n_c = tl.load(row + 6)
            raddr = rbase + ch * rstride_c + offs * 0
            oidx = tl.load(row + 0) + offs * 0
            for j in range(nd):
                col = row + 8 + 8 * j
                m_j = (offs // tl.load(col + 2)) % tl.load(col + 1)
                raddr += (tl.load(col + 0) + step * m_j) * tl.load(rstr_ptr + j)
                oidx += m_j * tl.load(col + 3)
            cub = tl.zeros([BLOCK], dtype=tl.float64)
            lin2 = tl.zeros([BLOCK], dtype=tl.float64)
            lin3 = tl.zeros([BLOCK], dtype=tl.float64)
            have_c = tl.full([], 0, tl.int32)
            for j in range(nd):
                col = row + 8 + 8 * j
                if tl.load(col + 4) != 0:
                    m = (offs // tl.load(col + 2)) % tl.load(col + 1)
                    np1 = tl.load(col + 5)
                    np3 = tl.load(col + 6)
                    astr = tl.load(rstr_ptr + j)
                    has_p1 = m < np1
                    has_m3 = m >= 1
                    has_p3 = m < np3
                    m1 = tl.load(rec_ptr + raddr - s * astr, mask=mask, other=0.0)
                    p1 = tl.load(rec_ptr + raddr + s * astr, mask=mask & has_p1, other=0.0)
                    m3 = tl.load(
                        rec_ptr + raddr - 3 * s * astr, mask=mask & has_m3, other=0.0
                    )
                    p3 = tl.load(
                        rec_ptr + raddr + 3 * s * astr, mask=mask & has_p3, other=0.0
                    )
                    m1 = m1.to(tl.float64)
                    p1 = p1.to(tl.float64)
                    m3 = m3.to(tl.float64)
                    p3 = p3.to(tl.float64)
                    lin = 0.5 * (m1 + p1)
                    near = tl.where(np1 > 0, 1.5 * m1 - 0.5 * m3, m1)
                    lin_c = tl.where(has_p1, lin, near)
                    if k2 & (j == first):
                        lin2 = lin_c
                    if k3 & (j == last):
                        lin3 = lin_c
                    if k1:
                        want_c = (
                            (center == 0)
                            | ((center == 1) & (j == first))
                            | ((center == 2) & (j == last))
                        )
                        if want_c:
                            bulk = (((-m3) + 9.0 * m1) + 9.0 * p1 - p3) / 16.0
                            head = (3.0 * m1 + 6.0 * p1 - p3) / 8.0
                            head = tl.where(np3 > 0, head, lin)
                            trail = ((-m3) + 6.0 * m1 + 3.0 * p1) / 8.0
                            c = tl.where(m == 0, head, tl.where(has_p3, bulk, trail))
                            c = tl.where(has_p1, c, near)
                            cub = tl.where(have_c != 0, cub + c, c)
                            have_c = tl.full([], 1, tl.int32)
            out_off = ch * ostride_c + oidx
            if k1:
                if n_c > 1:
                    cub = cub / n_c.to(tl.float64)
                tl.store(out1_ptr + out_off, cub.to(tl.float32), mask=mask)
            if k2:
                tl.store(out2_ptr + out_off, lin2.to(tl.float32), mask=mask)
            if k3:
                tl.store(out3_ptr + out_off, lin3.to(tl.float32), mask=mask)


    @triton.jit
    def _gate_bits_row(r, two_eb, eb, radius, bq, a1, e2):
        """``_laplace_bits_t``; must replay the torch op chain op for op."""
        k = libdevice.rint(r.to(tl.float64) * (1.0 / two_eb))
        t = ((k * 2.0 - 1.0) * eb) / bq
        p = tl.where(k == 0.0, a1, (0.5 * libdevice.exp(-t)) * e2)
        reg = -libdevice.log2(p)
        reg = tl.where(reg > 24.0, 24.0, reg)  # NaN-propagating
        reg = tl.where(k >= radius, 56.0, reg)
        return reg + 0.0  # torch's .sum over a size-1 axis

    @triton.jit
    def _gate_scale_row(b, thr_ptr, grid_ptr, eb, two_eb, mask):
        """``bq``, ``-expm1(-eb/bq)``, ``-expm1(-2 eb/bq)``."""
        lvl = _upper_count(thr_ptr, b, mask)
        bq = tl.load(grid_ptr + lvl, mask=mask, other=1.0)
        inv = 1.0 / bq
        a1 = -libdevice.expm1(inv * -eb)
        e2 = -libdevice.expm1(inv * -two_eb)
        return bq, a1, e2

    @triton.jit
    def _gate_acc(ws_ptr, r: tl.constexpr, rate, valid, sel, ks):
        """Add fixed-point (``_GATE_FX_BITS``) sums to row ``r``; 1 on a NaN rate."""
        good = valid & (rate == rate)
        fx = libdevice.rint(tl.where(good, rate, 0.0) * 16777216.0).to(tl.int64)
        cum = tl.sum(tl.where(sel, fx[:, None], 0), axis=0)
        tl.atomic_add(ws_ptr + r * 16 + ks, cum, mask=ks < 13, sem="relaxed")
        return tl.max((valid & (rate != rate)).to(tl.int32), axis=0)

    @triton.jit(
        do_not_specialize=["row0", "thr_ptr", "grid_ptr", "ebc_ptr", "radius", "nd", "W"]
    )
    def _gate_sum_kernel(
        desc_ptr,  # int64 (rows, W)
        row0,
        vstr_ptr,  # int64 (ND,)
        v_ptr,  # float32 chunk block
        p_ptr,  # float32 full-layout rows
        b_ptr,
        c1_ptr,
        c2_ptr,
        c3_ptr,  # float32 compact
        thr_ptr,  # float32 (63,)
        grid_ptr,  # float64 (64,)
        ebc_ptr,  # float64 [eb, 2 * eb]
        ws_ptr,  # int64 (256,): 13 rate rows x 16 buckets, then NaN flag
        radius,
        nd,
        W,
        BLOCK: tl.constexpr,
    ):
        row = desc_ptr + (row0 + tl.program_id(1)) * W
        size = tl.load(row + 1)
        start = tl.program_id(0).to(tl.int64) * BLOCK
        if start < size:
            offs = start + tl.arange(0, BLOCK).to(tl.int64)
            mask = offs < size
            vaddr, _r, cidx, fidx = _class_addr(row, offs, vstr_ptr, vstr_ptr, 0, nd)
            eb = tl.load(ebc_ptr)
            two_eb = tl.load(ebc_ptr + 1)
            rad = radius.to(tl.float64)
            x = tl.load(v_ptr + vaddr, mask=mask, other=0.0)
            b = tl.load(b_ptr + fidx, mask=mask, other=1.0)
            r = tl.abs(x - tl.load(p_ptr + fidx, mask=mask, other=0.0))
            # bucketize(b.double(), eb * 2**T), T = 2..13; NaN to the top bucket
            bd = b.to(tl.float64)
            bucket = tl.zeros([BLOCK], dtype=tl.int32)
            for t in tl.static_range(12):
                bucket += ((eb * (4 << t)) >= bd) == 0
            ks = tl.arange(0, 16)
            sel = bucket[:, None] <= ks[None, :]
            bq0, a10, e20 = _gate_scale_row(b, thr_ptr, grid_ptr, eb, two_eb, mask)
            bad = _gate_acc(
                ws_ptr, 0, _gate_bits_row(r, two_eb, eb, rad, bq0, a10, e20), mask, sel, ks
            )
            bq2, a12, e22 = _gate_scale_row(b * 0.25, thr_ptr, grid_ptr, eb, two_eb, mask)
            bq4, a14, e24 = _gate_scale_row(b * 0.0625, thr_ptr, grid_ptr, eb, two_eb, mask)
            bq6, a16, e26 = _gate_scale_row(b * 0.015625, thr_ptr, grid_ptr, eb, two_eb, mask)
            for c in tl.static_range(3):
                if c == 0:
                    ip = tl.load(c1_ptr + cidx, mask=mask, other=0.0)
                elif c == 1:
                    ip = tl.load(c2_ptr + cidx, mask=mask, other=0.0)
                else:
                    ip = tl.load(c3_ptr + cidx, mask=mask, other=0.0)
                rc = tl.abs(x - ip)
                bad |= _gate_acc(
                    ws_ptr, 1 + 4 * c,
                    _gate_bits_row(rc, two_eb, eb, rad, bq0, a10, e20), mask, sel, ks,
                )
                bad |= _gate_acc(
                    ws_ptr, 2 + 4 * c,
                    _gate_bits_row(rc, two_eb, eb, rad, bq2, a12, e22), mask, sel, ks,
                )
                bad |= _gate_acc(
                    ws_ptr, 3 + 4 * c,
                    _gate_bits_row(rc, two_eb, eb, rad, bq4, a14, e24), mask, sel, ks,
                )
                bad |= _gate_acc(
                    ws_ptr, 4 + 4 * c,
                    _gate_bits_row(rc, two_eb, eb, rad, bq6, a16, e26), mask, sel, ks,
                )
            if bad != 0:
                tl.atomic_max(ws_ptr + 13 * 16, bad.to(tl.int64), sem="relaxed")

    @triton.jit(do_not_specialize=["g_slot"])
    def _gate_choose_kernel(ws_ptr, g_ptr, g_slot):
        """``gnn.gate._gate_choose``; writes ``g_ptr[g_slot]``, zeroes ``ws``."""
        idx = tl.arange(0, 512)
        q = idx // 16  # side * 12 + candidate * 4 + shift
        k = idx % 16
        valid = (q < 24) & (k < 12)
        cr = q % 12
        base = tl.load(ws_ptr + k, mask=valid, other=0)
        ci = tl.load(ws_ptr + (cr + 1) * 16 + k, mask=valid, other=0)
        ci_last = tl.load(ws_ptr + (cr + 1) * 16 + 12, mask=valid, other=0)
        tot = tl.load(ws_ptr + 12)
        bad = tl.load(ws_ptr + 13 * 16)
        low = (tot - base) + ci
        high = base + (ci_last - ci)
        cost = tl.where(q < 12, low, high)
        cost = tl.where(valid, cost, 9223372036854775807)
        mv = tl.min(cost, axis=0)
        fi = tl.argmin(cost, axis=0, tie_break_left=True)
        fq = fi // 16
        fk = fi % 16
        side_row = fq % 12
        word = (
            ((fq // 12) << 10) + (side_row // 4 + 1) * 256 + (fk + 2) * 16
            + (side_row % 4) * 2
        )
        fired = (mv < tot) & (bad == 0)
        tl.store(g_ptr + g_slot, tl.where(fired, word, 0).to(tl.int64))
        tl.debug_barrier()
        z = tl.arange(0, 256)
        tl.store(ws_ptr + z, tl.zeros([256], dtype=tl.int64))

    _INTERP = _fast(
        _gate_interp_kernel, BLOCK=_BLOCK, num_warps=_WARPS, enable_fp_fusion=False
    )
    _CHOOSE = _fast(_gate_choose_kernel, num_warps=4)


def interp_chunk(ck, s, n, center, kinds):
    """``gnn.gate.stage_interps``: ``{kind: (C, n) f32}`` for ``kinds`` in
    (1, 2, 3). No host sync."""
    recon_t = ck.recon
    if recon_t.dtype != torch.float32:
        raise TypeError("the gate kernel reads a float32 reconstruction")
    table = ck.table
    row0, n_cls, max_size = table.stages[s]
    C = recon_t.shape[0]
    out = {
        k: torch.empty((C, n), dtype=torch.float32, device=recon_t.device)
        for k in kinds
    }
    if not n_cls:
        return out
    dummy = next(iter(out.values()))
    kmask = 0
    for k in kinds:
        kmask |= 1 << (k - 1)
    _INTERP(
        (triton.cdiv(max_size, _BLOCK), n_cls, C),
        recon_t, ck.rstr, ck.rbase, recon_t.stride(0), table.desc, row0,
        out.get(1, dummy), out.get(2, dummy), out.get(3, dummy), n, kmask,
        int(center), table.ndim, _sk.row_width(table.ndim),
    )  # fmt: skip
    return out


_WS: dict = {}


def workspace(device):
    """Zeroed int64 (256,) workspace per device, current stream and thread."""
    stream = torch.cuda.current_stream(device).cuda_stream
    key = (str(device), stream, threading.get_ident())
    ws = _WS.get(key)
    if ws is None:
        if len(_WS) >= 64:
            _WS.clear()
        ws = _WS[key] = torch.zeros(256, dtype=torch.int64, device=device)
    return ws


_SUM_BLOCK = 256
_SUM_WARPS = 4
_SUM = (
    _fast(
        _gate_sum_kernel, BLOCK=_SUM_BLOCK, num_warps=_SUM_WARPS,
        enable_fp_fusion=False,
    )
    if _HAVE_TRITON
    else None
)


def gate_select(table, s, *, vblock, p, b, ips, thresholds, grid, ebc, radius, g_buf,
                g_slot, vstr=None, ws=None):
    """``gnn.gate.gate_select_t``; writes the gate word to ``g_buf[g_slot]``.
    ``vblock``: float32 ``(1, *cshape)``; ``thresholds, grid, ebc``:
    ``gnn.gate.gate_tables``. No host sync."""
    row0, n_cls, max_size = table.stages[s]
    if ws is None:
        ws = workspace(b.device)
    if n_cls:
        _SUM(
            (triton.cdiv(max_size, _SUM_BLOCK), n_cls),
            table.desc, row0, _sk.strides_of(vblock) if vstr is None else vstr,
            vblock, p, b, ips[0], ips[1], ips[2], thresholds, grid, ebc, ws,
            int(radius), table.ndim, _sk.row_width(table.ndim),
        )  # fmt: skip
    _CHOOSE((1,), ws, g_buf, int(g_slot))
