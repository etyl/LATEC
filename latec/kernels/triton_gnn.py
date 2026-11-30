"""Fused Triton kernels for the axial GNN's stage forward (CUDA only).

Use only when ``is_available(device)``; otherwise run the eager model."""
from __future__ import annotations

import os
import threading

import torch

from ._triton_env import setup_env as _setup_env

__all__ = [
    "is_available",
    "supports_model",
    "axial_stage_pack",
    "FusedGNN",
    "GeomPack",
    "StashedCtx",
]


_setup_env(no_fp_fusion=True)

try:
    import triton
    import triton.language as tl
    from triton.language.extra import libdevice

    _HAVE_TRITON = True
except Exception:  # pragma: no cover - depends on the install
    triton = tl = libdevice = None
    _HAVE_TRITON = False


EMBED_BLOCK = 64
EMBED_WARPS = 2
EMBED_STAGES = 1
FIN_BLOCK = 64
FIN_WARPS = 4
HEAD_BLOCK = 16
HEAD_WARPS = 2
HEAD_PROGS_PER_SM = 8

# sm_90: 4-warp ``tl.dot`` tiles of >= 64 rows fault on H100.
HOPPER_DOT_WARPS = 2
HOPPER_FIN_BLOCK = 32
HOPPER_FIN_WARPS = 4

CTX_SUB_DEVICE_FRACTION = 64
_CTX_BUDGET: dict = {}


def _ctx_budget(device) -> int:
    """fp32 context bytes before sub-batching: ``LATEC_CTX_SUB_MIB`` MiB (0 = never)."""
    key = str(device)
    hit = _CTX_BUDGET.get(key)
    if hit is None:
        env = os.environ.get("LATEC_CTX_SUB_MIB")
        if env is not None:
            hit = int(env) << 20
        else:
            total = torch.cuda.get_device_properties(device).total_memory
            hit = int(total) // CTX_SUB_DEVICE_FRACTION
        _CTX_BUDGET[key] = hit
    return hit


_SM_COUNT: dict = {}
_IS_HOPPER: dict = {}


def _is_hopper(device) -> bool:
    key = str(device)
    if key not in _IS_HOPPER:
        _IS_HOPPER[key] = torch.cuda.get_device_capability(device)[0] == 9
    return _IS_HOPPER[key]


def _num_sms(device) -> int:
    key = str(device)
    if key not in _SM_COUNT:
        _SM_COUNT[key] = torch.cuda.get_device_properties(device).multi_processor_count
    return _SM_COUNT[key]


if _HAVE_TRITON:

    @triton.jit
    def _gelu(x):
        return 0.5 * x * (1.0 + libdevice.erf(x * 0.7071067811865476))

    # __nv_erff of Triton < 3.9's libdevice (embed only). ``_gelu`` uses the installed
    # erf, so encode and decode must use the same Triton build.
    _ERF_ASM = tl.constexpr("""
    {
    .reg .f32 t, u, pa, pb, n, p, s, r, e;
    .reg .b32 sg;
    .reg .pred big;
    abs.ftz.f32 t, $1;
    setp.ge.f32 big, t, 0f3F8060FE;
    mul.rn.f32 u, $1, $1;
    fma.rn.ftz.f32 pa, t, 0f3789CA3C, 0fB9F560B9;
    fma.rn.ftz.f32 pa, pa, t, 0f3BAC840B;
    fma.rn.ftz.f32 pa, pa, t, 0fBD0C8162;
    fma.rn.ftz.f32 pa, pa, t, 0f3E1CF906;
    fma.rn.ftz.f32 pa, pa, t, 0f3F6A937E;
    fma.rn.ftz.f32 pa, pa, t, 0f3F20D842;
    fma.rn.ftz.f32 pb, u, 0f38B1E96A, 0fBA574D20;
    fma.rn.ftz.f32 pb, pb, u, 0f3BAAD5EA;
    fma.rn.ftz.f32 pb, pb, u, 0fBCDC1BE7;
    fma.rn.ftz.f32 pb, pb, u, 0f3DE718AF;
    fma.rn.ftz.f32 pb, pb, u, 0fBEC093AC;
    fma.rn.ftz.f32 pb, pb, u, 0f3E0375D3;
    neg.f32 n, t;
    selp.f32 p, pa, pb, big;
    selp.f32 s, n, $1, big;
    fma.rn.ftz.f32 r, p, s, s;
    ex2.approx.ftz.f32 e, r;
    sub.rn.f32 e, 0f3F800000, e;
    and.b32 sg, $1, -2147483648;
    or.b32 e, sg, e;
    selp.f32 $0, e, r, big;
    }
    """)

    @triton.jit
    def _erf_bf(x):
        """fp32 erf, bit-identical to Triton < 3.9's ``libdevice.erf``."""
        return tl.inline_asm_elementwise(
            _ERF_ASM, "=r,r", [x], dtype=tl.float32, is_pure=True, pack=1
        )

    @triton.jit
    def _gelu_bf(x):
        return 0.5 * x * (1.0 + _erf_bf(x * 0.7071067811865476))

    @triton.jit
    def _bit_or(a, b):
        return a | b

    @triton.jit
    def _mul_add_rn(a, b, c):
        """``a * b + c`` rounded twice, independent of the tile layout."""
        return tl.inline_asm_elementwise(
            "{ .reg .f32 t; mul.rn.f32 t, $1, $2; add.rn.f32 $0, t, $3; }",
            "=r,r,r,r", [a, b, c], dtype=tl.float32, is_pure=True, pack=1,
        )

    @triton.jit
    def _r16(x):
        """fp32 -> fp16 -> fp32."""
        return x.to(tl.float16).to(tl.float32)

    @triton.jit
    def _col0(x):
        """Column 0 of a (BLOCK, 16) tile whose other columns are exact zeros."""
        sel = (tl.arange(0, 16) == 0).to(tl.float32)
        return tl.sum(x * sel[None, :], axis=1)

    @triton.jit
    def _load_ws(ptr, R: tl.constexpr, C: tl.constexpr, LD: tl.constexpr):
        r = tl.arange(0, R)
        c = tl.arange(0, C)
        return tl.load(ptr + r[:, None] * LD + c[None, :])

    @triton.jit
    def _load_w(ptr, R: tl.constexpr, C: tl.constexpr):
        r = tl.arange(0, R)
        c = tl.arange(0, C)
        return tl.load(ptr + r[:, None] * C + c[None, :])

    @triton.jit(do_not_specialize=["M", "n_rows", "e_bstride"])
    def _embed_kernel(
        E,  # (B, N, K, D) fp16|fp32
        NB,  # (2, L, M) int32: [0] + side row, [1] - side row, -1 = none
        LOGD,  # (2, L, M) fp16
        PERM,  # (M,) int32: sorted position -> point
        OUT,  # (B, M, K, D) fp32
        BI_BIAS,  # (L, K, H) fp32: b1 + state terms (bidir)
        DIR_BIAS,  # (2, L, K, H) fp32: [0] - side, [1] + side (dir)
        W1N,  # (D, H) fp16  bidir first layer, e_neg columns (transposed)
        W1P,  # (D, H) fp16  bidir first layer, e_pos columns
        WLN,  # (H,) fp32  bidir logd_neg column
        WLP,  # (H,) fp32  bidir logd_pos column
        W2,  # (H, D) fp16
        B2,  # (D,) fp32
        WD1,  # (D, H) fp16 dir first layer, e columns
        WDL,  # (H,) fp32 dir logd column
        WD2,  # (H, D) fp16
        BD2,  # (D,) fp32
        WV,  # (D, D) fp16 pool value
        BV,  # (D,) fp32
        WK1,  # (D, D) fp16 pool key hidden
        BK1,  # (D,) fp32
        WK2,  # (D, 16) fp16 pool key out, column 0 (rest zero)
        bk2,  # fp32 scalar
        null_s,  # fp32 scalar: null_k * scale
        NULLV,  # (D,) fp32
        scale,  # fp32 scalar d**-0.5
        M,
        n_rows,
        e_bstride,
        L: tl.constexpr,
        K: tl.constexpr,
        D: tl.constexpr,
        H: tl.constexpr,
        BLOCK: tl.constexpr,
        HAS_PERM: tl.constexpr,
        OUT_SORTED: tl.constexpr = False,  # OUT rows in position order
    ):
        # H = 2D runs as two D-wide halves: one K = H dot would round differently.
        pid = tl.program_id(0)
        b = tl.program_id(1).to(tl.int64)
        rows = pid * BLOCK + tl.arange(0, BLOCK)
        rmask = rows < n_rows
        p = rows // K
        k = rows - p * K
        cd = tl.arange(0, D)
        Eb = E + b * e_bstride

        m_i = tl.zeros([BLOCK], dtype=tl.float32) + null_s
        l_i = tl.full([BLOCK], 1.0, dtype=tl.float32)
        acc = tl.zeros([BLOCK, D], dtype=tl.float32) + tl.load(NULLV + cd)[None, :]

        for l in range(L):
            a = tl.load(NB + l * M + p, mask=rmask, other=-1)
            c = tl.load(NB + (L + l) * M + p, mask=rmask, other=-1)
            vpf = a >= 0
            vnf = c >= 0
            live = vpf | vnf
            one = vpf ^ vnf
            # tile flags: 1 any live, 2 any two-sided, 4 any one-sided
            fl = live.to(tl.int32) | ((vpf & vnf).to(tl.int32) << 1)
            fl = tl.reduce(fl | (one.to(tl.int32) << 2), 0, _bit_or)
            # dead rows leave (m_i, l_i, acc) unchanged, so tile skips are exact
            if fl != 0:
                ra = (tl.maximum(a, 0).to(tl.int64) * K + k) * D
                rc = (tl.maximum(c, 0).to(tl.int64) * K + k) * D
                lp = tl.load(LOGD + l * M + p, mask=rmask, other=0.0).to(tl.float32)
                ln = tl.load(LOGD + (L + l) * M + p, mask=rmask, other=0.0).to(
                    tl.float32
                )
                # only two-sided rows use BiDirEmbed (skip may flip a dead -0.0 to +0.0)
                if (fl & 2) != 0:
                    xp = tl.load(
                        Eb + ra[:, None] + cd[None, :], mask=vpf[:, None], other=0.0
                    ).to(tl.float16)
                    xn = tl.load(
                        Eb + rc[:, None] + cd[None, :], mask=vnf[:, None], other=0.0
                    ).to(tl.float16)
                    hrow = ((l * K + k) * H)[:, None] + cd[None, :]
                    msg = tl.zeros([BLOCK, D], dtype=tl.float32)
                    for q in range(2):
                        h = tl.dot(xn, _load_ws(W1N + q * D, D, D, H))
                        h = tl.dot(xp, _load_ws(W1P + q * D, D, D, H), h)
                        h = (
                            h
                            + tl.load(BI_BIAS + hrow + q * D)
                            + ln[:, None] * tl.load(WLN + q * D + cd)[None, :]
                            + lp[:, None] * tl.load(WLP + q * D + cd)[None, :]
                        )
                        g = _gelu_bf(_r16(h)).to(tl.float16)
                        msg = tl.dot(g, _load_ws(W2 + q * D * D, D, D, D), msg)
                    msg = (msg + tl.load(B2 + cd)[None, :]).to(tl.float16)
                else:
                    msg = tl.zeros([BLOCK, D], dtype=tl.float16)
                if (fl & 4) != 0:
                    rs = tl.where(vpf, ra, rc)
                    xs = tl.load(
                        Eb + rs[:, None] + cd[None, :], mask=live[:, None], other=0.0
                    ).to(tl.float16)
                    ld = tl.where(vpf, lp, ln)
                    side = vpf.to(tl.int32)
                    drow = (((side * L + l) * K + k) * H)[:, None] + cd[None, :]
                    md = tl.zeros([BLOCK, D], dtype=tl.float32)
                    for q in range(2):
                        hd = tl.dot(xs, _load_ws(WD1 + q * D, D, D, H))
                        hd = (
                            hd
                            + tl.load(DIR_BIAS + drow + q * D)
                            + ld[:, None] * tl.load(WDL + q * D + cd)[None, :]
                        )
                        gd = _gelu_bf(_r16(hd)).to(tl.float16)
                        md = tl.dot(gd, _load_ws(WD2 + q * D * D, D, D, D), md)
                    md = md + tl.load(BD2 + cd)[None, :]
                    msg = tl.where(one[:, None], md.to(tl.float16), msg)
                kh = tl.dot(msg, _load_w(WK1, D, D)) + tl.load(BK1 + cd)[None, :]
                kh = _gelu_bf(_r16(kh)).to(tl.float16)
                s = _col0(tl.dot(kh, _load_w(WK2, D, 16))) + bk2
                s = _r16(_r16(s) * scale)
                s = tl.where(live, s, float("-inf"))
                m_new = tl.maximum(m_i, s)
                alpha = libdevice.exp(m_i - m_new)
                pe = libdevice.exp(s - m_new)
                v = _r16(tl.dot(msg, _load_w(WV, D, D)) + tl.load(BV + cd)[None, :])
                acc = acc * alpha[:, None] + pe[:, None] * v
                l_i = _mul_add_rn(l_i, alpha, pe)
                m_i = m_new

        if HAS_PERM and not OUT_SORTED:
            pt = tl.load(PERM + p, mask=rmask, other=0)
            orow = pt.to(tl.int64) * K + k
        else:
            orow = rows.to(tl.int64)
        ob = OUT + b * n_rows * D
        out = acc / l_i[:, None]
        tl.store(ob + (orow * D)[:, None] + cd[None, :], out, mask=rmask[:, None])

    @triton.jit(do_not_specialize=["M", "n_rows", "e_bstride"])
    def _finalize_kernel(
        E,  # (B, N, K, D) fp16|fp32, written
        QIDX,  # (M,) int64 compact rows
        CTX,  # (B, M, K, D) fp32|fp16 (unused with CTX_IN_E)
        VALS,  # (B, M) fp32 normalized values
        WI0,  # (D,) fp32 init Linear(1, d) weight (fp16-rounded)
        BI0,  # (D,) fp32
        WI1,  # (D, D) fp16 init second Linear (transposed)
        BI1,  # (D,) fp32
        WMA,  # (D, H) fp16 mix first layer, ctx columns
        WMB,  # (D, H) fp16 mix first layer, value-emb columns
        BM1,  # (H,) fp32
        WM2,  # (H, D) fp16
        BM2,  # (D,) fp32
        M,
        n_rows,
        e_bstride,
        K: tl.constexpr,
        D: tl.constexpr,
        H: tl.constexpr,
        BLOCK: tl.constexpr,
        CTX_IN_E: tl.constexpr,
    ):
        # CTX_IN_E: ctx is the fp16 copy head stashed in these E rows
        pid = tl.program_id(0)
        b = tl.program_id(1).to(tl.int64)
        pts = pid * BLOCK + tl.arange(0, BLOCK)
        pmask = pts < M
        cd = tl.arange(0, D)
        ch = tl.arange(0, H)
        val = tl.load(VALS + b * M + pts, mask=pmask, other=0.0)
        val = _r16(val)
        h0 = _r16(val[:, None] * tl.load(WI0 + cd)[None, :] + tl.load(BI0 + cd)[None, :])
        g0 = _gelu(h0).to(tl.float16)
        ve = tl.dot(g0, _load_w(WI1, D, D)) + tl.load(BI1 + cd)[None, :]
        ve = ve.to(tl.float16)
        q = tl.load(QIDX + pts, mask=pmask, other=0)
        Eb = E + (b * (e_bstride // (K * D))) * (K * D)
        dst = Eb + (q * (K * D))[:, None] + cd[None, :]
        if CTX_IN_E:
            src = dst
        else:
            src = CTX + b * n_rows * D + (pts.to(tl.int64) * (K * D))[:, None] + cd[None, :]
        for k in range(K):
            x = tl.load(src + k * D, mask=pmask[:, None], other=0.0).to(tl.float16)
            h = tl.dot(x, _load_w(WMA, D, H))
            h = tl.dot(ve, _load_w(WMB, D, H), h) + tl.load(BM1 + ch)[None, :]
            g = _gelu(_r16(h)).to(tl.float16)
            y = tl.dot(g, _load_w(WM2, H, D)) + tl.load(BM2 + cd)[None, :]
            y = y.to(tl.float16)
            tl.store(dst + k * D, y.to(E.dtype.element_ty), mask=pmask[:, None])

    @triton.jit(do_not_specialize=["M", "n_blocks", "n_e"])
    def _head_kernel(
        CTX,  # (B, M, K, D) fp32
        LOGEB,  # (B,) fp32
        MU,  # (B, M) fp32 out
        LOGB,  # (B, M) fp32 out
        SCR,  # (B, n_prog, H * BLOCK) fp32 scratch (column-major tiles)
        WV,  # (D, D) fp32, [in, out]
        BV,
        WK1,  # (D, D) fp32
        BK1,
        WK2,  # (D,) fp32
        bk2,
        null_s,
        NULLV,  # (D,)
        scale,
        WH1,  # (D, H) fp32 PredHead first layer, e rows
        WH1E,  # (H,) fp32 PredHead first layer, log_eb row
        BH1,  # (H,)
        WH2A,  # (H,) fp32 PredHead out 0
        WH2B,  # (H,) fp32 PredHead out 1
        bh2a,
        bh2b,
        E,  # (B, N, K, D) fp16|fp32: STASH target
        QROW,  # (M,) int64 compact E row of each ctx point (STASH only)
        M,
        n_blocks,
        n_e,  # E rows per batch (N)
        K: tl.constexpr,
        D: tl.constexpr,
        H: tl.constexpr,
        BLOCK: tl.constexpr,
        STASH: tl.constexpr = False,
    ):
        # fp32 GEMMs as fixed-order rank-1 FMAs through SCR: layout-independent
        pid = tl.program_id(0)
        n_prog = tl.num_programs(0)
        b = tl.program_id(1).to(tl.int64)
        r = tl.arange(0, BLOCK)
        cd = tl.arange(0, D)
        ch = tl.arange(0, H)
        scr = SCR + (b * n_prog + pid) * (H * BLOCK)
        base = CTX + b * M * K * D
        Es = E + b * n_e * (K * D)
        log_eb = tl.load(LOGEB + b)
        bv = tl.load(BV + cd)[None, :]
        bk1 = tl.load(BK1 + cd)[None, :]
        nullv = tl.load(NULLV + cd)[None, :]
        for blk in range(pid, n_blocks, n_prog):
            pts = blk * BLOCK + r
            pmask = pts < M
            m_i = tl.zeros([BLOCK], dtype=tl.float32) + null_s
            l_i = tl.full([BLOCK, D], 1.0, dtype=tl.float32)
            acc = tl.zeros([BLOCK, D], dtype=tl.float32) + nullv
            if STASH:
                q = tl.load(QROW + pts, mask=pmask, other=0)
            for k in range(K):
                x = tl.load(
                    base + ((pts.to(tl.int64) * K + k) * D)[:, None] + cd[None, :],
                    mask=pmask[:, None],
                    other=0.0,
                )
                if STASH:
                    # the stage's own E rows are unused until finalize writes them
                    tl.store(
                        Es + ((q * K + k) * D)[:, None] + cd[None, :],
                        x.to(tl.float16).to(E.dtype.element_ty),
                        mask=pmask[:, None],
                    )
                tl.debug_barrier()
                tl.store(scr + cd[None, :] * BLOCK + r[:, None], x)
                tl.debug_barrier()
                av = tl.zeros([BLOCK, D], dtype=tl.float32)
                ak = tl.zeros([BLOCK, D], dtype=tl.float32)
                for j in range(D):
                    xj = tl.load(scr + j * BLOCK + r)[:, None]
                    av = tl.fma(xj, tl.load(WV + j * D + cd)[None, :], av)
                    ak = tl.fma(xj, tl.load(WK1 + j * D + cd)[None, :], ak)
                v = av + bv
                kh = _gelu(ak + bk1)
                tl.debug_barrier()
                tl.store(scr + cd[None, :] * BLOCK + r[:, None], kh)
                tl.debug_barrier()
                s = tl.zeros([BLOCK], dtype=tl.float32)
                for j in range(D):
                    s = tl.fma(tl.load(scr + j * BLOCK + r), tl.load(WK2 + j), s)
                s = (s + bk2) * scale
                m_new = tl.maximum(m_i, s)
                alpha = libdevice.exp(m_i - m_new)
                pe = libdevice.exp(s - m_new)
                acc = acc * alpha[:, None] + pe[:, None] * v
                l_i = l_i * alpha[:, None] + pe[:, None]
                m_i = m_new
            e = acc / l_i
            tl.debug_barrier()
            tl.store(scr + cd[None, :] * BLOCK + r[:, None], e)
            tl.debug_barrier()
            h = tl.zeros([BLOCK, H], dtype=tl.float32)
            for j in range(D):
                ej = tl.load(scr + j * BLOCK + r)[:, None]
                h = tl.fma(ej, tl.load(WH1 + j * H + ch)[None, :], h)
            h = tl.fma(log_eb, tl.load(WH1E + ch)[None, :], h)
            g = _gelu(h + tl.load(BH1 + ch)[None, :])
            tl.debug_barrier()
            tl.store(scr + ch[None, :] * BLOCK + r[:, None], g)
            tl.debug_barrier()
            o0 = tl.zeros([BLOCK], dtype=tl.float32)
            o1 = tl.zeros([BLOCK], dtype=tl.float32)
            for j in range(H):
                gj = tl.load(scr + j * BLOCK + r)
                o0 = tl.fma(gj, tl.load(WH2A + j), o0)
                o1 = tl.fma(gj, tl.load(WH2B + j), o1)
            o0 = o0 + bh2a
            o1 = o1 + bh2b
            mu = 1.0 / (1.0 + libdevice.exp(-o0))
            delta = tl.minimum(tl.maximum(o1, -4.0), 12.0)
            tl.store(MU + b * M + pts, mu, mask=pmask)
            tl.store(LOGB + b * M + pts, log_eb + delta, mask=pmask)

    @triton.jit(
        do_not_specialize=[
            "rbase", "n_cls", "ndim", "nf", "M", "s", "gbase", "logd_val",
        ]
    )
    def _axial_geom_kernel(
        DESC,  # int64: [chunk strides | chunk extents | tensor strides | rows]
        NB,  # (2, L, M) int32 out, sorted positions
        LOGD,  # (2, L, M) fp16 out, sorted positions
        PERM,  # (M,) int32 out: sorted position -> stage point
        QIDX,  # (M,) int64 out: compact E row per stage point
        GIDX,  # (M,) int64 out: gbase + tensor flat index per stage point
        SROW,  # (M,) int64 out: compact E row per sorted position
        rbase,  # element offset of this stage's first class row in DESC
        n_cls,
        ndim,
        nf,  # fields per class row (4 + 4 * ndim)
        M,
        s,  # neighbour step of the stage (0 for the anchor stage)
        gbase,
        logd_val,  # fp32 log2(s): every usable line-end's log-distance
        BLOCK: tl.constexpr,
    ):
        p = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        pm = p < M
        p64 = p.to(tl.int64)
        cls = tl.zeros([BLOCK], dtype=tl.int64)
        for c in range(1, n_cls):
            cls += (p64 >= tl.load(DESC + rbase + c * nf)).to(tl.int64)
        rp = DESC + rbase + cls * nf
        q = p64 - tl.load(rp)
        rank = tl.load(rp + 2)
        step = tl.load(rp + 1)
        code = tl.load(rp + 3)
        row = tl.full([BLOCK], 1, dtype=tl.int64)  # compact row 0 is the dummy
        g = tl.zeros([BLOCK], dtype=tl.int64) + gbase
        okp = tl.zeros([BLOCK], dtype=tl.int64)  # per-axis bits: + side in chunk
        for j in range(ndim):
            fp = rp + 4 + 4 * j
            start = tl.load(fp)
            cnt = tl.load(fp + 1)
            div = tl.load(fp + 2)
            rstr = tl.load(fp + 3)
            mj = (q // div) % cnt
            cj = start + step * mj
            row += cj * tl.load(DESC + j)
            rank += mj * rstr
            g += cj * tl.load(DESC + 2 * ndim + j)
            inside = (cj + s < tl.load(DESC + ndim + j)).to(tl.int64)
            okp = okp | ((((code >> j) & 1) & inside) << j)
        ldv = tl.zeros([BLOCK], dtype=tl.float32) + logd_val
        zero = tl.zeros([BLOCK], dtype=tl.float32)
        for j in range(ndim):
            line = ndim - 1 - j  # half_directions order
            off = s * tl.load(DESC + j)
            vn = ((code >> j) & 1) != 0
            vp = ((okp >> j) & 1) != 0
            nbp = tl.where(vp, row + off, -1).to(tl.int32)
            nbn = tl.where(vn, row - off, -1).to(tl.int32)
            tl.store(NB + line * M + p64, nbp, mask=pm)
            tl.store(NB + (ndim + line) * M + p64, nbn, mask=pm)
            tl.store(LOGD + line * M + p64, tl.where(vp, ldv, zero).to(tl.float16), mask=pm)
            tl.store(
                LOGD + (ndim + line) * M + p64,
                tl.where(vn, ldv, zero).to(tl.float16),
                mask=pm,
            )
        tl.store(PERM + p64, rank.to(tl.int32), mask=pm)
        tl.store(QIDX + rank, row, mask=pm)
        tl.store(GIDX + rank, g, mask=pm)
        tl.store(SROW + p64, row, mask=pm)

    @triton.jit(do_not_specialize=["m", "M", "p0"])
    def _unsort_kernel(
        MU_S,  # (B, m) fp32, sorted positions p0 .. p0+m-1
        LB_S,  # (B, m) fp32
        PERM,  # (m,) int32 view from position p0: position -> stage point
        MU,  # (B, M) fp32 out, stage order
        LB,  # (B, M) fp32 out
        m,
        M,
        p0,
        HAS_PERM: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        p = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        b = tl.program_id(1).to(tl.int64)
        pm = p < m
        if HAS_PERM:
            dst = tl.load(PERM + p, mask=pm, other=0).to(tl.int64)
        else:
            dst = p.to(tl.int64) + p0
        tl.store(MU + b * M + dst, tl.load(MU_S + b * m + p, mask=pm), mask=pm)
        tl.store(LB + b * M + dst, tl.load(LB_S + b * m + p, mask=pm), mask=pm)


_AVAIL: dict = {}
_AVAIL_LOCK = threading.Lock()

MIN_CAPABILITY = (8, 0)


def is_available(device=None) -> bool:
    """Whether the fused path runs on ``device``: CUDA, capability >= ``MIN_CAPABILITY``,
    Triton and a passing probe (cached). ``LATEC_TRITON_GNN=0`` forces eager; ``=1``
    skips the capability check."""
    mode = os.environ.get("LATEC_TRITON_GNN", "auto")
    if mode == "0":
        return False
    if not _HAVE_TRITON or not torch.cuda.is_available():
        return False
    dev = torch.device(device if device is not None else "cuda")
    if dev.type != "cuda":
        return False
    if mode != "1" and tuple(torch.cuda.get_device_capability(dev)) < MIN_CAPABILITY:
        return False
    key = str(dev)
    with _AVAIL_LOCK:
        if key not in _AVAIL:
            try:
                _probe(dev)
                _AVAIL[key] = True
            except Exception as exc:  # pragma: no cover - environment specific
                import warnings

                warnings.warn(f"Triton GNN kernels unavailable ({exc!r}); eager path")
                _AVAIL[key] = False
        return _AVAIL[key]


def supports_model(model) -> bool:
    """Whether ``FusedGNN`` supports this model's dimensions."""
    d = int(model.d)
    h = int(model.bidir.net[0].weight.shape[0])
    return h == 2 * d and d in (16, 32, 64, 128)


def _probe(dev) -> None:
    """Run the kernels once on a tiny model; RNG states are left unchanged."""
    idx = dev.index if dev.index is not None else torch.cuda.current_device()
    with torch.random.fork_rng(devices=[idx]):
        _probe_run(dev)


def _probe_run(dev) -> None:
    from ..gnn.model import build_model

    torch.manual_seed(0)
    model = build_model(64).eval().to(dev)
    fz = FusedGNN(model)
    K = L = 2
    N, M = 9, 5
    E = torch.randn(1, N, K, 64, device=dev).half()
    nb = torch.randint(-1, N, (2, L, M), device=dev, dtype=torch.int32)
    logd = torch.zeros(2, L, M, device=dev, dtype=torch.float16)
    cos = torch.eye(L, K, device=dev)
    perm = torch.arange(M - 1, -1, -1, device=dev)
    g = GeomPack(nb, logd, cos, torch.arange(1, M + 1, device=dev), M, perm=perm)
    ctx = fz.embed(E, g)
    fz.finalize(E, g, ctx, torch.rand(1, M, device=dev))
    mu, lb = fz.head(ctx, 0.01)
    torch.cuda.synchronize(dev)
    if not bool(torch.isfinite(mu).all()) or not bool(torch.isfinite(lb).all()):
        raise RuntimeError("probe produced non-finite output")


class GeomPack:
    """Stage geometry for the fused kernels (M points, L lines).

    ``nb`` int32 (2, L, M): compact E row of the + ([0]) / - ([1]) neighbour, -1 if none;
    ``logd`` fp16 (2, L, M): log2(step), 0 if none; ``cos`` fp32 (L, K): line cosines;
    ``query_idx`` int64 (M,): compact E rows of the stage points. ``nb``/``logd`` columns
    are in sorted-position order; ``perm`` (M,) int32 maps position -> point (None: identity)."""

    __slots__ = (
        "nb", "logd", "cos", "query_idx", "perm", "M", "L", "K", "bias", "cos_key",
        "srow",
    )

    def __init__(self, nb, logd, cos, query_idx, M, perm=None):
        self.M = int(M)
        self.L = int(nb.shape[1])
        self.K = int(cos.shape[1])
        self.cos = cos.contiguous().float()
        self.query_idx = None if query_idx is None else query_idx.contiguous().long()
        self.perm = None if perm is None else perm.to(torch.int32).contiguous()
        self.srow = None
        self.bias = None  # (FusedGNN, folded biases)
        # host bytes of ``cos``; None makes `_biases` sync to read it
        self.cos_key = None
        self.nb = nb.contiguous()
        self.logd = logd.contiguous()

    def sorted_rows(self):
        """(M,) int64 ``query_idx[perm]``, cached."""
        if self.srow is None:
            q = self.query_idx
            self.srow = q if self.perm is None else q[self.perm.long()].contiguous()
        return self.srow


AXIAL_GEOM_BLOCK = 256
UNSORT_BLOCK = 1024


def axial_stage_pack(desc, ndim, row0, n_cls, M, s, gbase, cos, cos_key=None):
    """One chunk stage's ``GeomPack``, built on the device; returns ``(pack, gidx)``.

    ``desc`` int64: ``[chunk strides | chunk extents | tensor strides | block rows]``
    (``gnn.geometry._AxialPlan``); the stage's ``n_cls`` blocks start at row ``row0``.
    Block row: ``(base, step, offset, code)`` then ``(start, count, div, rank_stride)`` per
    axis; points ``start_j + step * m_j``, stage index ``offset + sum_j m_j * rank_stride_j``,
    sorted position ``base + row-major(m)``; ``code`` bit j marks odd axes.
    Compact row = chunk-local flat index + 1 (row 0 the dummy); line l is axis ndim-1-l.
    ``gidx`` (M,) int64: ``gbase`` + flat index in the full tensor, in stage order."""
    dev = desc.device
    L = int(ndim)
    M = int(M)
    nb = torch.empty(2, L, M, dtype=torch.int32, device=dev)
    logd = torch.empty(2, L, M, dtype=torch.float16, device=dev)
    perm = torch.empty(M, dtype=torch.int32, device=dev)
    qidx = torch.empty(M, dtype=torch.int64, device=dev)
    gidx = torch.empty(M, dtype=torch.int64, device=dev)
    srow = torch.empty(M, dtype=torch.int64, device=dev)
    if M:
        nf = 4 + 4 * L
        logd_val = float(int(s).bit_length() - 1) if s else 0.0  # s = 2**k
        grid = (triton.cdiv(M, AXIAL_GEOM_BLOCK),)
        _axial_geom_kernel[grid](
            desc, nb, logd, perm, qidx, gidx, srow,
            3 * L + int(row0) * nf, int(n_cls), L, nf, M, int(s), int(gbase),
            logd_val, BLOCK=AXIAL_GEOM_BLOCK, num_warps=4,
        )  # fmt: skip
    pack = GeomPack.__new__(GeomPack)
    pack.M, pack.L, pack.K = M, L, int(cos.shape[1])
    pack.cos = cos
    pack.cos_key = cos_key
    pack.query_idx = qidx
    pack.perm = perm
    pack.srow = srow
    pack.nb = nb
    pack.logd = logd
    pack.bias = None
    return pack, gidx


def _h(w):
    """fp16 copy."""
    return w.detach().to(torch.float16).contiguous()


def _hf(w):
    """fp16-rounded values in fp32."""
    return w.detach().to(torch.float16).to(torch.float32).contiguous()


def _f(w):
    return w.detach().to(torch.float32).contiguous()


def _col16(vec, dtype):
    """(n,) -> (n, 16) with ``vec`` in column 0, exact zeros elsewhere."""
    out = torch.zeros(vec.shape[0], 16, dtype=dtype, device=vec.device)
    out[:, 0] = vec.detach().to(dtype)
    return out


class FusedGNN:
    """Packed weights of one ``build_model`` GNN plus launch wrappers.

    Weights are copied at construction: rebuild if they change. Outputs differ from the
    eager model's, so a stream decodes only on the path that encoded it; they depend
    only on the inputs (not M, grid or tile)."""

    def __init__(self, model):
        d = int(model.d)
        tab = model.dir_state.table
        ds = int(tab.shape[1])
        de = d + ds
        h = int(model.bidir.net[0].weight.shape[0])
        if not supports_model(model):
            raise ValueError(f"unsupported model dims d={d} h={h}")
        self.model = model
        self.d, self.h, self.ds, self.de = d, h, ds, de
        with torch.no_grad():
            # bidir: columns [e_neg | st_neg | e_pos | st_pos | logd_n | logd_p]
            w = model.bidir.net[0].weight
            self.bi_w1n = _h(w[:, :d].t())
            self.bi_w1p = _h(w[:, de : de + d].t())
            self._bi_wsn = _hf(w[:, d:de])  # (h, ds)
            self._bi_wsp = _hf(w[:, de + d : 2 * de])
            self.bi_wln = _hf(w[:, 2 * de])
            self.bi_wlp = _hf(w[:, 2 * de + 1])
            self._bi_b1 = _hf(model.bidir.net[0].bias)
            self.bi_w2 = _h(model.bidir.net[2].weight.t())
            self.bi_b2 = _hf(model.bidir.net[2].bias)
            # dir: columns [e | st | sign | logd]
            w = model.dir.net[0].weight
            self.dir_w1 = _h(w[:, :d].t())
            self._dir_ws = _hf(w[:, d:de])
            self._dir_wsign = _hf(w[:, de])
            self.dir_wl = _hf(w[:, de + 1])
            self._dir_b1 = _hf(model.dir.net[0].bias)
            self.dir_w2 = _h(model.dir.net[2].weight.t())
            self.dir_b2 = _hf(model.dir.net[2].bias)
            self._table16 = _hf(tab)
            lp = model.line_pool
            self.scale = float(lp.wv.in_features) ** -0.5
            self.lp_wv = _h(lp.wv.weight.t())
            self.lp_bv = _hf(lp.wv.bias)
            self.lp_wk1 = _h(lp.wk[0].weight.t())
            self.lp_bk1 = _hf(lp.wk[0].bias)
            self.lp_wk2 = _col16(lp.wk[2].weight.reshape(-1), torch.float16)
            self.lp_bk2 = float(_hf(lp.wk[2].bias).item())
            self.lp_null_s = float((lp.null_k.float() * self.scale).item())
            self.lp_null_v = _f(lp.null_v)
            self.in_w0 = _hf(model.init.net[0].weight.reshape(-1))
            self.in_b0 = _hf(model.init.net[0].bias)
            self.in_w1 = _h(model.init.net[2].weight.t())
            self.in_b1 = _hf(model.init.net[2].bias)
            w = model.mix.net[0].weight  # (h, 2d): [ctx | value_emb]
            self.mx_wa = _h(w[:, :d].t())
            self.mx_wb = _h(w[:, d:].t())
            self.mx_b1 = _hf(model.mix.net[0].bias)
            self.mx_w2 = _h(model.mix.net[2].weight.t())
            self.mx_b2 = _hf(model.mix.net[2].bias)
            ap = model.axis_pool
            self.hscale = float(ap.wv.in_features) ** -0.5
            self.ap_wv = _f(ap.wv.weight.t())
            self.ap_bv = _f(ap.wv.bias)
            self.ap_wk1 = _f(ap.wk[0].weight.t())
            self.ap_bk1 = _f(ap.wk[0].bias)
            self.ap_wk2 = _f(ap.wk[2].weight.reshape(-1))
            self.ap_bk2 = float(ap.wk[2].bias.float().item())
            self.ap_null_s = float((ap.null_k.float() * self.hscale).item())
            self.ap_null_v = _f(ap.null_v)
            w = model.head.net[0].weight  # (h, d+1)
            self.hd_w1 = _f(w[:, :d].t())
            self.hd_w1e = _f(w[:, d])
            self.hd_b1 = _f(model.head.net[0].bias)
            w2 = model.head.net[2].weight  # (2, h)
            self.hd_w2a = _f(w2[0])
            self.hd_w2b = _f(w2[1])
            b2 = model.head.net[2].bias.float()
            self.hd_b2a = float(b2[0].item())
            self.hd_b2b = float(b2[1].item())
        self._bias_cache: dict = {}
        self._log_eb_cache: dict = {}

    def _pack_biases(self, g):
        hit = g.bias
        if hit is not None and hit[0] is self:
            return hit[1]
        out = self._biases(g.cos, g.cos_key)
        g.bias = (self, out)
        return out

    def _biases(self, cos, cos_key=None):
        """(L, K, H) bidir and (2, L, K, H) dir first-layer biases with DirState folded
        in, cached by ``cos`` (syncs without ``cos_key``)."""
        if cos_key is None:
            cos_key = cos.cpu().numpy().tobytes()
        key = (str(cos.device), tuple(cos.shape), cos_key)
        hit = self._bias_cache.get(key)
        if hit is not None:
            return hit
        ds_mod = self.model.dir_state
        with torch.no_grad():
            idx_p = ds_mod._index(cos, 1.0)  # (L, K)
            idx_n = ds_mod._index(cos, -1.0)
            st_p = self._table16[idx_p]  # (L, K, ds) fp16 values
            st_n = self._table16[idx_n]
            bi = (
                self._bi_b1
                + st_n @ self._bi_wsn.t()
                + st_p @ self._bi_wsp.t()
            )
            dneg = self._dir_b1 + st_n @ self._dir_ws.t() - self._dir_wsign
            dpos = self._dir_b1 + st_p @ self._dir_ws.t() + self._dir_wsign
            dirb = torch.stack([dneg, dpos], 0)
        out = (bi.float().contiguous(), dirb.float().contiguous())
        self._bias_cache[key] = out
        return out

    def embed(
        self, E, g: GeomPack, out=None, block: int | None = None, *,
        rows: tuple[int, int] | None = None,
    ):  # fmt: skip
        """(B, M, K, d) fp32 line contexts (``GNN.embed``), into ``out`` if given.

        ``E`` (B, N, K, d) contiguous, fp16-representable. ``rows=(p0, m)`` computes
        only sorted positions ``p0 .. p0+m-1``, in position order."""
        B, N, K, D = E.shape
        if block is None:
            block = EMBED_BLOCK
        if not E.is_contiguous():
            raise ValueError("E must be contiguous")
        M = g.M
        p0, m = (0, M) if rows is None else (int(rows[0]), int(rows[1]))
        if out is None:
            out = torch.empty(B, m, K, D, device=E.device, dtype=torch.float32)
        if m == 0:
            return out
        bi, dirb = self._pack_biases(g)
        n_rows = m * K
        nb, logd, perm = g.nb, g.logd, g.perm
        if p0:  # views keep row stride M
            nb, logd = nb[:, :, p0:], logd[:, :, p0:]
            perm = None if perm is None else perm[p0:]
        grid = (triton.cdiv(n_rows, block), B)
        _embed_kernel[grid](
            E, nb, logd, nb if perm is None else perm, out, bi, dirb,
            self.bi_w1n, self.bi_w1p, self.bi_wln, self.bi_wlp,
            self.bi_w2, self.bi_b2,
            self.dir_w1, self.dir_wl, self.dir_w2, self.dir_b2,
            self.lp_wv, self.lp_bv, self.lp_wk1, self.lp_bk1, self.lp_wk2,
            self.lp_bk2, self.lp_null_s, self.lp_null_v, self.scale,
            M, n_rows, N * K * D,
            L=g.L, K=K, D=D, H=self.h, BLOCK=block, HAS_PERM=perm is not None,
            OUT_SORTED=rows is not None,
            num_warps=EMBED_WARPS, num_stages=EMBED_STAGES, enable_fp_fusion=False,
        )  # fmt: skip
        return out

    def finalize(self, E, g: GeomPack, ctx, vals, block: int | None = None):
        """In-place ``E[:, g.query_idx] = finalize(ctx, vals)``; returns E.

        ``ctx`` (B, M, K, d), or None to read the context ``head(stash=...)`` left in E;
        ``vals`` (B, M) normalized values."""
        B, N, K, D = E.shape
        M = g.M
        if M == 0:
            return E
        hopper = _is_hopper(E.device)
        if block is None:
            block = HOPPER_FIN_BLOCK if hopper else FIN_BLOCK
        if hopper:
            warps = HOPPER_FIN_WARPS if block < 64 else HOPPER_DOT_WARPS
        else:
            warps = FIN_WARPS
        in_e = ctx is None
        ctx = E if in_e else ctx.contiguous()
        vals = vals.float().contiguous()
        n_rows = M * K
        grid = (triton.cdiv(M, block), B)
        _finalize_kernel[grid](
            E, g.query_idx, ctx, vals,
            self.in_w0, self.in_b0, self.in_w1, self.in_b1,
            self.mx_wa, self.mx_wb, self.mx_b1, self.mx_w2, self.mx_b2,
            M, n_rows, N * K * D,
            K=K, D=D, H=self.h, BLOCK=block, CTX_IN_E=in_e,
            num_warps=warps, num_stages=1, enable_fp_fusion=False,
        )  # fmt: skip
        return E

    def head(self, ctx, eb, block: int | None = None, *, stash=None):
        """fp32 readout of ``ctx`` (B, M, K, d); ``eb`` float or (B,). Returns (B, M)
        ``(mu, log_b)``. ``stash=(E, rows)`` also stores fp16(ctx[:, i]) in
        ``E[:, rows[i]]`` for ``finalize(E, g, None, vals)``."""
        B, M, K, D = ctx.shape
        ctx = ctx.contiguous().float()
        log_eb = self._log_eb(eb, B, ctx.device)
        mu = torch.empty(B, M, device=ctx.device, dtype=torch.float32)
        log_b = torch.empty_like(mu)
        if M == 0:
            return mu, log_b
        block = block or HEAD_BLOCK
        n_blocks = triton.cdiv(M, block)
        n_prog = min(n_blocks, _num_sms(ctx.device) * HEAD_PROGS_PER_SM)
        scr = torch.empty(B, n_prog, self.h * block, device=ctx.device)
        E, qrow = (ctx, mu) if stash is None else stash
        _head_kernel[(n_prog, B)](
            ctx, log_eb, mu, log_b, scr,
            self.ap_wv, self.ap_bv, self.ap_wk1, self.ap_bk1, self.ap_wk2,
            self.ap_bk2, self.ap_null_s, self.ap_null_v, self.hscale,
            self.hd_w1, self.hd_w1e, self.hd_b1, self.hd_w2a, self.hd_w2b,
            self.hd_b2a, self.hd_b2b, E, qrow,
            M, n_blocks, E.shape[1] if stash is not None else 0,
            K=K, D=D, H=self.h, BLOCK=block, STASH=stash is not None,
            num_warps=HEAD_WARPS, enable_fp_fusion=False,
        )  # fmt: skip
        return mu, log_b

    def _log_eb(self, eb, B, device):
        key = None
        if isinstance(eb, (int, float)):
            key = (float(eb), int(B), str(device))
            hit = self._log_eb_cache.get(key)
            if hit is not None:
                return hit
            eb_t = torch.full((1,), float(eb), dtype=torch.float32, device=device)
        else:
            eb_t = torch.as_tensor(eb, dtype=torch.float32, device=device)
            eb_t = eb_t.reshape(-1)
        if eb_t.numel() == 1:
            eb_t = eb_t.expand(B)
        log_eb = torch.log2(eb_t.clamp_min(torch.finfo(torch.float32).tiny))
        log_eb = log_eb.contiguous()
        if key is not None:
            if len(self._log_eb_cache) >= 64:
                self._log_eb_cache.clear()
            self._log_eb_cache[key] = log_eb
        return log_eb

    def _sub_points(self, M, B, K, D, device) -> int:
        """Sub-batch size for an M-point stage (M when its context fits)."""
        per = B * K * D * 4
        budget = _ctx_budget(device)
        if budget <= 0 or M * per <= budget:
            return M
        unit = HEAD_BLOCK * HEAD_PROGS_PER_SM * _num_sms(device)
        unit = -(-unit // 64) * 64
        n = -(-(M * per) // budget)
        size = -(-M // n)
        return -(-size // unit) * unit

    def embed_head(self, E, g: GeomPack, eb, size: int):
        """``head(embed(E, g), eb)`` in sub-batches of ``size`` positions, stashing the
        context in E for ``finalize(E, g, None, vals)``. Bit-identical to one shot."""
        B, N, K, D = E.shape
        M = g.M
        mu = torch.empty(B, M, device=E.device, dtype=torch.float32)
        log_b = torch.empty_like(mu)
        buf = torch.empty(B * size * K * D, device=E.device, dtype=torch.float32)
        for p0 in range(0, M, size):
            m = min(size, M - p0)
            ctx = buf[: B * m * K * D].view(B, m, K, D)
            self.embed(E, g, out=ctx, rows=(p0, m))
            mu_s, lb_s = self.head(ctx, eb, stash=(E, g.sorted_rows()[p0:]))
            perm = None if g.perm is None else g.perm[p0:]
            _unsort_kernel[(triton.cdiv(m, UNSORT_BLOCK), B)](
                mu_s, lb_s, mu_s if perm is None else perm, mu, log_b, m, M, p0,
                HAS_PERM=perm is not None, BLOCK=UNSORT_BLOCK, num_warps=4,
            )  # fmt: skip
        return mu, log_b

    def stage_forward(self, E, g_prev, g_head, finalize_vals, finalize_ctx, eb):
        """``gnn.model.stage_forward`` on ``GeomPack`` geometry; returns
        ``((mu, log_b), E, head_ctx)``.

        ``head_ctx`` is the fp32 context, or a ``StashedCtx`` (context kept in E) when
        over budget. Pass it back as ``finalize_ctx`` with the same E; None embeds
        ``g_prev`` here."""
        if g_prev is not None and g_prev.M:
            if isinstance(finalize_ctx, StashedCtx):
                finalize_ctx.check(E, g_prev)
                self.finalize(E, g_prev, None, finalize_vals)
            else:
                ctx = finalize_ctx if finalize_ctx is not None else self.embed(E, g_prev)
                finalize_ctx = None
                self.finalize(E, g_prev, ctx, finalize_vals)
                del ctx
        B, _, K, D = E.shape
        M = g_head.M
        size = self._sub_points(M, B, K, D, E.device)
        if size >= M:
            ctx = self.embed(E, g_head)
            return self.head(ctx, eb), E, ctx
        return self.embed_head(E, g_head, eb, size), E, StashedCtx(E, g_head)


class StashedCtx:
    """Token for a context stashed in E by ``FusedGNN.head(stash=...)``; ``check``
    rejects another field or stage."""

    __slots__ = ("e_ptr", "q_ptr", "M")

    def __init__(self, E, g):
        self.e_ptr = E.data_ptr()
        self.q_ptr = g.query_idx.data_ptr() if g.M else 0
        self.M = g.M

    def check(self, E, g):
        if (E.data_ptr(), g.M) != (self.e_ptr, self.M) or (
            g.M and g.query_idx.data_ptr() != self.q_ptr
        ):
            raise ValueError("stashed context belongs to another field or stage")


if _HAVE_TRITON:
    from .fast_launch import accelerate as _accelerate

    _accelerate(_embed_kernel, _finalize_kernel, _head_kernel, _axial_geom_kernel)
