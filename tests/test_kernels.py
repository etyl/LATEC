"""Triton kernels against their torch references: the fused GNN within fp16
tolerance of the eager model and deterministic whatever the tiling; the gate,
stage tail and glue kernels bit for bit; every fast path gives the same stream.
"""

import threading
import weakref

import numpy as np
import pytest
import torch

import latec.gnn.predictor as gp
from latec import GNNCodec
from latec.entropy import gpu_rans as gr
from latec.gnn import gate as ggate
from latec.gnn import schedule as gsched
from latec.gnn import stages as gstages
from latec.gnn.model import stage_forward
from latec.gnn.predictor import ChunkedGNNPredictor
from latec.gnn.stream import read_stream
from latec.kernels import fast_launch as fl
from latec.kernels import gate_kernels as gk
from latec.kernels import stage_kernels as sk
from latec.kernels import triton_gnn as tg
from latec.kernels import glue_kernels as wk
from tests.helpers import field, maxerr, pack_compact_geom, span

pytestmark = pytest.mark.triton

if tg._HAVE_TRITON:
    import triton
    import triton.language as tl
    from triton.language.extra import libdevice

    @triton.jit
    def _erf_pair(X, A, B, n, BLOCK: tl.constexpr):
        i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        m = i < n
        x = tl.load(X + i, mask=m, other=0.0)
        tl.store(A + i, libdevice.erf(x), mask=m)
        tl.store(B + i, tg._erf_bf(x), mask=m)

    @triton.jit
    def _axpy(x_ptr, y_ptr, out_ptr, a, n, BLOCK: tl.constexpr):
        i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        m = i < n
        tl.store(out_ptr + i, tl.load(x_ptr + i, mask=m) * a + tl.load(y_ptr + i, mask=m), mask=m)


def _bits(t):
    return t.view({torch.float16: torch.int16, torch.float32: torch.int32}.get(t.dtype, torch.int64))


def _same_bits(a, b):
    """Bitwise equality (``torch.equal`` takes -0.0 == +0.0); NaN == NaN."""
    return a.shape == b.shape and bool(
        ((_bits(a) == _bits(b)) | (torch.isnan(a) & torch.isnan(b))).all()
    )


# --- fused GNN: kernels against the eager model ----------------------------------

# (shape, chunk edges, levels, anchor stride): 2 chunks or more per case.
SHAPES = {
    "2d": ((64, 64), (32, 32), 4, 16),
    "3d": ((32, 32, 32), (16, 16, 16), 3, 8),
    "5d": ((8, 8, 8, 8, 8), (4, 4, 4, 4, 4), 2, 4),
}


@pytest.fixture(
    scope="module",
    params=["rand_d64", "rand_d32", pytest.param("real", marks=pytest.mark.slow)],
)
def ckpt(request, make_ckpt):
    if request.param == "real":
        return request.getfixturevalue("real_ckpt")
    return make_ckpt(64 if request.param == "rand_d64" else 32, 1234, perturb=True)


def _frame(ckpt, case, chunk=1):
    """Predictor + compact stage geometries of ``chunk`` (an interior, edge
    or ragged chunk of the extended-block grid) and a random fp16 field."""
    shape, edges, levels, _stride = SHAPES[case]
    pred = ChunkedGNNPredictor(ckpt, "cuda", levels, fp16=True)
    pred.begin(shape, edges)
    chunk = min(chunk, pred.n_chunks - 1)
    gen = torch.Generator(device="cuda").manual_seed(7)
    recon = torch.rand(1, *shape, device="cuda", generator=gen)
    pred.start_chunk(chunk, recon)
    geoms = [g for g in pred._geoms if g is not None and g.M]
    E = (torch.randn(pred._E.shape, device="cuda", generator=gen) * 0.7).half()
    E[:, 0] = 0  # dummy row
    return pred, geoms, E


@pytest.mark.parametrize("case", list(SHAPES))
def test_fused_embed_head_finalize_match_eager(ckpt, case):
    pred, geoms, E = _frame(ckpt, case, 3)
    model = pred.model
    fz = tg.FusedGNN(model)
    for geom in geoms:
        pk = pack_compact_geom(geom)
        with torch.inference_mode(), torch.autocast("cuda", torch.float16):
            ref = model.embed(E.float(), geom).float()
        got = fz.embed(E, pk)
        assert got.shape == ref.shape and got.dtype == torch.float32
        assert float((got - ref).abs().max()) <= 1e-2 * max(float(ref.abs().max()), 1e-3)
        with torch.inference_mode():  # fp32 readout on identical ctx
            mu_r, lb_r = model.head_of(ref, 1e-3)
        mu, lb = fz.head(ref, 1e-3)
        assert float((mu - mu_r).abs().max()) < 1e-5
        assert float((lb - lb_r).abs().max()) < 1e-4
        vals = torch.rand(1, geom.M, device="cuda")
        E1 = E.float()
        with torch.inference_mode(), torch.autocast("cuda", torch.float16):
            E1.index_copy_(1, geom.query_idx, model.finalize(ref, vals).float())
        E2 = E.float()
        fz.finalize(E2, pk, ref, vals)
        assert float((E1 - E2).abs().max()) <= 1e-2 * float(E1.abs().max())
        E3 = E.clone()  # finalize writes fp16 values whatever E's dtype
        fz.finalize(E3, pk, ref, vals)
        assert torch.equal(E3.float(), E2)


@pytest.mark.parametrize("case", list(SHAPES))
def test_fused_kernels_deterministic_and_tile_invariant(ckpt, case):
    """What the decoder replays depends only on each point's inputs: not on
    the run, E's dtype, the launch tiles, the batch position (B = 2 chunks
    sharing a geometry), the sorted-row sub-range computed, or where the head
    reads its context from (fp32, its fp16 copy, the copy stashed in E)."""
    pred, geoms, E = _frame(ckpt, case)
    fz = tg.FusedGNN(pred.model)
    E2 = torch.cat([E, (E.float() * -0.5).half()], 0)
    eb2 = torch.tensor([1e-3, 1e-4], device="cuda")
    for geom in geoms:
        pk = pack_compact_geom(geom)
        a = fz.embed(E, pk)
        assert torch.equal(a, fz.embed(E, pk)) and torch.equal(a, fz.embed(E.float(), pk))
        for blk in (16, 32, 128):
            assert torch.equal(a, fz.embed(E, pk, block=blk)), (geom.M, blk)
        both = fz.embed(E2, pk)
        assert torch.equal(both[0:1], a)
        assert torch.equal(both[1:2], fz.embed(E2[1:2].contiguous(), pk))
        order = torch.arange(pk.M, device="cuda") if pk.perm is None else pk.perm.long()
        for p0, m in {(0, min(pk.M, 5)), (min(64, pk.M - 1), 1), (pk.M // 3, pk.M - pk.M // 3)}:
            assert torch.equal(fz.embed(E, pk, rows=(p0, m)), a[:, order[p0 : p0 + m]])
        mu, lb = fz.head(a, 1e-3)
        # (BLOCK=128 at the head's 2 warps spills its registers and was seen
        # to differ in the last fp32 ulp; it is not a shipped config.)
        for blk in (32, 64):
            assert all(map(torch.equal, (mu, lb), fz.head(a, 1e-3, block=blk))), blk
        mu2, lb2 = fz.head(both, eb2)
        assert torch.equal(mu2[0:1], mu) and torch.equal(lb2[0:1], lb)
        vals = torch.rand(1, geom.M, device="cuda")
        ref = fz.finalize(E.clone(), pk, a, vals)
        for blk in (16, 128):
            assert torch.equal(ref, fz.finalize(E.clone(), pk, a, vals, block=blk))
        assert torch.equal(ref, fz.finalize(E.clone(), pk, a.half(), vals))
        for dtype in (torch.float16, torch.float32):
            Es = E.clone().to(dtype)
            got = fz.head(a, 1e-3, stash=(Es, pk.query_idx))
            assert all(map(torch.equal, (mu, lb), got))
            assert _same_bits(Es[:, pk.query_idx], a.half().to(dtype))
            fz.finalize(Es, pk, None, vals)
            assert torch.equal(Es, ref.to(dtype))


def test_fused_stage_chain_close_to_eager(ckpt):
    """A whole chunk, finalize -> embed -> head chained through E as the
    codec drives it: errors compound, so the bound is on the readout."""
    pred, _, _ = _frame(ckpt, "5d")
    model, fz = pred.model, tg.FusedGNN(pred.model)
    geoms, chain = pred._geoms, pred._cg.chain
    E_ref = torch.zeros(pred._E.shape, device="cuda")
    E_ref[:, 1:] = (torch.randn_like(E_ref[:, 1:]) * 0.5).half().float()
    E_fz = E_ref.half()
    ctx_r = ctx_f = None
    gen = torch.Generator(device="cuda").manual_seed(3)
    for j in range(1, len(chain)):
        gp_, gh = geoms[chain[j - 1]], geoms[chain[j]]
        vals = None if gp_ is None else torch.rand(1, gp_.M, device="cuda", generator=gen)
        with torch.inference_mode(), torch.autocast("cuda", torch.float16):
            (mu_r, lb_r), E_ref, ctx_r = stage_forward(model, E_ref, gp_, gh, vals,
                                                       finalize_ctx=ctx_r, eb=1e-3)  # fmt: skip
        pk_p = None if gp_ is None else pack_compact_geom(gp_)
        (mu, lb), E_fz, ctx_f = fz.stage_forward(E_fz, pk_p, pack_compact_geom(gh), vals, ctx_f, 1e-3)
        assert float((mu - mu_r).abs().max()) < 2e-2, j
        assert float((lb - lb_r).abs().max()) < 0.15, j


def test_sub_batched_embed_head_is_bit_identical(ckpt, monkeypatch):
    """Sub-batched embed + head (bounded fp32 context) equals the one-shot
    readout and stashes the same fp16 context, writing nothing else; a
    stashed context is refused for another field or stage."""
    pred, geoms, E = _frame(ckpt, "3d")
    fz = tg.FusedGNN(pred.model)
    E2 = torch.cat([E, (E.float() * -0.5).half()], 0)
    n_split = 0
    for geom in geoms:
        pk = pack_compact_geom(geom)
        for Ein, e in ((E, 1e-3), (E2, torch.tensor([1e-3, 1e-4], device="cuda"))):
            ctx = fz.embed(Ein, pk)
            mu, lb = fz.head(ctx, e)
            Es = Ein.clone()
            assert all(map(torch.equal, (mu, lb), fz.embed_head(Es, pk, e, 37)))
            n_split += pk.M > 37
            assert torch.equal(Es[:, pk.query_idx], ctx.half())
            rest = torch.ones(Es.shape[1], dtype=torch.bool, device="cuda")
            rest[pk.query_idx] = False
            assert torch.equal(Es[:, rest], Ein[:, rest])
    assert n_split
    monkeypatch.setattr(fz, "_sub_points", lambda M, B, K, D, dev: 64)
    ga, gb = (pack_compact_geom(g) for g in geoms[-2:])
    assert ga.M > 64
    _, E, tok = fz.stage_forward(E, None, ga, None, None, 1e-3)
    assert isinstance(tok, tg.StashedCtx)
    with pytest.raises(ValueError):
        fz.stage_forward(E.clone(), ga, gb, torch.rand(1, ga.M, device="cuda"), tok, 1e-3)
    with pytest.raises(ValueError):
        fz.stage_forward(E, gb, ga, torch.rand(1, gb.M, device="cuda"), tok, 1e-3)


@pytest.mark.parametrize("cap,env,expected", [
    ((7, 0), None, False),  # V100: FMA tl.dot, eager is faster
    ((8, 0), None, True),
    ((12, 0), None, True),
    ((7, 0), "1", True),  # forced
    ((12, 0), "0", False),  # disabled
])  # fmt: skip
def test_capability_gate(monkeypatch, cap, env, expected):
    """Below MIN_CAPABILITY the fused path is off unless LATEC_TRITON_GNN=1."""
    monkeypatch.delenv("LATEC_TRITON_GNN", raising=False)
    if env is not None:
        monkeypatch.setenv("LATEC_TRITON_GNN", env)
    monkeypatch.setattr(tg, "_AVAIL", {})
    monkeypatch.setattr(tg, "_probe", lambda dev: None)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda dev=None: cap)
    assert tg.is_available("cuda:0") is expected
    assert tg.is_available("cpu") is False


def test_sub_points_and_ctx_budget(monkeypatch):
    """Sub-batches are whole head waves and 64-point multiples, and bound the
    fp32 context to the budget (default 1/64 of the device, or
    LATEC_CTX_SUB_MIB; 0 disables)."""
    dev = torch.device("cuda")
    monkeypatch.setattr(tg, "_CTX_BUDGET", {})
    monkeypatch.delenv("LATEC_CTX_SUB_MIB", raising=False)
    total = torch.cuda.get_device_properties(dev).total_memory
    assert tg._ctx_budget(dev) == total // tg.CTX_SUB_DEVICE_FRACTION
    for env, want in (("3", 3 << 20), ("0", 0)):
        monkeypatch.setattr(tg, "_CTX_BUDGET", {})
        monkeypatch.setenv("LATEC_CTX_SUB_MIB", env)
        assert tg._ctx_budget(dev) == want
    fz = tg.FusedGNN.__new__(tg.FusedGNN)
    monkeypatch.setattr(tg, "_num_sms", lambda dev: 48)
    monkeypatch.setattr(tg, "_ctx_budget", lambda dev: 128 << 20)
    unit, per = tg.HEAD_BLOCK * tg.HEAD_PROGS_PER_SM * 48, 5 * 64 * 4
    assert fz._sub_points(1000, 1, 5, 64, None) == 1000
    for M in ((128 << 20) // per + 1, 466560, 3 << 20):
        size = fz._sub_points(M, 1, 5, 64, None)
        assert size % unit == 0 and size % 64 == 0 and size < M
        assert size * per <= (128 << 20) + unit * per
        assert -(-M // size) <= -(-(M * per) // (128 << 20))
    monkeypatch.setattr(tg, "_ctx_budget", lambda dev: 0)
    assert fz._sub_points(3 << 20, 1, 5, 64, None) == 3 << 20


def test_probes_leave_the_global_rng_untouched():
    """The availability probes run with random inputs; the caller's CPU and
    CUDA generators must not notice."""
    for probe in (lambda: tg._probe(torch.device("cuda")), lambda: gr._probe(torch.device("cuda"))):
        torch.manual_seed(123)
        ref = (torch.rand(4), torch.rand(4, device="cuda"))
        torch.manual_seed(123)
        probe()
        assert torch.equal(ref[0], torch.rand(4)) and torch.equal(ref[1], torch.rand(4, device="cuda"))


def test_branch_free_erf_tracks_libdevice():
    """``_erf_bf`` evaluates libdevice's erf polynomials without branches:
    exactly libdevice below |x| = 1.00295 and within 1 ulp above it (the
    toolchain's libdevice may use other coefficients there; see the module
    docstring), over every fp16 value, those times 1/sqrt(2) (the GELU
    argument), random fp32 values over many binades and special values."""
    x16 = torch.arange(-32768, 32768, dtype=torch.int32).to(torch.int16).view(torch.float16).float()
    gen = torch.Generator().manual_seed(0)
    rnd = torch.randn(1 << 20, generator=gen) * torch.exp2(
        torch.randint(-30, 12, (1 << 20,), generator=gen).float()
    )
    special = torch.tensor([0.0, -0.0, float("inf"), float("-inf"), float("nan"), 1.0029525,
                            -1.0029525, 3.9, -3.9, 1e-38, -1e-45, 3.4e38, -3.4e38])  # fmt: skip
    x = torch.cat([x16, x16 * 0.7071067811865476, rnd, special]).cuda().contiguous()
    a, b = torch.empty_like(x), torch.empty_like(x)
    _erf_pair[(triton.cdiv(x.numel(), 1024),)](x, a, b, x.numel(), BLOCK=1024)
    small = x.abs() < 1.00295
    assert _same_bits(a[small], b[small])
    ulp = (_bits(a).long() - _bits(b).long()).abs()
    assert int(ulp[~torch.isnan(a)].max()) <= 1
    assert torch.equal(torch.isnan(a), torch.isnan(b))


# --- closed-form fused geometry ------------------------------------------------

# Ragged shapes: several chunks per axis, tail chunks of every parity (down
# to one cell), low faces inherited from decoded neighbours.
AXIAL_CASES = {
    "1d": ((37,), (8,), 3, 8),
    "3d": ((24, 20, 18), (8, 8, 8), 3, 8),
    "5d": ((9, 8, 6, 5, 4), (4, 4, 4, 4, 4), 2, 4),
    "6d": ((5, 5, 4, 3, 3, 2), (4, 4, 4, 4, 4, 4), 2, 4),
    "unit_axis": ((13, 1, 9), (4, 4, 4), 2, 4),
    "one_chunk": ((7, 6, 5), (8, 8, 8), 3, 8),
}


@pytest.fixture(scope="module")
def d32_ckpt(make_ckpt):
    return make_ckpt(32, 1234, perturb=True)


def _fused_pred(ckpt, case, fused=True):
    """The fused predictor of an AXIAL_CASES tensor, or (``fused=False``) the
    eager one, whose ``_ChunkGeoms`` + ``CompactFrame`` are the reference."""
    shape, edges, levels, _stride = AXIAL_CASES[case]
    pred = ChunkedGNNPredictor(ckpt, "cuda", levels, fp16=True, fused=fused)
    pred.begin(shape, edges)
    return pred


def _unsort(pk, t):
    """``t`` (..., M) in the pack's sorted order -> stage order."""
    if pk.perm is None:
        return t
    out = torch.empty_like(t)
    out[..., pk.perm.long()] = t
    return out


@pytest.mark.parametrize("case", list(AXIAL_CASES))
def test_axial_packs_match_eager_frames(d32_ckpt, case):
    """Every chunk's closed-form stage packs equal the eager frames' geometry
    packed by the reference: compact rows, neighbour rows, log-distances,
    sort order, folded biases and recon gather indices."""
    new, ref = _fused_pred(d32_ckpt, case), _fused_pred(d32_ckpt, case, fused=False)
    assert not new.builds_geometry and not new._geom_cache
    fz = new._fused_model()
    recon = torch.zeros(1, *new.shape, device="cuda")
    for ci in range(new.n_chunks):
        new.start_chunk(ci, recon)
        ref.start_chunk(ci, recon)
        cshape = tuple(sl.stop - sl.start for sl in new.chunk_slices(ci))
        assert new._E.shape == ref._E.shape and new._E.shape[1] == 1 + int(np.prod(cshape))
        assert new._cg.chain == ref._cg.chain
        for si in ref._cg.chain:
            pk, gidx = new._axial_stage(si)
            rk = pack_compact_geom(ref._geoms[si])
            assert pk.M == rk.M == ref._geoms[si].M
            assert torch.equal(pk.query_idx, rk.query_idx), (ci, si)
            assert torch.equal(_unsort(pk, pk.nb), _unsort(rk, rk.nb)), (ci, si)
            assert torch.equal(_unsort(pk, pk.logd), _unsort(rk, rk.logd))
            if rk.perm is not None:  # (the reference leaves M == 1 unsorted)
                assert torch.equal(pk.perm, rk.perm), (ci, si)
            assert torch.equal(pk.cos, rk.cos)
            assert all(map(torch.equal, fz._pack_biases(pk), fz._pack_biases(rk)))
            assert torch.equal(gidx, ref._chunk_gidx[si]), (ci, si)
            assert torch.equal(torch.sort(pk.perm.long()).values, torch.arange(pk.M, device="cuda"))
        for p in (new, ref):
            p._pos = len(p._cg.chain) - 1
            p.finish_chunk()


def _run_tensor(pred, recon):
    outs = []
    for ci in range(pred.n_chunks):
        pred.start_chunk(ci, recon)
        outs += [pred.predict_stage(s, recon, 1e-3) for s in pred._cg.chain[1:]]
        pred.finish_chunk()
    return outs


def test_axial_predictions_bit_identical_to_eager_frames(d32_ckpt):
    """Whole tensor in raster order: the closed-form path predicts exactly
    what the fused kernels predict on the eager frames' geometry."""
    new, ref = _fused_pred(d32_ckpt, "3d"), _fused_pred(d32_ckpt, "3d", fused=False)
    fz = new._fused_model()
    recon = torch.rand(1, *new.shape, device="cuda", generator=torch.Generator("cuda").manual_seed(11))
    for ci in range(new.n_chunks):
        new.start_chunk(ci, recon)
        got = [new.predict_stage(s, recon, 1e-3) for s in new._cg.chain[1:]]
        new.finish_chunk()
        ref.start_chunk(ci, recon)
        chain = ref._cg.chain
        packs = {si: pack_compact_geom(ref._geoms[si]) for si in chain}
        E = torch.zeros_like(ref._E, dtype=torch.float16)
        ctx = None
        for j, s in enumerate(chain[1:], 1):
            prev = chain[j - 1]
            fvals = None
            if ref._geoms[prev] is not None:
                fvals = recon.reshape(-1)[ref._chunk_gidx[prev]].float()
            (mu, log_b), E, ctx = fz.stage_forward(
                E, packs[prev] if fvals is not None else None, packs[s], fvals, ctx, 1e-3
            )
            pred, scale = got[j - 1]
            assert torch.equal(pred, mu.float().clamp(0.0, 1.0)), (ci, s)
            assert torch.equal(scale, torch.exp2(log_b.float())), (ci, s)
        ref._pos = len(chain) - 1
        ref.finish_chunk()


@pytest.mark.parametrize("case", ["1d", "3d", "5d", "6d", "unit_axis"])
def test_axial_ctx_modes_and_uninitialized_field(d32_ckpt, case, monkeypatch):
    """The plain fp32 context hand-over and stashed sub-batches (aligned or
    not) predict bit-identically, also with the uninitialized embedding field
    NaN-filled, so no kernel reads a row it has not written."""
    recon = torch.rand(1, *AXIAL_CASES[case][0], device="cuda",
                       generator=torch.Generator("cuda").manual_seed(5))  # fmt: skip

    def run(sub, fill):
        monkeypatch.setattr(tg, "_ctx_budget", lambda device: 0)
        monkeypatch.setattr(gp, "_axial_field", lambda shape, dtype, device: torch.full(
            shape, fill, dtype=dtype, device=device))  # fmt: skip
        if sub:  # force sub-batches of ``sub`` sorted positions
            monkeypatch.setattr(tg.FusedGNN, "_sub_points", lambda self, M, B, K, D, dev: sub)
        try:
            return _run_tensor(_fused_pred(d32_ckpt, case), recon)
        finally:
            monkeypatch.undo()

    ref = run(0, 0.0)
    assert all(bool(torch.isfinite(a).all() and torch.isfinite(b).all()) for a, b in ref)
    for sub, fill in ((0, float("nan")), (64, float("nan")), (37, 0.0)):
        got = run(sub, fill)
        assert len(got) == len(ref)
        for (a, sa), (b, sb) in zip(ref, got):
            assert torch.equal(a, b) and torch.equal(sa, sb), (sub, fill)


@pytest.mark.parametrize("sub_batches", [False, True])
def test_axial_chunk_never_syncs_and_frees_contexts(d32_ckpt, monkeypatch, sub_batches):
    """After the first chunk, the closed-form chunk loop issues no host sync
    and holds one stage context at a time (also with the large stages
    sub-batched, their contexts stashed in E)."""
    if sub_batches:
        monkeypatch.setattr(tg.FusedGNN, "_sub_points", lambda self, M, B, K, D, d: 64)
    pred = _fused_pred(d32_ckpt, "5d")
    fz = pred._fused_model()
    recon = torch.rand(1, *pred.shape, device="cuda")
    pred.start_chunk(0, recon)  # descriptor upload, kernel JIT
    for s in pred._cg.chain[1:]:
        pred.predict_stage(s, recon, 1e-3)
    pred.finish_chunk()
    torch.cuda.synchronize()
    seen, last = [], {"ref": None}
    orig = tg.FusedGNN.embed

    def embed(self, *a, **k):
        seen.append(last["ref"] is not None and last["ref"]() is not None)
        out = orig(self, *a, **k)
        last["ref"] = weakref.ref(out)
        return out

    monkeypatch.setattr(tg.FusedGNN, "embed", embed)
    torch.cuda.set_sync_debug_mode("error")
    try:
        for ci in range(1, pred.n_chunks):
            pred.start_chunk(ci, recon)
            last["ref"] = None
            for s in pred._cg.chain[1:]:
                pred.predict_stage(s, recon, 1e-3)
            pred.finish_chunk()
    finally:
        torch.cuda.set_sync_debug_mode(0)
    assert seen and not any(seen)
    assert fz is pred._fused_model()


# --- gate kernels and the fused stage tail -------------------------------------

_GEOMS = [
    # shape, cshape, origin, levels, low_axes
    ((40, 37, 33), (33, 32, 33), (7, 5, 0), 3, ()),
    ((40, 37, 33), (32, 32, 32), (8, 0, 1), 3, (0, 2)),
    ((70, 66), (65, 64), (3, 1), 4, (1,)),
    ((21, 19, 17, 18, 9), (17, 17, 16, 16, 9), (2, 1, 1, 0, 0), 2, (0, 3)),
    ((30,), (29,), (1,), 3, ()),
]
_GEOM_IDS = [f"{len(a[0])}d-{a[4]}" for a in _GEOMS]

# (kind, dir, T, shift): off, then every kind / side, extreme T and shifts
_WORDS = [0] + [
    ggate.gate_word(k, d, t, sh)
    for k, d, t, sh in ((1, 0, 2, 0), (2, 1, 7, 2), (3, 0, 13, 6), (1, 1, 5, 4), (0, 0, 3, 2))
]


def _case(shape, cshape, origin, levels, low_axes, seed, kind=None):
    """Random reconstruction, chunk block and (exact-check) raw block."""
    dev = torch.device("cuda")
    g = torch.Generator(device=dev).manual_seed(seed)
    recon = torch.rand((1, *shape), device=dev, generator=g)
    sls = tuple(slice(o, o + n) for o, n in zip(origin, cshape))
    geom = gsched.ChunkGeom(cshape, sls, levels, 1 << levels, low_axes)
    vblock = (recon[(slice(None), *sls)] + 1e-3 * torch.randn((1, *cshape), device=dev,
                                                              generator=g)).contiguous()  # fmt: skip
    rblock, round_output = None, None
    if kind is not None:
        vmin, span_ = (-200.0, 1000.0) if kind == "int" else (-0.5, 2.0)
        block = vblock.double() * span_ + vmin
        block = torch.round(block) if kind == "int" else block.half().double()
        rblock = (block - vmin).contiguous()
        vblock = (rblock / span_).float().contiguous()
        round_output = (span_, vmin, kind)
    return recon, sls, geom, vblock, rblock, round_output, g


def _rows(geom, s, eb, g):
    """Full-layout model rows: random prediction, scales spanning the gate and
    level thresholds, a fifth of them exactly on a gate threshold."""
    dev = torch.device("cuda")
    m = geom.full_counts[s]
    pred = torch.rand((1, m), device=dev, generator=g)
    scale = eb * torch.exp2(torch.rand((1, m), device=dev, generator=g) * 20 - 6)
    on = torch.rand((1, m), device=dev, generator=g) < 0.2
    t = torch.randint(2, 14, (1, m), device=dev, generator=g).double()
    return pred, torch.where(on, (eb * torch.exp2(t)).float(), scale)


def _ref_encode(recon, geom, s, vblock, rblock, pred, scale, eb, radius, round_output, word):
    """The torch reference tail for one chunk-stage under a fixed gate word."""
    kind, gt, gs, gd = ggate.gate_fields(word)
    ips = ggate.stage_interps(recon, geom, s, (1, 2, 3))
    p = gstages._split_rows(geom, s, pred)[0]
    b = gstages._split_rows(geom, s, scale)[0]
    t = (lambda v: torch.tensor(v, dtype=torch.int64, device=recon.device))
    pp, sc = ggate.gate_apply_t(p, b, ips[kind or 1], eb, t(gt), t(gs), t(gd))
    raw = gstages._stage_values(rblock, geom, s) if rblock is not None else None
    cvals = gstages._stage_values(vblock, geom, s)
    codes, rec, x = gstages._quantize_t(cvals, pp, eb, radius, round_output, raw)
    gstages._write_stage(recon, geom, s, rec.reshape(1, -1))
    return codes, gstages._scale_to_level_t(sc, eb), x, ips


def _fused_encode(recon, geom, s, vblock, rblock, pred, scale, eb, radius, round_output,
                  word, ips, **kw):  # fmt: skip
    dev = recon.device
    ck = sk.Chunk(sk.geom_table(geom, dev), recon, geom.origins, vblock, rblock)
    return sk.encode_chunk(
        ck, s, geom.counts[s], p=pred, b=scale, ips=(ips[1], ips[2], ips[3]),
        g_buf=torch.tensor([word], dtype=torch.int64, device=dev), g_slot=0,
        consts=sk.stage_consts(dev, eb, round_output),
        thr=gstages._level_thresholds_t(dev, eb), radius=radius,
        exact=0 if round_output is None else gstages._EXACT_KIND[round_output[2]], **kw,
    )  # fmt: skip


@pytest.mark.parametrize("args", _GEOMS + [((9, 9, 9, 9), (9, 8, 7, 9), (0, 0, 1, 0), 2, (3,))])
def test_gate_interp_kernel_matches_torch(args):
    """Wide dynamic range, both signs: any rounding difference would show."""
    dev = torch.device("cuda")
    g = torch.Generator(device=dev).manual_seed(len(args[0]))
    recon = (torch.rand((1, *args[0]), device=dev, generator=g) * 2 - 1) * torch.exp2(
        torch.randint(-20, 20, (1, *args[0]), device=dev, generator=g).float()
    )
    geom = _case(*args, seed=0)[2]
    for center in (0, 1):  # both `levels.gate_center` rules, at any rank
        geom.center = center
        ck = sk.Chunk(sk.geom_table(geom, dev), recon, geom.origins)
        for s in range(1, len(geom.layouts)):
            if geom.layouts[s].size == 0:
                continue
            for kinds in ((1, 2, 3), (2,)):
                ref = ggate.stage_interps(recon, geom, s, kinds)
                got = gk.interp_chunk(ck, s, geom.layouts[s].size, center, kinds)
                assert all(_same_bits(ref[k], got[k]) for k in kinds), (s, center)


@pytest.mark.parametrize("kind,radius", [(None, 1 << 15), ("int", 6), ("f16", 1 << 15)])
@pytest.mark.parametrize("geom_args", _GEOMS, ids=_GEOM_IDS)
def test_fused_stage_tail_matches_torch_and_decoder(geom_args, kind, radius):
    """Encode tail (gate apply, quantize incl. the exact raw-unit check, recon
    scatter, levels) and decode tail (levels, gated prediction, dequantize,
    outliers, recon scatter) are bit-identical to the torch helpers, and the
    decoder reproduces the encoder's reconstruction."""
    eb = 1e-3 if kind is None else 2e-3
    recon0, sls, geom, vblock, rblock, ro, g = _case(*geom_args, seed=radius, kind=kind)
    dev = recon0.device
    consts, thr = sk.stage_consts(dev, eb), gstages._level_thresholds_t(dev, eb)
    tested = n_out = 0
    for s in range(1, len(geom.layouts)):
        if geom.counts[s] == 0:
            continue
        pred, scale = _rows(geom, s, eb, g)
        for word in _WORDS:
            ref_rec, rec = recon0.clone(), recon0.clone()
            codes_r, lv_r, x_r, ips = _ref_encode(ref_rec, geom, s, vblock, rblock, pred,
                                                  scale, eb, radius, ro, word)  # fmt: skip
            codes, lv, x = _fused_encode(rec, geom, s, vblock, rblock, pred, scale, eb,
                                         radius, ro, word, ips)  # fmt: skip
            assert torch.equal(codes.long(), codes_r.long()), (s, word)
            assert torch.equal(lv, lv_r) and _same_bits(x, x_r.reshape(-1)), (s, word)
            assert _same_bits(rec, ref_rec), (s, word)
            dec = recon0.clone()
            ck = sk.Chunk(sk.geom_table(geom, dev), dec, geom.origins)
            lv_d = sk.levels_chunk(ck, s, geom.counts[s], b=scale, g_host=word,
                                   consts=consts, thr=thr)  # fmt: skip
            assert torch.equal(lv_d, lv_r), (s, word)
            out = x[codes == 0]
            n_out += out.numel()
            sk.decode_chunk(ck, s, p=pred, b=scale, ip=ips[ggate.gate_fields(word)[0] or 1],
                            g_host=word, consts=consts, thr=thr, codes=codes,
                            outl=out if out.numel() else None, radius=radius)  # fmt: skip
            assert _same_bits(dec, rec), (s, word)
            tested += 1
    assert tested and (n_out or radius > 16)  # small radius: outliers exercised


@pytest.mark.parametrize("geom_args,kind,radius", [
    (_GEOMS[0], None, 1 << 15), (_GEOMS[1], "int", 1 << 16), (_GEOMS[2], None, 6),
    (_GEOMS[3], "int", 1 << 15), (_GEOMS[4], None, 1 << 16),
], ids=_GEOM_IDS)  # fmt: skip
def test_fused_stage_tail_stores_into_the_gpu_coder(geom_args, kind, radius):
    """``sink`` (the tail stores int16 / int32 codes straight into the
    segment coder, stats folded with atomics) codes exactly ``encode_chunk``'s
    arrays fed to ``StageEncoder.add``, and writes the same reconstruction."""
    eb = 1e-3 if kind is None else 2e-3
    recon0, sls, geom, vblock, rblock, ro, g = _case(*geom_args, seed=radius, kind=kind)
    via_add = gr.StageEncoder("cuda", radius, segment_points=257)
    via_sink = gr.StageEncoder("cuda", radius, segment_points=257)
    rec_a, rec_s = recon0.clone(), recon0.clone()
    for s in range(1, len(geom.layouts)):
        if geom.counts[s] == 0:
            continue
        pred, scale = _rows(geom, s, eb, g)
        word = _WORDS[s % len(_WORDS)]
        ips = ggate.stage_interps(rec_a, geom, s, (1, 2, 3))
        args = (geom, s, vblock, rblock, pred, scale, eb, radius, ro, word, ips)
        codes, lv, x = _fused_encode(rec_a, *args)
        via_add.add(codes, lv, x)
        assert _fused_encode(rec_s, *args, sink=via_sink) is None
        assert _same_bits(rec_s, rec_a), s
    assert via_sink.finish() == via_add.finish()


def test_stage_coders_track_their_chunk_context():
    """The fused coders resolve a chunk's launch context once and rebuild it
    whenever the chunk changes, announced or not: one coder over several
    chunks equals a fresh coder per chunk, on both sides."""
    dev = torch.device("cuda")
    eb = 1e-3
    ggate.prepare_gate_scale_tables(dev, [eb])
    cases = [_case(*a, seed=i) for i, a in enumerate(_GEOMS[:3])]

    def run(enc, dec, case, announce):
        recon, sls, geom, vblock, *_ = case
        recon = recon.clone()
        if announce:
            enc.start_chunk(geom, recon, vblock, None)
            dec.start_chunk(geom, recon)
        outs, g = [], torch.Generator(device=dev).manual_seed(7)
        for s in range(1, len(geom.layouts)):
            if geom.counts[s] == 0:
                continue
            pred, scale = _rows(geom, s, eb, g)
            dec_rec = recon.clone()
            codes, lv, x = enc.encode(recon, geom, s, vblock, None, pred, scale, eb)
            rows = dec.rows(geom, s, pred, scale)
            word = int(enc.gates.buf[enc.gates.n - 1])
            lv_d = dec.levels(dec_rec, geom, s, rows, eb, word)
            ip = dec.interp(dec_rec, geom, s, word)
            out = x[codes == 0]
            dec.finish(dec_rec, geom, s, rows, eb, word, ip, codes, out if out.numel() else None)
            outs += [codes, lv, lv_d, _bits(x), _bits(recon), _bits(dec_rec)]
        return outs

    def coders():  # rank 3: the kernels take the rank at run time
        enc = gstages.StageEncoder(dev, 3, 1 << 15, None, True, 256)
        dec = gstages.StageDecoder(dev, 3, 1 << 15)
        assert enc.triton_tail and dec.triton_tail
        return enc, dec

    for announce in (True, False):
        enc, dec = coders()
        for c in cases:
            got, want = run(enc, dec, c, announce), run(*coders(), c, announce)
            assert len(got) == len(want) and all(map(torch.equal, got, want))


@pytest.mark.parametrize("geom_args,radius", list(zip(_GEOMS, [1 << 15, 4] * 3)), ids=_GEOM_IDS)
def test_fused_gate_select_matches_torch(geom_args, radius):
    """The fused rate + per-bucket sum + choice give the torch path's gate
    word exactly (both sum the same fixed-point rates), on stages where the
    model is good at small scales and noisy at large ones."""
    dev = torch.device("cuda")
    eb = 1e-3
    thr, grid, ebc = ggate.gate_tables(dev, eb)
    recon, sls, geom, vblock, _r, _ro, g = _case(*geom_args, seed=radius)
    fired = 0
    for s in range(1, len(geom.layouts)):
        if geom.counts[s] == 0:
            continue
        x = gstages._stage_values(vblock, geom, s)
        pred, scale = _rows(geom, s, eb, g)
        b = gstages._split_rows(geom, s, scale)
        noisy = x + torch.randn(x.shape, device=dev, generator=g) * b * 0.5
        rows = torch.arange(pred.shape[1], device=dev, dtype=torch.float32)
        pred[0, gstages._split_rows(geom, s, rows[None])[0].long()] = noisy[0]
        r = ggate.stage_interps(recon, geom, s, (1, 2, 3))
        ips = (r[1], r[2], r[3])
        want = int(ggate.gate_word(*ggate.gate_select_t(x, noisy, ips, b[0], eb, radius)))
        words = torch.zeros(3, dtype=torch.int64, device=dev)
        gk.gate_select(sk.geom_table(geom, dev), s, vblock=vblock, p=pred, b=scale, ips=ips,
                       thresholds=thr, grid=grid, ebc=ebc, radius=radius, g_buf=words,
                       g_slot=1)  # fmt: skip
        assert int(words[1]) == want and int(words[0]) == int(words[2]) == 0, s
        fired += want != 0
    assert fired or radius < 16  # the comparison covered decisions that fire


def test_fused_gate_select_nan_keeps_the_gate_off():
    """A NaN residual keeps the gate off on both paths (the exact candidates
    would otherwise win); exact ties resolve identically."""
    dev = torch.device("cuda")
    eb = 1e-3
    thr, grid, ebc = ggate.gate_tables(dev, eb)
    geom = _case(*_GEOMS[0], seed=11)[2]
    s = next(i for i in range(1, len(geom.layouts)) if geom.counts[i])
    n, m = geom.counts[s], geom.full_counts[s]
    vb = torch.zeros((1, *geom.cshape), device=dev)
    for nan in (True, False):
        pred = torch.zeros((1, m), device=dev)
        if nan:
            pred[0, :7] = float("nan")
            pred[0, 7:] = 0.3
        scale = torch.full((1, m), eb * 64, device=dev)
        ips = tuple(torch.zeros((1, n), device=dev) for _ in range(3))
        words = torch.full((1,), -1, dtype=torch.int64, device=dev)
        gk.gate_select(sk.geom_table(geom, dev), s, vblock=vb, p=pred, b=scale, ips=ips,
                       thresholds=thr, grid=grid, ebc=ebc, radius=1 << 15, g_buf=words,
                       g_slot=0)  # fmt: skip
        x = gstages._stage_values(vb, geom, s)
        want = int(ggate.gate_word(*ggate.gate_select_t(
            x, gstages._split_rows(geom, s, pred), ips, gstages._split_rows(geom, s, scale)[0], eb)))  # fmt: skip
        assert int(words[0]) == want and (want == 0 or not nan)


def test_stage_and_gate_issue_no_host_sync():
    """The torch gate decision and quantizer, and the fused gate selection
    and encode / decode tails, never sync to the host once warm."""
    dev = torch.device("cuda")
    eb = 1e-3
    ggate.prepare_gate_scale_tables(dev, [eb])
    recon, sls, geom, vblock, *_ = _case(*_GEOMS[0], seed=5)
    s = next(i for i in range(1, len(geom.layouts)) if geom.counts[i])
    pred, scale = _rows(geom, s, eb, torch.Generator(device=dev).manual_seed(1))
    enc = gstages.StageEncoder(dev, 3, 1 << 15, None, True, 4)
    dec = gstages.StageDecoder(dev, 3, 1 << 15)
    x = torch.rand((1, 4096), device=dev)
    ips = tuple(x + 1e-3 * torch.randn((1, 4096), device=dev) for _ in range(3))
    b = torch.full((4096,), eb, device=dev)
    for warm in (True, False):  # the first pass fills every cache
        torch.cuda.synchronize()
        if not warm:
            torch.cuda.set_sync_debug_mode("error")
        try:
            out = ggate.gate_select_t(x, x + 0.01, ips, b, eb)
            gstages._quantize_t(x, x, eb, 1 << 15, None)
            codes, levels, xs = enc.encode(recon, geom, s, vblock, None, pred, scale, eb)
            rows = dec.rows(geom, s, pred, scale)
            dec.levels(recon, geom, s, rows, eb, 0x172)
            ip = dec.interp(recon, geom, s, 0x172)
            dec.finish(recon, geom, s, rows, eb, 0x172, ip, codes, None)
        finally:
            torch.cuda.set_sync_debug_mode(0)
    assert int(out[0]) in (0, 1, 2, 3) and codes.shape == (geom.counts[s],)


def test_fused_decode_flags_missing_outliers():
    """A corrupt stage holding more outlier codes than stored outliers never
    reads past them: the decoder flags it and ``check`` raises (the torch
    path's ``masked_scatter`` would trip a fatal device assert)."""
    eb, radius = 1e-3, 6
    recon0, sls, geom, vblock, _r, _ro, g = _case(*_GEOMS[0], seed=radius)
    dev = recon0.device
    s = next(i for i in range(1, len(geom.layouts)) if geom.counts[i] > 64)
    pred, scale = _rows(geom, s, eb, g)
    ips = ggate.stage_interps(recon0, geom, s, (1, 2, 3))
    codes, _lv, x = _fused_encode(recon0.clone(), geom, s, vblock, None, pred, scale, eb,
                                  radius, None, 0, ips)  # fmt: skip
    out = x[codes == 0]
    assert out.numel() > 2
    pool = torch.cat([out[:2], torch.full((64,), 7.0, device=dev)])
    for outl, ok in ((out, True), (pool[:2], False), (None, False)):
        dec = gstages.StageDecoder(dev, 3, radius)
        rows = dec.rows(geom, s, pred, scale)
        rec = recon0.clone()
        dec.finish(rec, geom, s, rows, eb, 0, None, codes, outl)
        if ok:
            dec.check()
        else:
            with pytest.raises(ValueError, match="outlier"):
                dec.check()
            assert not (rec == 7.0).any()


def test_gate_workspace_is_per_thread():
    """Two threads coding on one stream must not share the gate-sum
    workspace (their launches would interleave on it)."""
    dev = torch.device("cuda")
    mine = gk.workspace(dev)
    other = []
    t = threading.Thread(target=lambda: other.append(gk.workspace(dev)))
    t.start()
    t.join()
    assert gk.workspace(dev) is mine and other[0] is not mine
    assert not other[0].any() and not mine.any()


def test_block_upload_normalizes_like_the_host():
    """The pinned block upload normalizes exactly like the host."""
    rng = np.random.default_rng(5)
    for block in (rng.standard_normal((1, 7, 9)).astype(np.float32),
                  rng.integers(-1000, 1000, (1, 5, 6)).astype(np.int16),
                  rng.standard_normal((1, 4, 4))):  # fmt: skip
        norm = (float(block.min()), float(block.max() - block.min()))
        ref = gstages._normalize_block(block, norm)
        up = gstages.upload_block(block, norm, "cuda").cpu().numpy()
        assert np.array_equal(ref.view(np.uint32), up.view(np.uint32))


# --- host glue: wave kernels and fast launches ---------------------------------


@pytest.mark.parametrize("shape", [(0,), (1,), (3, 1000), (2, 1, 77)])
def test_glue_kernels_match_torch_chains(shape):
    """Gather + normalize and the output map equal the predictor's torch
    chains bit for bit, on edge values (signed zeros, NaN, infinities,
    subnormals, exp2's subnormal / overflow ranges) and random ones."""
    dev = torch.device("cuda")
    g = torch.Generator(device=dev).manual_seed(len(shape))
    rec = torch.cat([wk._probe_values(dev), (torch.rand(4096, device=dev, generator=g) * 3 - 1) * 20])
    idx = torch.randint(0, rec.numel(), shape, device=dev, generator=g)
    mu = rec[torch.randint(0, rec.numel(), shape, device=dev, generator=g)].contiguous()
    lb = rec[torch.randint(0, rec.numel(), shape, device=dev, generator=g)].contiguous()
    k = wk.norm_consts(dev)
    got = wk.gather_norm(rec, idx, k)
    assert got.dtype == torch.float32
    assert _same_bits(got, wk.torch_norm(rec[idx]))
    pred, scale = wk.model_out(mu, lb, k)
    wp, ws = wk.torch_model_out(mu, lb)
    assert _same_bits(pred, wp) and _same_bits(scale, ws)
    # ``ex2.approx.f32`` is torch's float32 exp2: a strided sweep of all floats
    x = torch.arange(-(1 << 31), 1 << 31, 509 * 7, dtype=torch.int64, device=dev)
    x = x.to(torch.int32).view(torch.float32)
    _pred, scale = wk.model_out(x, x, k)
    assert _same_bits(scale, torch.exp2(x) * 1.0)


def test_fast_kernel_picks_the_variant_triton_would():
    """Every specialization class switches variants exactly as
    ``fn[grid](...)`` does: dtype, pointer alignment (an offset view), the
    ``== 1`` / ``% 16`` integer classes; results equal the plain launch."""
    dev = torch.device("cuda")
    fk = fl.FastKernel(_axpy, BLOCK=128, num_warps=4)
    base = torch.arange(4099, device=dev, dtype=torch.float32)
    for dtype in (torch.float32, torch.float16):
        for off in (0, 1, 3):
            for n in (1, 16, 37, 4096):
                x = base.to(dtype)[off : off + n]
                y = (base.to(dtype) * 0.5)[off : off + n]
                ref = torch.empty(n, dtype=dtype, device=dev)
                _axpy[(triton.cdiv(n, 128),)](x, y, ref, 2.0, n, BLOCK=128, num_warps=4)
                for _ in range(2):  # the first call compiles / registers
                    out = torch.zeros_like(ref)
                    fk((triton.cdiv(n, 128),), x, y, out, 2.0, n)
                    assert torch.equal(out, ref), (dtype, off, n)
    assert len(fk._variants) > 4


# --- whole streams: fast paths and fused stage tail on / off --------------------


@pytest.fixture()
def reference_paths(monkeypatch):
    """Switch the host fast paths off: the predictor's torch glue chains,
    plain ``JITFunction.run`` launches and the segment coder fed by ``add``."""

    def enable():
        monkeypatch.setattr(wk, "is_available", lambda device: False)
        monkeypatch.setattr(fl, "_hooked", lambda: True)
        encode_chunk = sk.encode_chunk

        def plain(*a, sink=None, **kw):
            return encode_chunk(*a, **kw)

        monkeypatch.setattr(sk, "encode_chunk", plain)

    return enable


@pytest.mark.parametrize("shape,levels,chunk", [
    ((41,), 3, 16),  # rank 1, ragged tail chunk
    ((9, 7), 2, None),  # tiny, single chunk
    ((20, 18, 12), 2, 8),  # tail chunks on every axis
    ((4, 8, 4, 4, 4, 8), 2, 4),  # rank 6
])  # fmt: skip
def test_fast_paths_keep_the_stream(ckpt16, monkeypatch, reference_paths, shape, levels, chunk):
    """Streams with every fast path on equal the reference paths' byte for
    byte, and each side decodes the other's stream to the same field."""
    x = field(shape)
    kw = dict(levels=levels, chunk_size=chunk, gate=True)
    seen = {"glue": 0, "sink": 0}
    model_out, encode_chunk = gp._gl.model_out, sk.encode_chunk

    def glue_spy(*a, **k):
        seen["glue"] += 1
        return model_out(*a, **k)

    def chunk_spy(*a, sink=None, **k):
        seen["sink"] += isinstance(sink, gr.StageEncoder)
        return encode_chunk(*a, sink=sink, **k)

    monkeypatch.setattr(gp._gl, "model_out", glue_spy)
    monkeypatch.setattr(sk, "encode_chunk", chunk_spy)
    codec = GNNCodec(ckpt16, "cuda")
    fast = codec.compress(x, 1e-3, **kw)
    assert read_stream(fast)[0]["fwd"] == "triton"
    assert seen["glue"] and seen["sink"]  # the fast paths ran
    out_fast = codec.uncompress(fast)
    reference_paths()
    seen.update(glue=0, sink=0)
    ref_codec = GNNCodec(ckpt16, "cuda")
    assert ref_codec.compress(x, 1e-3, **kw) == fast
    assert not seen["glue"] and not seen["sink"]  # ... and here they did not
    assert torch.equal(ref_codec.uncompress(fast), out_fast)
    assert maxerr(out_fast, x) <= 1e-3 * span(x)


@pytest.mark.parametrize("shape,dtype,chunk", [
    ((12, 9, 8, 7, 6), np.float32, 8), ((20, 18, 12), np.int16, 8)])
def test_stream_independent_of_the_fused_stage_tail(ckpt8, monkeypatch, shape, dtype, chunk):
    """The fused stage tail and its torch reference (what runs without
    Triton) write the same stream and decode either one to the same output:
    multi-chunk, 5-D, the gate firing, the exact integer check."""
    x = field(shape, dtype=dtype)
    codec = GNNCodec(ckpt8, "cuda")
    available = sk.is_available

    def use_fused(on):
        monkeypatch.setattr(sk, "is_available", available if on else lambda device, ndim=1: False)

    streams, outs = [], []
    for on in (True, False):
        use_fused(on)
        streams.append(codec.compress(x, 1e-3, levels=2, chunk_size=chunk, fp16=False))
    assert streams[0] == streams[1] and "gates" in read_stream(streams[0])[0]
    for on in (True, False):
        use_fused(on)
        outs.append(codec.uncompress(streams[0]).numpy())
    assert outs[0].dtype == outs[1].dtype and outs[0].tobytes() == outs[1].tobytes()
    assert maxerr(outs[0], x) <= 1e-3 * span(x)
