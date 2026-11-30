"""The GNN predictor's model and geometry: checkpoint loading, the closed-form
lattice geometry against a brute-force neighbour scan, the chunk halo wiring,
and the eager model's forward."""

import numpy as np
import pytest
import torch

import latec.gnn.geometry as ggeom
from latec.gnn.geometry import (
    CompactFrame,
    build_chunk_geoms,
    build_stage_geoms,
    chunk_halo_info,
    half_directions,
)
from latec import GNNCodec
from latec.gnn.model import (
    CKPT_VERSION,
    DEFAULT_MODEL,
    MODELS,
    MODELS_DIR,
    build_model,
    load_model,
    model_path,
    stage_forward,
)
from latec.gnn.predictor import ChunkedGNNPredictor
from latec.levels import stage_layouts, stage_masks

# --- checkpoints ----------------------------------------------------------------


@pytest.mark.parametrize("version,agg", [(None, None), (6, 1), (8, None), (7, 2)])
def test_loader_rejects_other_formats(tmp_path, version, agg):
    """Only format v7 loads; ``agg_level`` (written by older trainers) must be
    1 when present: another aggregation level is a different model."""
    ckpt = {"d": 8, "state_dict": build_model(8).state_dict()}
    if version is not None:
        ckpt["version"] = version
    if agg is not None:
        ckpt["agg_level"] = agg
    path = tmp_path / "old.pt"
    torch.save(ckpt, path)
    match = "agg_level=2" if agg == 2 else f"format v{CKPT_VERSION}"
    with pytest.raises(ValueError, match=match):
        load_model(path, "cpu")
    with pytest.raises(ValueError, match=match):
        ChunkedGNNPredictor(path, levels=2)


def test_loader_accepts_v7_and_shares_the_model(tmp_path):
    for agg in (None, 1):
        ckpt = {"version": CKPT_VERSION, "d": 8, "state_dict": build_model(8).state_dict()}
        if agg is not None:
            ckpt["agg_level"] = agg
        torch.save(ckpt, tmp_path / f"agg{agg}.pt")
        assert load_model(tmp_path / f"agg{agg}.pt", "cpu").d == 8
    a = ChunkedGNNPredictor(tmp_path / "agg1.pt", levels=2)
    b = ChunkedGNNPredictor(tmp_path / "agg1.pt", levels=3)
    assert a.model is b.model


def test_shipped_models_load_by_name_and_paths_still_work(tmp_path):
    """The shipped models (``MODELS``) are format v7, resolve by name, and are
    the only files in the package's checkpoint dir; any other checkpoint
    (e.g. a fine-tuned one) is used by its path."""
    assert sorted(p.stem for p in MODELS_DIR.glob("*.pt")) == sorted(MODELS)
    for name, width in (("default", 64), ("fast", 32)):
        path = model_path(name)
        assert torch.load(path, map_location="cpu", weights_only=True)["version"] == CKPT_VERSION
        assert load_model(path, "cpu").d == width
    assert GNNCodec().checkpoint_path == model_path(DEFAULT_MODEL) == MODELS_DIR / "default.pt"
    own = tmp_path / "finetuned.pt"
    own.write_bytes(model_path("fast").read_bytes())
    assert GNNCodec(own, "cpu").checkpoint_path == own
    assert GNNCodec(str(own), "cpu").checkpoint_hash == GNNCodec("fast", "cpu").checkpoint_hash
    with pytest.raises(FileNotFoundError, match="shipped models: default, fast"):
        GNNCodec("d64", "cpu")


# --- geometry against a brute-force scan -----------------------------------------


def _shift(arr, offset, fill):
    """result[p] = arr[p + offset], out-of-bounds filled with ``fill``."""
    out = np.full_like(arr, fill)
    src, dst = [], []
    for o, n in zip(offset, arr.shape):
        src.append(slice(o, n) if o >= 0 else slice(0, n + o))
        dst.append(slice(0, n - o) if o >= 0 else slice(-o, n))
    out[tuple(dst)] = arr[tuple(src)]
    return out


def scan_lines(known, qidx, max_radius):
    """``(ip, in_, dp, dn, vp, vn)`` at the query points: per line (one per
    axis) and side, the nearest known cell found by stepping out one cell at
    a time, up to ``min(max_radius, max(shape))`` steps."""
    flat = np.arange(known.size, dtype=np.int64).reshape(known.shape)
    limit = min(max_radius, max(known.shape))
    cols = {k: [] for k in ("ip", "in_", "dp", "dn", "vp", "vn")}
    for h in half_directions(known.ndim):
        for sign, (ki, kd, kv) in ((1, ("ip", "dp", "vp")), (-1, ("in_", "dn", "vn"))):
            idx = np.zeros(known.shape, np.int64)
            dist = np.ones(known.shape, np.float32)
            found = np.zeros(known.shape, bool)
            for step in range(1, limit + 1 if known.any() else 1):
                off = tuple(sign * step * c for c in h)
                new = _shift(known, off, False) & ~found
                idx[new] = _shift(flat, off, -1)[new]
                dist[new] = step
                found |= new
            for k, a in ((ki, idx), (kd, dist), (kv, found)):
                cols[k].append(a.reshape(-1)[qidx])
    return tuple(np.stack(cols[k]) for k in ("ip", "in_", "dp", "dn", "vp", "vn"))


@pytest.mark.parametrize(
    "shape,levels,stride,max_radius",
    [
        ((64, 64), 4, 16, 4),  # small radius: the `<= limit` gate
        ((70, 90), 3, 8, 64),  # not a multiple of the stride
        ((16, 16, 16), 2, 4, 16),
        ((33, 1, 7), 4, 8, 3),  # size-1 axis, radius below the coarse steps
        ((5,), 3, 4, 64),  # 1-D, levels > log2(stride)
    ],
)
def test_region_geometry_matches_scan(shape, levels, stride, max_radius):
    """The trainer's lattice geometry reproduces the scan per stage, line and
    side (rows, distances, validity), with the line statics of the axes."""
    geoms = build_stage_geoms(shape, levels, stride, max_radius)
    known = np.zeros(shape, bool)
    gi = 0
    nd = len(shape)
    for mask in stage_masks(shape, levels, stride):
        if mask.any():
            g = geoms[gi]
            qidx = np.ravel_multi_index(np.nonzero(mask), shape)
            assert np.array_equal(g.query_idx.numpy(), qidx)
            for name, a, b in zip(("ip", "in_", "dp", "dn", "vp", "vn"), g.lines(0, g.M),
                                  scan_lines(known, qidx, max_radius)):  # fmt: skip
                assert np.array_equal(a.numpy(), b), (name, gi)
            assert np.allclose(g.cos.numpy(), np.asarray(half_directions(nd), np.float32))
            assert g.ndim == nd
            gi += 1
        known |= mask
    assert gi == len(geoms)
    assert half_directions(3) == [(0, 0, 1), (0, 1, 0), (1, 0, 0)]  # line l = axis nd-1-l


@pytest.mark.parametrize(
    "shape,levels,stride",
    [((64, 64), 2, 16), ((64, 64), 3, 7), ((8, 8), 0, 2), ((), 2, 4)],
)
def test_region_geometry_rejects_bad_schedules(shape, levels, stride):
    with pytest.raises(ValueError):
        build_stage_geoms(shape, levels, stride, 64)


@pytest.mark.parametrize(
    "shape,levels,stride",
    [
        ((9,), 3, 4),
        ((3, 5), 2, 4),  # extents below the stride
        ((17, 16), 3, 8),
        ((13, 7, 5), 3, 4),  # odd extents, levels > log2(stride)
        ((5, 3, 4, 3, 2), 2, 2),  # rank 5, ragged
    ],
)
def test_chunk_geometry_matches_scan(shape, levels, stride):
    """The codec's chunk geometry reproduces the scan on the halo-padded
    frame, where a cell is known before a stage iff its periodic (period
    ``stride``) schedule says so; also the referenced halo band, the stage
    chain and one progress tick per stage."""
    ticks = []
    cg = ggeom._ChunkGeoms(shape, levels, stride, None, ticks.append)
    assert sum(ticks) == len(cg.geoms)
    padded = tuple(n + 2 * stride for n in shape)
    assert cg.padded_shape == padded
    tile = (stride,) * len(shape)
    known_tile = np.zeros(tile, bool)
    reps = tuple(-(-p // stride) for p in padded)
    refs = []
    masks = stage_masks(shape, levels, stride)
    for g, mask, tmask in zip(cg.geoms, masks, stage_masks(tile, levels, stride), strict=True):
        if not mask.any():
            assert g is None
        else:
            known = np.tile(known_tile, reps)[tuple(slice(0, p) for p in padded)]
            qidx = np.ravel_multi_index((np.stack(np.nonzero(mask), 1) + stride).T, padded)
            np.testing.assert_array_equal(g.idx_np, qidx)
            want = scan_lines(known, qidx, stride)
            for name, got, exp in zip(("ip", "in_", "dp", "dn", "vp", "vn"), g.lines(0, g.M), want):
                np.testing.assert_array_equal(got.numpy(), exp, err_msg=name)
            refs += [ip[v] for ip, v in zip(want[:2], want[4:])]
        known_tile |= tmask
    ref = np.unique(np.concatenate(refs))
    rc = np.stack(np.unravel_index(ref, padded), 1) - stride
    outside = np.any((rc < 0) | (rc >= np.asarray(shape)), axis=1)
    np.testing.assert_array_equal(cg.ref_halo_flat, ref[outside])
    np.testing.assert_array_equal(cg.ref_halo_coords, rc[outside])
    assert cg.chain == [0] + [i for i, g in enumerate(cg.geoms) if i and g is not None]


def test_chunk_geometry_beyond_rank_8():
    """Parity codes widen past 8 axes: a rank-9 chunk's first level."""
    shape, stride = (3, 2, 2, 2, 2, 2, 2, 2, 3), 2
    cg = ggeom._ChunkGeoms(shape, 1, stride, None)
    assert len(cg.geoms) == 1 + 2 * 9 - 1
    assert sum(g.M for g in cg.geoms if g is not None) == int(np.prod(shape))
    for g in cg.geoms[1:]:
        if g is None:
            continue
        ip, in_, dp, dn, vp, vn = (t.numpy() for t in g.lines(0, g.M))
        coords = np.stack(np.unravel_index(g.idx_np, cg.padded_shape), 1) - stride
        np.testing.assert_array_equal(vp.T, (coords & 1)[:, ::-1].astype(bool))
        np.testing.assert_array_equal(vn, vp)
        assert (dp[vp] == 1).all() and (dn[vn] == 1).all()


@pytest.mark.parametrize("edges, shape", [((16, 16), (32, 16)), ((5, 5, 4, 4), (10, 10, 8, 8))])
def test_stage_offsets_match_ravel_multi_index(edges, shape):
    """``stage_offsets`` addresses the full tensor for every chunk origin: an
    off-by-one would silently read the wrong reconstruction cells."""
    cg = build_chunk_geoms(edges, 2, 4, None)
    strides = np.cumprod((1,) + tuple(shape)[:0:-1])[::-1].astype(np.int64)
    offsets = cg.stage_offsets(strides)
    assert cg.stage_offsets(strides.copy()) is offsets  # once per encode
    origin = tuple(n - e for n, e in zip(shape, edges))  # far chunk on every axis
    for g, off, mask in zip(cg.geoms, offsets, stage_masks(edges, 2, 4), strict=True):
        if g is None:
            assert off is None
            continue
        coords = np.stack(np.nonzero(mask), 1) + origin
        expect = np.ravel_multi_index(coords.T, shape)
        assert np.array_equal(off + int(np.asarray(origin) @ strides), expect)


def test_frame_message_blocks_match_per_tile_nonzero():
    """A frame's batched message blocks equal the per-tile nonzero ones, at a
    query tile with several tiles per stage, over a raster pass of a grid
    with interior, edge and ragged chunks."""

    class P:
        chunk_slices = ChunkedGNNPredictor.chunk_slices

    p = P()
    p.shape, p.edges = (21, 13), (4, 4)
    p.grid = tuple(-(-n // e) for n, e in zip(p.shape, p.edges))
    coded = np.zeros(int(np.prod(p.grid)), bool)
    cache = {}
    for ci in range(len(coded)):
        sl = p.chunk_slices(ci)
        cshape = tuple(q.stop - q.start for q in sl)
        cg = build_chunk_geoms(cshape, 2, 4, None, cache=cache)
        origin = [q.start for q in sl]
        frame = CompactFrame(cg, origin, p.shape, p.edges, p.grid, coded, None, m_tile=7)
        halo = chunk_halo_info(cg, origin, p.shape, p.edges, p.grid, coded)[0]
        remap = ggeom._build_remap(np.concatenate([cg.interior_flat, halo]), cg.n_padded, None)
        for base, g in zip(cg.geoms, frame.geoms):
            if base is None:
                assert g is None
                continue
            ip, in_, dp, dn, vp, vn = base.lines(0, base.M)
            ip, in_ = remap(ip), remap(in_)
            lines = (ip, in_, dp, dn, vp & (ip != 0), vn & (in_ != 0))
            ref = ggeom._message_blocks_from_lines(lines, base.cos, base.M, 7)
            assert len(ref) == len(g.message_blocks) == -(-g.M // 7)
            for a, b in zip(ref, g.message_blocks):
                for name in ("valid", "live_idx", "ip", "in_", "line_of",
                             "logdp", "logdn", "side_idx", "side_positive"):  # fmt: skip
                    assert torch.equal(getattr(a, name), getattr(b, name)), name
        coded[ci] = True


def test_halo_links_follow_the_coded_flags():
    """Two stacked 16x16 chunks: the top one sees the bottom one across its
    high face only once that chunk is coded, and never sees a halo cell
    outside the tensor."""
    edges, shape, grid = (16, 16), (32, 16), (2, 1)
    cg = build_chunk_geoms(edges, 3, 8, None)

    def halo_links(coded):
        frame = CompactFrame(cg, (0, 0), shape, edges, grid, np.array(coded), None)
        total = 0
        for s in cg.chain[1:]:
            for b in frame.geoms[s].message_blocks:
                # per live pair: which ends are valid (one-sided pairs say which)
                vp = torch.ones(b.n_live, dtype=torch.bool)
                vp[b.side_idx] = b.side_positive
                vn = torch.ones(b.n_live, dtype=torch.bool)
                vn[b.side_idx] = ~b.side_positive
                total += int((vp & (b.ip > frame.n_interior)).sum())
                total += int((vn & (b.in_ > frame.n_interior)).sum())
        return total

    def present(coded):
        return chunk_halo_info(cg, (0, 0), shape, edges, grid, np.array(coded))[0]

    assert len(present([False, True])) > len(present([False, False]))
    assert halo_links([False, True]) > halo_links([False, False])
    out = np.any((cg.ref_halo_coords < 0) | (cg.ref_halo_coords >= np.array(shape)), axis=1)
    assert not np.isin(cg.ref_halo_flat[out], present([True, True])).any()


def test_axial_plan_partitions_every_stage():
    """The fused path's class rows tile each stage exactly, in schedule order."""
    for cshape, levels, stride in [((17, 9, 5), 3, 8), ((5, 5, 4, 1), 2, 4)]:
        plan = ggeom._AxialPlan(cshape, levels, stride)
        lays = stage_layouts(cshape, levels, stride)
        nd = len(cshape)
        assert sum(st[2] for st in plan.stages if st) == plan.n_points == int(np.prod(cshape))
        for si, (st, lay) in enumerate(zip(plan.stages, lays)):
            if st is None:
                assert lay.size == 0
                continue
            row0, n_cls, M, s = st
            assert M == lay.size and s == (0 if si == 0 else lay.stride)
            ranks = []
            for r in plan.rows[row0 : row0 + n_cls]:
                base, step, off, code = r[:4]
                ax = r[4:].reshape(nd, 4)
                m = np.indices(tuple(ax[:, 1])).reshape(nd, -1)
                ranks.append(off + (m * ax[:, 3:4]).sum(0))
            assert np.array_equal(np.sort(np.concatenate(ranks)), np.arange(M))


# --- eager model ------------------------------------------------------------------


@pytest.mark.parametrize("shape,levels,stride", [((64, 64), 4, 16), ((16, 16, 16), 2, 4)])
def test_forward_is_finite_and_deterministic(shape, levels, stride):
    """The same weights run on any rank; the anchor stage, predicted with
    nothing known, is finite too (null token)."""
    torch.manual_seed(0)
    model = build_model(d=16).eval()
    geoms = build_stage_geoms(shape, levels, stride, 64)
    gp, gh = geoms[0], geoms[1]
    x = torch.rand(2, int(np.prod(shape)))
    E = torch.zeros(2, x.shape[1], len(shape), model.d)
    with torch.no_grad():
        runs = [stage_forward(model, E.clone(), gp, gh, x[:, gp.idx_np], eb=0.01)[0]
                for _ in range(2)]
        (anchors, _), _, _ = stage_forward(model, E, None, gp, None, eb=0.01)
    (mu, log_b), (mu2, log_b2) = runs
    assert mu.shape == log_b.shape == (2, gh.M)
    assert torch.isfinite(mu).all() and torch.isfinite(anchors).all()
    assert torch.equal(mu, mu2) and torch.equal(log_b, log_b2)
    assert model.init.net[0].in_features == 1  # revealed points: value only


def test_finalize_ctx_reuse_is_exact():
    torch.manual_seed(0)
    model = build_model(d=8).eval()
    gp, gh = build_stage_geoms((16, 16), 2, 4, 16)[:2]
    E = torch.zeros(2, 256, gp.ndim, model.d)
    vals = torch.rand(2, gp.M)
    with torch.no_grad():
        ctx = model.embed(E, gp)
        a = stage_forward(model, E, gp, gh, vals, eb=0.01)
        b = stage_forward(model, E, gp, gh, vals, finalize_ctx=ctx, eb=0.01)
    assert torch.equal(a[1], b[1]) and torch.equal(a[2], b[2])
    assert all(torch.equal(x, y) for x, y in zip(a[0], b[0]))


def test_axes_differ_only_through_the_direction_states():
    """With the direction-state table zeroed, an axis-symmetric field gives
    identical per-axis contexts; the learned table breaks the symmetry, and
    its per-line rows equal the per-pair lookup."""
    torch.manual_seed(0)
    model = build_model(d=8).eval()
    geoms = build_stage_geoms((16, 16), 2, 4, 16)
    gp = geoms[1]
    E = torch.randn(2, 256, 1, model.d).expand(-1, -1, gp.ndim, -1).contiguous()
    ds = model.dir_state
    with torch.no_grad():
        block = geoms[2].message_blocks[0]
        sp, sn = ds.line_states(block.line_cos, torch.float32)
        cos = block.line_cos[block.line_of]
        assert torch.equal(sp[block.line_of], ds.table[ds._index(cos, 1.0)])
        assert torch.equal(sn[block.line_of], ds.table[ds._index(cos, -1.0)])
        assert len(gp.message_blocks) == 1
        assert bool(model._line_messages(E, gp.message_blocks[0])[1].any())
        learned = ds.table.clone()
        ds.table.zero_()
        ctx = model.embed(E, gp)
        assert torch.allclose(ctx[..., 0, :], ctx[..., 1, :])
        ds.table.copy_(learned)
        ctx = model.embed(E, gp)
        assert not torch.allclose(ctx[..., 0, :], ctx[..., 1, :])


def test_attn_pool_inference_buffer_matches_autograd_path():
    """Inference-mode AttnPool writes the value projection into the null-token
    buffer instead of concatenating; it equals the autograd path, and an
    omitted mask equals an all-false one."""
    torch.manual_seed(1)
    pool = build_model(d=8).eval().axis_pool
    msgs = torch.randn(3, 2, 37, 8)
    valid = torch.rand(3, 37) > 0.3
    with torch.enable_grad():
        want = pool(msgs, ~valid).detach()
        want_all = pool(msgs, torch.zeros(3, 37, dtype=torch.bool)).detach()
    with torch.no_grad():
        assert torch.equal(pool(msgs, ~valid), want)
        assert torch.equal(pool(msgs), want_all)
