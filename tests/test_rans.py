"""Entropy coding: the stage models (``entropy.rans``), the segment coder
(``entropy.gpu_rans``). The segment layout is pinned by an independent reference encoder (``StageEncoder``'s documented
layout, coded through lcrans directly) that must give the same bytes.
"""

import struct

import lcrans
import numpy as np
import pytest
import torch

from latec.entropy import gpu_rans as gr
from latec.entropy import rans
from latec.entropy.rans import (
    MAX_KEXP,
    N_LEVELS,
    SHAPES,
    SHIFT_RANGE,
    level_weights,
    pack_shift,
    scale_to_level,
    stage_model,
    unpack_shift,
)
from tests.helpers import (
    choose_model,
    clear_model_cache,
    model_bits,
    scale_grid,
    stage_kexp,
    stage_pairs,
    stage_symbols,
)

RADIUS = 1 << 15
DEVICES = ["cpu", pytest.param("cuda", marks=pytest.mark.gpu_rans)]


@pytest.fixture()
def model_cache():
    """A clean ``rans`` model cache, cleared again afterwards."""
    clear_model_cache()
    yield rans
    clear_model_cache()


# --- stage models and their host choice ---------------------------------------------------------


def _best_unshifted(codes, levels, radius, kexp):
    """The shift-free dictionary pick (the pricer's best entry at shift 0)."""
    pairs = [torch.from_numpy(a) for a in stage_pairs(codes, levels, radius, kexp)]
    return int(np.argmin(rans._Pricer(*pairs, [len(pairs[0])], [kexp])([0])[0]))


@pytest.mark.parametrize("miscal", [-12, 0, 15])
def test_choose_model_recalibrates_and_beats_laplace(miscal):
    """Codes drawn at level 30's scale, labelled ``30 + miscal``: the shift
    undoes the miscalibration and the pick never costs more than the
    shift-free best entry, which itself never loses to the plain Laplace."""
    rng = np.random.default_rng(5)
    q = np.rint(rng.laplace(0.0, scale_grid(1e-3)[30], 20000) / 2e-3)
    codes = np.clip(q + RADIUS, 1, 2 * RADIUS - 1).astype(np.uint32)
    levels = np.full(len(codes), 30 + miscal, np.uint8)
    kexp = stage_kexp(codes, RADIUS)
    shape, shift = choose_model(codes, levels, RADIUS, kexp)
    assert abs(shift + miscal) <= 1
    plain = _best_unshifted(codes, levels, RADIUS, kexp)
    bits = model_bits(codes, levels, RADIUS, kexp=kexp, shape=shape, shift=shift)
    assert bits <= model_bits(codes, levels, RADIUS, kexp=kexp, shape=plain) * 1.001
    assert model_bits(codes, levels, RADIUS, kexp=kexp, shape=plain) <= model_bits(
        codes, levels, RADIUS, kexp=kexp, shape=0
    )


def test_choose_model_sees_every_lattice_phase():
    """Whole residue classes of a stage can be exact; a strided sample whose
    step shares their period saw only zeros and drove the shift to its
    sharpest end. The pick must price the real stage."""
    rng = np.random.default_rng(3)
    q = np.rint(rng.laplace(0.0, 6.0, 80_000)).astype(np.int64)
    q[::4] = 0
    codes = (RADIUS + q).astype(np.uint32)
    levels = np.full(len(codes), 30, np.uint8)
    kexp = stage_kexp(codes, RADIUS)
    shape, shift = choose_model(codes, levels, RADIUS, kexp)
    plain = _best_unshifted(codes, levels, RADIUS, kexp)
    assert model_bits(codes, levels, RADIUS, kexp=kexp, shape=shape, shift=shift) <= (
        model_bits(codes, levels, RADIUS, kexp=kexp, shape=plain) * 1.001
    )


@pytest.mark.parametrize("radius", [64, 1 << 15])
def test_hist_scorer_matches_per_point_scoring(radius):
    rng = np.random.default_rng(radius)
    for n, spread in [(1, 1.0), (5000, 0.5), (120000, 300.0)]:
        q = np.clip(np.rint(rng.laplace(0, spread, n)), 1 - radius, radius - 1)
        codes = (q + radius).astype(np.uint32)
        codes[rng.random(n) < 0.01] = 0
        levels = rng.integers(0, 64, n).astype(np.uint8)
        kexp = stage_kexp(codes, radius)
        syms, _rows = stage_symbols(codes, levels, radius, kexp)
        w, lv = level_weights(kexp), levels.astype(np.int64)
        costs = []
        for d, wt in SHAPES:
            p = (1 - wt) * w[lv, syms] + wt * w[np.minimum(lv + d, 63), syms]
            costs.append(-np.log2(np.maximum(p, 2.0**-24)).sum())
        want = int(np.argmin(costs))
        assert _best_unshifted(codes, levels, radius, kexp) == want


def test_scale_shift_field():
    """The shift's 6-bit field is two's complement over the whole range."""
    for s in range(-SHIFT_RANGE, SHIFT_RANGE + 1):
        assert unpack_shift(pack_shift(s)) == s
    with pytest.raises(ValueError):
        pack_shift(SHIFT_RANGE + 1)


# --- model cache ----------------------------------------------------------------


def test_model_cache_is_a_byte_bounded_lru(model_cache, monkeypatch):
    """Released models are evicted least recently *used* first once the
    cache outgrows its budget, and an evicted model rebuilds to the same
    tables; a model has one row per scale level."""
    assert stage_model(4, 3).n_rows == N_LEVELS and stage_model(4, 3).precision == 24
    with pytest.raises(ValueError):
        stage_model(MAX_KEXP + 1)
    one = rans._nbytes(stage_model(9, 0))  # every shape at kexp 9: same size
    cdf = stage_model(9, 1).cdf.copy()
    clear_model_cache()
    monkeypatch.setattr(rans, "_MODEL_BUDGET_BYTES", int(3.2 * one))
    for shape in range(3):
        stage_model(9, shape)
    assert stage_model(9, 0) is rans._models[(9, 0)]  # a hit refreshes it
    stage_model(9, 3)
    assert list(rans._models) == [(9, 2), (9, 0), (9, 3)]
    assert rans._model_bytes <= rans._MODEL_BUDGET_BYTES
    np.testing.assert_array_equal(stage_model(9, 1).cdf, cdf)


def test_model_cache_keeps_the_models_in_use(model_cache, monkeypatch):
    """A model something still holds is neither evicted nor counted (dropping
    it frees nothing): models that outgrow the budget together are found again
    instead of rebuilt, and do not push out the small ones used meanwhile.
    Once released, the next insertion trims them, LRU first."""
    monkeypatch.setattr(rans, "_MODEL_BUDGET_BYTES", 4 << 20)
    del_me = stage_model(2, 0)  # ~20 KB
    del del_me
    held = [stage_model(9, shape) for shape in range(8)]  # ~1.5 MB each
    assert rans._model_bytes > 2 * rans._MODEL_BUDGET_BYTES
    assert all(stage_model(9, s) is m for s, m in enumerate(held))
    assert (2, 0) in rans._models
    del held
    new = stage_model(9, 8)
    assert rans._model_bytes <= rans._MODEL_BUDGET_BYTES + rans._nbytes(new)
    assert list(rans._models)[-3:] == [(9, 6), (9, 7), (9, 8)]
    assert (2, 0) not in rans._models


def test_trim_bounds_the_device_tables_it_keeps(model_cache, monkeypatch):
    """``trim_model_cache`` keeps the device tables of at most
    ``_DEVICE_BUDGET_BYTES`` of the released models, most recent first (the
    others re-upload, not rebuild), and trims the host tables to the
    budget; a model in use keeps everything."""
    held = stage_model(9, 0)
    for shape in range(1, 4):
        stage_model(9, shape)
    for shape in range(4):
        rans._models[(9, shape)].device_tables("cpu", encode=True)
    dev = rans._dev_nbytes(held)
    monkeypatch.setattr(rans, "_DEVICE_BUDGET_BYTES", int(1.5 * dev))
    rans.trim_model_cache()
    assert len(rans._models) == 4
    assert [rans._dev_nbytes(rans._models[(9, s)]) for s in range(4)] == [dev, 0, 0, dev]
    t = rans._models[(9, 1)].device_tables("cpu")
    np.testing.assert_array_equal(t["cdf"].numpy(), rans._models[(9, 1)].cdf)
    monkeypatch.setattr(rans, "_MODEL_BUDGET_BYTES", rans._nbytes(held))
    rans.trim_model_cache()
    assert list(rans._models) == [(9, 0)]


# --- segment coder (gpu_rans) ---------------------------------------------------


def _stage(rng, n, scale=3.0, clip=None, radius=RADIUS):
    """Laplace bins whose per-point scale varies around ``scale`` (in bins),
    each point's level the one its scale maps to, as the codec assigns them."""
    b = scale * np.exp(rng.uniform(-1.0, 1.0, n))
    q = np.rint(rng.laplace(0, b)).astype(np.int64)
    clip = radius if clip is None else clip
    codes = np.where(np.abs(q) < clip, q + radius, 0).astype(np.int32)
    levels = scale_to_level(2.0 * b, 1.0)  # bins are 2 eb wide
    return codes, levels, rng.standard_normal(n).astype(np.float32)


def _encode(stages, device, radius=RADIUS, **kw):
    enc = gr.StageEncoder(device, radius, **kw)
    for c, lv, x in stages:
        enc.add(*(torch.from_numpy(a).to(device) for a in (c, lv, x)))
    return enc.finish()


def _decode(blob, stages, device, radius=RADIUS):
    dec = gr.StageDecoder(blob, 0, device, radius)
    out = []
    for _c, lv, _x in stages:
        codes, outl = dec.decode(torch.from_numpy(lv).to(device))
        out.append((codes.cpu().numpy(),
                    np.zeros(0, np.float32) if outl is None else outl.cpu().numpy()))  # fmt: skip
    return out, dec.finish()


def _check_roundtrip(blob, stages, device, radius=RADIUS):
    out, end = _decode(blob, stages, device, radius)
    assert end == len(blob)
    for (c, _, x), (got, outl) in zip(stages, out):
        np.testing.assert_array_equal(got, c)
        np.testing.assert_array_equal(outl, x[c == 0])


def _segments(blob):
    """``[(offset, n_stages, n_outliers, lanes)]`` of a block."""
    (n_seg,) = struct.unpack_from("<I", blob, 0)
    off, out = 4, []
    for _ in range(n_seg):
        T, n_out = struct.unpack_from("<II", blob, off)
        desc = np.frombuffer(blob, "<u2", count=T, offset=off + 8)
        n_cnt = int(((desc >> 9) & 1).sum())
        dec = lcrans.Decoder(blob, off + 8 + 2 * T + 4 * n_cnt + 4 * n_out)
        out.append((off, T, n_out, dec.lanes))
        off = dec.end
    assert off == len(blob)
    return out


def _parse_desc(blob):
    """``(kexps, shapes, shifts)`` of every segment's stages, back to back."""
    kexps, shapes, shifts = [], [], []
    for off, T, _n_out, _lanes in _segments(blob):
        desc = np.frombuffer(blob, "<u2", count=T, offset=off + 8).astype(int)
        raw = (desc >> 10) & 63
        kexps += (desc & 0xF).tolist()
        shapes += ((desc >> 4) & 0x1F).tolist()
        shifts += np.where(raw >= 32, raw - 64, raw).tolist()
    return kexps, shapes, shifts


def _ref_cut(sizes, budget):
    """The documented rule: a stage that would overflow the open segment
    closes it first."""
    cuts, lo, fill = [], 0, 0
    for t, n in enumerate(sizes):
        if fill and fill + n > budget:
            cuts.append((lo, t))
            lo, fill = t, 0
        fill += n
    return cuts + ([(lo, len(sizes))] if sizes else [])


def _ref_stream(stages, n_max, budget, radius=RADIUS, desc=None):
    """Independent encoder for the documented block (numpy + lcrans), under
    the model picks ``desc`` the block signals."""
    kexps, shapes, shifts = desc
    parts = [struct.pack("<I", len(_ref_cut([len(c) for c, _, _ in stages], budget)))]
    for lo, hi in _ref_cut([len(c) for c, _, _ in stages], budget):
        enc = lcrans.Encoder(lanes=n_max)
        seg = stages[lo:hi]
        for (codes, lv, _), k, sh, d in zip(seg, kexps[lo:hi], shapes[lo:hi], shifts[lo:hi]):
            syms = np.where(codes == 0, 0, codes.astype(np.int64) - radius + (1 << k))
            rows = np.clip(lv.astype(np.int64) + d, 0, 63)
            enc.add(syms.astype(np.int32), rows.astype(np.int32), stage_model(k, sh))
        n_out = [int((c == 0).sum()) for c, _, _ in seg]
        outl = np.concatenate([x_[c == 0] for c, _, x_ in seg]).astype("<f4")
        words = [k | (s << 4) | (int(o > 0) << 9) | ((d & 63) << 10) for k, s, o, d in
                 zip(kexps[lo:hi], shapes[lo:hi], n_out, shifts[lo:hi])]  # fmt: skip
        parts += [struct.pack("<II", len(seg), len(outl)), np.array(words, "<u2").tobytes(),
                  np.array([o for o in n_out if o], "<u4").tobytes(), outl.tobytes(),
                  enc.finish()]  # fmt: skip
    return b"".join(parts)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    "sizes,n_max,budget,total",
    [
        ((1,), 32, None, None),
        ((5, 200, 40, 700), 96, None, None),  # forced lanes over a partial block
        ((700, 3, 260), 5000, None, None),  # more lanes than symbols: clamped
        ((5, 200, 40, 700, 40_000), None, None, None),  # lcrans' lane policy
        ((5, 200, 40, 700, 3, 260), 32, 300, 10),  # cuts; undersized sizing hint
        ((64, 64, 64), 32, 64, None),  # one stage per segment, exactly full
    ],
)
def test_segment_layout_matches_reference(device, sizes, n_max, budget, total):
    """Segments cut where the documented rule says, each window the smallest
    that fits, the bytes those of the reference encoder; the sizing hint
    never changes them; the block round-trips."""
    rng = np.random.default_rng(sum(sizes) + (n_max or 0))
    stages = [_stage(rng, n, scale=4.0, clip=60) for n in sizes]
    budget = budget or gr.SEGMENT_POINTS
    blob = _encode(stages, device, n_max=n_max, segment_points=budget, total_points=total)
    desc = _parse_desc(blob)
    for (c, _, _), k in zip(stages, desc[0]):
        inr = c[c != 0].astype(np.int64) - RADIUS
        assert k == max(1, int(np.abs(inr).max(initial=0)).bit_length())
    segs = _segments(blob)
    assert [T for _o, T, _n, _l in segs] == [hi - lo for lo, hi in _ref_cut(list(sizes), budget)]
    if n_max is not None and len(segs) == 1:
        assert segs[0][3] == min(n_max, sum(sizes))
    assert blob == _ref_stream(stages, n_max, budget, desc=desc)
    if total is not None:
        assert blob == _encode(stages, device, n_max=n_max, segment_points=budget)
    _check_roundtrip(blob, stages, device)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("offset", [-9, 7])
def test_segment_shift_recalibrates(device, offset):
    rng = np.random.default_rng(11 + offset)
    stages = []
    for n in (900, 2500):
        c, lv, x = _stage(rng, n, scale=4.0, clip=60)
        stages.append((c, np.clip(lv.astype(int) + offset, 0, 63).astype(np.uint8), x))
    blob = _encode(stages, device, n_max=64)
    desc = _parse_desc(blob)
    assert all(abs(d + offset) <= 2 for d in desc[2]), desc[2]
    assert blob == _ref_stream(stages, 64, gr.SEGMENT_POINTS, desc=desc)
    _check_roundtrip(blob, stages, device)


@pytest.mark.parametrize("device", DEVICES)
def test_segment_roundtrips(device):
    """Peaked, wide-window and widest-window stages, all-outlier stages,
    many segments with and without outliers (scan order kept)."""
    rng = np.random.default_rng(1)
    q = rng.integers(-(RADIUS - 1), RADIUS, 3000)
    widest = ((q + RADIUS).astype(np.int32), rng.integers(0, 64, 3000).astype(np.uint8),
              rng.standard_normal(3000).astype(np.float32))  # fmt: skip
    allout = (np.zeros(100, np.int32), np.zeros(100, np.uint8),
              rng.standard_normal(100).astype(np.float32))  # fmt: skip
    stages = [_stage(rng, 1), _stage(rng, 4096, scale=0.3), widest, allout,
              _stage(rng, 50_000, scale=50.0, clip=900), _stage(rng, 33)]  # fmt: skip
    for i in range(10):
        n = int(rng.integers(50, 400))
        stages.append(_stage(rng, n, scale=1.0, clip=1000) if i % 3 else
                      _stage(rng, n, scale=30.0, clip=20))  # fmt: skip
    for kw in ({}, {"n_max": 32, "segment_points": 500}):
        blob = _encode(stages, device, **kw)
        _check_roundtrip(blob, stages, device)
    assert _parse_desc(_encode(stages[2:4], device))[0] == [15, 1]
    assert sum(1 for s in _segments(blob) if s[2]) >= 3


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("radius", [1, 3, 1 << 16])
def test_segment_radius_extremes(device, radius):
    """Tiny radii; past the int16 store, int32 codes."""
    rng = np.random.default_rng(radius)
    stages = [_stage(rng, 3000, scale=5.0 if radius > 3 else 1.0,
                     clip=200 if radius > 3 else radius, radius=radius)]  # fmt: skip
    assert gr.StageEncoder(device, radius)._narrow == (radius <= RADIUS)
    _check_roundtrip(_encode(stages, device, radius=radius), stages, device, radius)


@pytest.mark.gpu_rans
def test_segment_streams_cross_devices(monkeypatch):
    """A block coded on CUDA (lcrans on the host or per segment on the GPU:
    the same bytes) decodes on the CPU and the other way round; each is the reference
    layout of its own (signalled) model picks."""
    rng = np.random.default_rng(17)
    stages = [_stage(rng, n, scale=4.0, clip=60) for n in (5, 900, 40, 3000)]
    for enc_dev, dec_dev in (("cuda", "cpu"), ("cpu", "cuda")):
        blob = _encode(stages, enc_dev, segment_points=1000)
        if enc_dev == "cuda":
            with monkeypatch.context() as m:
                m.setattr(gr, "is_available", lambda device=None: False)
                assert _encode(stages, enc_dev, segment_points=1000) == blob
        assert blob == _ref_stream(stages, None, 1000, desc=_parse_desc(blob))
        _check_roundtrip(blob, stages, dec_dev)


@pytest.mark.gpu_rans
def test_decoder_picks_the_gpu_for_wide_segments():
    """Each segment decodes where lcrans' cost model (``on_host``) puts it: a
    wide one on the GPU, a narrow one (a low-rate segment) on the host; the
    codes land on the decoder's device either way, and ``coder_device``
    overrides the pick."""
    rng = np.random.default_rng(23)
    stages = [_stage(rng, n) for n in (3000, 2500)]
    arch = torch.cuda.get_device_capability()[0]
    picks = []
    for lanes in (4, 1024):
        blob = _encode(stages, "cuda", n_max=lanes, segment_points=3000)
        dec = gr.StageDecoder(blob, 0, "cuda", RADIUS)
        gpu = [not lcrans.coder.on_host(sg.dec.lanes, sg.dec.width, True, arch=arch)
               for sg in dec.segments]  # fmt: skip
        assert [sg.dec.on_gpu for sg in dec.segments] == gpu
        picks += gpu
        forced = gr.StageDecoder(blob, 0, "cuda", RADIUS, coder_device="cpu")
        assert not any(sg.dec.on_gpu for sg in forced.segments)
        _check_roundtrip(blob, stages, "cuda")
    assert picks == [False, False, True, True]  # both routes covered


@pytest.mark.gpu_rans
def test_background_coding_matches_inline():
    """Segments coded on the worker thread and side stream give the bytes of
    inline coding, and the caller may overwrite its stage tensors right
    after ``add``."""
    rng = np.random.default_rng(15)
    stages = [_stage(rng, int(rng.integers(20, 3000)), scale=20.0, clip=30) for _ in range(40)]
    blobs = []
    for overlap in (False, True):
        enc = gr.StageEncoder("cuda", RADIUS, segment_points=2500)
        enc.overlap = overlap
        buf = [torch.empty(3000, dtype=dt, device="cuda")
               for dt in (torch.int32, torch.uint8, torch.float32)]  # fmt: skip
        for stage in stages:
            n = len(stage[0])
            for b, a in zip(buf, stage):
                b[:n].copy_(torch.from_numpy(a))
            enc.add(*(b[:n] for b in buf))
            for b in buf:
                b.fill_(7)
        blobs.append(enc.finish())
    assert blobs[0] == blobs[1] and len(_segments(blobs[0])) > 10
    _check_roundtrip(blobs[1], stages, "cuda")


def _sink_encode(stages, device, radius, **kw):
    """`_encode` through ``StageEncoder.sink``: the producer stores what
    ``add`` stores (as the fused stage tail does in its epilogue)."""
    enc = gr.StageEncoder(device, radius, **kw)
    for c, lv, x in stages:
        codes, levels, xs, stats, t, base, noff = enc.sink(len(c))
        ct = torch.from_numpy(c).to(device).long()
        n = len(c)
        codes[base : base + n] = (ct - noff).to(codes.dtype)
        levels[base : base + n] = torch.from_numpy(lv).to(device)
        xs[base : base + n] = torch.from_numpy(x).to(device)
        reg = ct[ct != 0]
        stats[2 * t] = max(int(stats[2 * t]), int((reg - radius).abs().max()) if reg.numel() else 0)
        stats[2 * t + 1] += int((ct == 0).sum())
    return enc.finish()


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("radius,budget,total", [(RADIUS, None, None), (1 << 16, 500, 900)])
def test_sink_matches_add(device, radius, budget, total):
    rng = np.random.default_rng(11)
    stages = [_stage(rng, n, clip=40 if i % 3 == 0 else None, radius=radius)
              for i, n in enumerate((300, 1, 650, 77, 512, 900, 33))]  # fmt: skip
    kw = dict(segment_points=budget, total_points=total)
    assert _sink_encode(stages, device, radius, **kw) == _encode(stages, device, radius, **kw)
    with pytest.raises(ValueError):
        gr.StageEncoder(device, radius).sink(0)
    with pytest.raises(ValueError):
        gr.StageEncoder(device, radius, n_max=0)


def _costs(c, lv, k, shift):
    """Exact float64 bits of a stage under every dictionary entry."""
    syms = np.where(c == 0, 0, c.astype(np.int64) - RADIUS + (1 << k))
    W = level_weights(k)
    L = np.clip(lv.astype(int) + shift, 0, 63)
    out = []
    for d, w in SHAPES:
        p = W[L, syms]
        if w:
            p = (1 - w) * p + w * W[np.minimum(L + d, 63), syms]
        out.append(-np.log2(np.maximum(p, 1.0 / (1 << rans.PRECISION))).sum())
    return np.array(out)


@pytest.mark.parametrize("device", DEVICES)
def test_segment_model_pick(device):
    """Every device picks ``choose_model``'s (entry, shift), which is the one
    the exact float64 cost says is best (up to the 2**-16-bit rounding of pair
    costs), also on stages whose levels are noise."""
    rng = np.random.default_rng(3)
    stages = []
    for b, off in ((0.5, 0), (3.0, -5), (20.0, 6)):
        c, _, x = _stage(rng, 20_000, scale=b, clip=500)
        stages.append((c, np.clip(rng.integers(5, 25, 20_000) + off, 0, 63).astype(np.uint8), x))
    stages.append(_stage(rng, 20_000, scale=6.0, clip=500))
    kexps, shapes, shifts = _parse_desc(_encode(stages, device))
    for (c, lv, _), k, pick, d in zip(stages, kexps, shapes, shifts):
        assert (pick, d) == choose_model(c.astype(np.uint32), lv, RADIUS, k)
        best = min(_costs(c, lv, k, s).min() for s in range(-SHIFT_RANGE, SHIFT_RANGE + 1))
        assert abs(d) <= SHIFT_RANGE and _costs(c, lv, k, d)[pick] <= best * (1 + 1e-5)


def _patched(blob, off, fmt, value):
    bad = bytearray(blob)
    struct.pack_into(fmt, bad, off, value)
    return bytes(bad)


@pytest.mark.parametrize("device", DEVICES)
def test_malformed_segment_blocks_rejected(device):
    """Corrupt words, truncation, a stage count other than the geometry's,
    and every header field of a later segment."""
    rng = np.random.default_rng(13)
    stages = [_stage(rng, 300, scale=30.0, clip=40) for _ in range(4)]
    blob = _encode(stages, device, n_max=32, segment_points=600)
    (_, _, _, _), (off, _T, n_out, _l) = _segments(blob)
    assert n_out > 0
    d0 = struct.unpack_from("<H", blob, off + 8)[0]
    flipped = bytearray(blob)
    flipped[-17] ^= 0x40  # a word inside the lcrans stream
    cases = [
        bytes(flipped),
        _patched(blob, 0, "<I", 3),  # more segments than the payload holds
        _patched(blob, 0, "<I", 1 << 30),
        _patched(blob, 0, "<I", 1),  # fewer segments than the geometry needs
        _patched(blob, off, "<I", 0),  # a segment without stages
        _patched(blob, off, "<I", 1 << 20),
        _patched(blob, off + 4, "<I", n_out + 1),  # outlier total mismatch
        _patched(blob, off + 4, "<I", 1 << 28),
        _patched(blob, off + 8, "<H", d0 & ~0xF),  # kexp 0
        _patched(blob, off + 8, "<H", (d0 & ~(0x1F << 4)) | (31 << 4)),  # shape
        blob[: off + 6],
        blob[:-4],
    ]
    for bad in cases:
        with pytest.raises(ValueError):
            _decode(bad, stages, device)
    for wrong in (stages[:3], stages + stages[:1]):  # stage count mismatch
        with pytest.raises(ValueError):
            _decode(blob, wrong, device)
    empty = _encode([], device)
    assert empty == struct.pack("<I", 0)
    assert gr.StageDecoder(empty, 0, device, RADIUS).finish() == len(empty)
    with pytest.raises(ValueError):
        gr.StageDecoder(empty, 0, device, RADIUS).decode(
            torch.zeros(3, dtype=torch.uint8, device=device)
        )


def test_corrupt_outlier_count_is_a_value_error():
    """More outlier codes than the segment stores outliers: a ValueError on
    the host before any dequantization; the device dequantization (whose
    check is deferred) clamps and flags it instead of raising from
    ``masked_scatter``."""
    from latec.gnn.stages import _dequantize_t

    rng = np.random.default_rng(0)
    n = 200
    c = (RADIUS + np.round(rng.laplace(0, 2, n))).astype(np.int32)
    c[::10] = 0
    lv = np.full(n, 20, np.uint8)
    x = rng.standard_normal(n).astype(np.float32)
    bad = bytearray(_encode([(c, lv, x)], "cpu"))
    bad[100] = 4  # decodes 128 outlier codes against 20 stored outliers
    with pytest.raises(ValueError):
        gr.StageDecoder(bytes(bad), 0, "cpu", RADIUS, coder_device="cpu").decode(
            torch.from_numpy(lv)
        )
    err = torch.zeros(1, dtype=torch.int32)
    codes = torch.from_numpy(c.copy())
    codes[:128] = 0
    outl = torch.from_numpy(x[c == 0])
    _dequantize_t(torch.zeros(n), codes, outl, 1e-3, RADIUS, err)
    assert int(err) == 1
    err.zero_()
    good = _dequantize_t(torch.zeros(n), torch.from_numpy(c), outl, 1e-3, RADIUS, err)
    assert int(err) == 0
    np.testing.assert_array_equal(good.numpy()[c == 0], x[c == 0])


@pytest.mark.parametrize("device", DEVICES)
def test_coding_error_surfaces(device):
    """A failure while coding a segment (in the background on CUDA) is raised
    by the encoder, not lost."""
    enc = gr.StageEncoder(device, 1 << 16, segment_points=10)
    big = torch.full((10,), (1 << 16) + 40000, dtype=torch.int32, device=device)
    lv = torch.zeros(10, dtype=torch.uint8, device=device)
    with pytest.raises(ValueError, match="window"):
        enc.add(big, lv, torch.zeros(10, device=device))  # needs kexp 16
        enc.add(big, lv, torch.zeros(10, device=device))
        enc.finish()


@pytest.mark.parametrize("device", DEVICES)
def test_decoder_frees_each_segment_on_the_host_coder(device):
    """A segment's lcrans decoder is closed once its last stage is decoded
    (one segment resident at a time); with ``coder_device="cpu"`` segments
    decode on the host, onto the decoder's device."""
    rng = np.random.default_rng(9)
    stages = [_stage(rng, n) for n in (60, 50, 70, 40)]
    blob = _encode(stages, device, segment_points=100)
    dec = gr.StageDecoder(blob, 0, device, RADIUS, coder_device="cpu")
    assert len(dec.segments) == 4
    assert not any(sg.dec.on_gpu for sg in dec.segments)
    for i, (c, lv, _x) in enumerate(stages):
        codes, _outl = dec.decode(torch.from_numpy(lv).to(device))
        assert codes.device.type == torch.device(device).type
        np.testing.assert_array_equal(codes.cpu().numpy(), c)
        assert [sg.dec is None for sg in dec.segments] == [k <= i for k in range(4)]
    assert dec.finish() == len(blob)


@pytest.mark.slow
def test_triton_backend_segment_stream_decodes_on_cpu(tmp_path):
    """A block whose lcrans streams come from lcrans' Triton backend (in the
    interpreter, in a subprocess) equals the CPU encoder's bytes: GPU-coded
    streams decode on a machine without a GPU."""
    import os
    import subprocess
    import sys
    import textwrap

    pytest.importorskip("triton")
    script = textwrap.dedent(
        """
        import numpy as np, torch, lcrans
        from latec.entropy import gpu_rans as gr

        class Triton(lcrans.Encoder):
            def __init__(self, **kw):
                super().__init__(**{**kw, "backend": "triton"})

        R, rng = 1 << 15, np.random.default_rng(0)
        enc = gr.StageEncoder("cpu", R, n_max=33, segment_points=100)
        gr.lcrans.Encoder = Triton
        for n, clip in ((5, 9), (40, 99), (1, 99), (70, 4)):
            q = np.rint(rng.laplace(0, 3.0, n)).astype(np.int64)
            c = np.where(np.abs(q) < clip, q + R, 0).astype(np.int32)
            lv = rng.integers(0, 64, n).astype(np.uint8)
            x = rng.standard_normal(n).astype(np.float32)
            enc.add(torch.from_numpy(c), torch.from_numpy(lv), torch.from_numpy(x))
            np.savez(f"stage{n}.npz", c=c, lv=lv, x=x)
        open("blob.bin", "wb").write(enc.finish())
        """
    )
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env = {**os.environ, "PYTHONPATH": repo, "TRITON_INTERPRET": "1"}
    subprocess.run([sys.executable, "-c", script], cwd=tmp_path, env=env, check=True, timeout=600)
    blob = (tmp_path / "blob.bin").read_bytes()
    stages = [tuple(np.load(tmp_path / f"stage{n}.npz")[k] for k in ("c", "lv", "x"))
              for n in (5, 40, 1, 70)]  # fmt: skip
    assert blob == _encode(stages, "cpu", n_max=33, segment_points=100)
    _check_roundtrip(blob, stages, "cpu")

