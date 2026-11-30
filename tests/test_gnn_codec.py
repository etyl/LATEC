"""The GNN tensor codec (``latec.GNNCodec``) end to end.

The error bound holds strictly on the decoded output for every rank, dtype
and option; the decoder replays the encoder's reconstruction bit for bit on
its forward path (fused Triton, eager CUDA, CPU), wherever the segment rANS
coder runs (host or GPU); malformed streams raise ``ValueError``. The bound is
the quantizer's guarantee, not the predictor's, so random tiny checkpoints
suffice (d = 16 runs the fused path on CUDA, d = 8 always the eager one).
"""

import struct

import numpy as np
import pytest
import torch

import latec.gnn.codec as gc
from latec import GNNCodec
from latec.entropy import gpu_rans as gr
from latec.gnn import schedule as gsched
from latec.gnn import stream as gstream
from latec.gnn.gate import _gate_choose, _laplace_bits_t, gate_select_t, stage_interps
from latec.gnn.schedule import (
    ChunkGeom,
    auto_chunk_edges,
    auto_coarse_factor,
    auto_levels,
    chunk_edges,
    per_step_eb_ratio,
)
from latec.gnn.stages import _split_rows, _stage_values, _write_stage
from latec.gnn.stream import pack_gates, read_stream, unpack_gates, write_stream
from latec.levels import iter_stage_plan
from tests.helpers import capture_recons, field, interp_axis_ref, maxerr, span

CUDA = torch.cuda.is_available()
DEVICES = ["cpu", pytest.param("cuda", marks=pytest.mark.cuda)]


def _bound_ok(y, x, eb):
    return maxerr(y, x) <= eb * (span(x) or 1.0)


def _smooth_and_rough(n):
    g = np.meshgrid(*[np.linspace(0, 1, n)] * 3, indexing="ij")
    smooth = np.sin(2 * np.pi * g[0]) * np.cos(np.pi * g[1]) + g[2]
    return smooth.astype(np.float32), np.random.RandomState(0).rand(n, n, n).astype(np.float32)


# --- options and schedule ---------------------------------------------------------


def test_rejects_bad_options_and_inputs(ckpt8, tmp_path):
    codec = GNNCodec(ckpt8, "cpu")
    for attr in ("error_bound", "levels", "chunk_size", "fp16", "gate", "eb_ratio"):
        assert not hasattr(codec, attr)  # knobs live on compress(), not the codec
    x = np.zeros((8, 8), np.float32)
    for kw, exc, match in [
        ({"levels": 0}, ValueError, "levels must be >= 1"),
        ({"levels": "deep"}, ValueError, "positive int or 'auto'"),
        ({"levels": 2.7}, TypeError, "positive int or 'auto'"),  # not truncated
        ({"fused": "yes"}, ValueError, "True, False or 'auto'"),
        ({"fused": 0}, ValueError, "fused must be"),  # not silently "auto"
        ({"radius": 0}, ValueError, "radius must be"),
        ({"radius": 1 << 31}, ValueError, "radius must be"),
        ({"zstd_level": 100}, ValueError, "zstd_level"),  # whether or not a frame is written
        ({"levels": 2, "chunk_size": 5}, ValueError, "multiples of the anchor stride 2\\*\\*levels = 4"),
        ({"chunk_size": 16.9}, TypeError, "chunk_size must be an int"),
        ({"error_bound": 0.0}, ValueError, "error_bound"),
        ({"error_bound": float("inf")}, ValueError, "error_bound"),
        ({"error_bound": float("nan")}, ValueError, "error_bound"),
        ({"eb_ratio": 1.2}, ValueError, "eb_ratio must be in"),  # would loosen the bound
        ({"eb_ratio": 0.0}, ValueError, "eb_ratio must be in"),
    ]:
        with pytest.raises(exc, match=match):
            codec.compress(x, **{"error_bound": 1e-2, **kw})
    with pytest.raises(ValueError, match="empty"):
        codec.compress(np.zeros((0, 3), np.float32))
    with pytest.raises(TypeError, match="dtype"):
        codec.compress(np.zeros((4, 4), np.complex64))
    for bad in (np.nan, np.inf, 1e39):  # 1e39 overflows float32
        y = np.zeros((8, 8), np.float64)
        y[3, 4] = bad
        with pytest.raises(ValueError, match="finite"):
            codec.compress(y, 1e-2)
    with pytest.raises(ValueError, match="float32 resolution"):  # finer than float32 can hold
        codec.compress((1e4 + field((16, 16, 16))).astype(np.float32), 1e-7)
    with pytest.raises(FileNotFoundError):
        GNNCodec(tmp_path / "missing.pt")
    with pytest.raises(FileNotFoundError):
        GNNCodec(tmp_path)  # a directory
    with pytest.raises(ValueError, match="invalid device"):
        GNNCodec(ckpt8, "gpu")
    junk = tmp_path / "junk.pt"
    junk.write_bytes(b"not a checkpoint")
    tensor = tmp_path / "tensor.pt"
    torch.save(torch.zeros(3), tensor)
    for path in (junk, tensor):
        with pytest.raises(ValueError, match="not a LATEC checkpoint"):
            GNNCodec(path, "cpu").compress(x, 1e-2)


def test_auto_levels_follow_the_rank():
    """Rank sets the depth (an edge-32 operating point at 4-D, 7 at 3-D, 8 at
    2-D, shallower above); small inputs cap it at anchor stride <= max / 2."""
    for shape, want in [
        ((64, 64, 64, 64), 5), ((128,) * 4, 5), ((4, 4, 4, 100000), 5),
        ((256, 256, 256), 7), ((2048, 2048), 8), ((512, 512), 8), ((256,) * 5, 4),
        ((64, 64), 5), ((32, 32), 4), ((16, 16, 16, 16), 3), ((4,), 1), ((1,), 1),
    ]:  # fmt: skip
        assert auto_levels(shape) == want, shape


def test_coarse_eb_factor():
    """The per-step ratio puts the coarsest level at eb * factor for any
    depth; the auto factor is SZ3's 0.5 where cubic interpolation predicts
    within eb (flat points left out), else the 0.9 default."""
    for coarse in (0.41, 0.9):
        for levels in (2, 5, 9):
            assert per_step_eb_ratio(coarse, levels) ** (levels - 1) == pytest.approx(coarse)
    assert per_step_eb_ratio(0.41, 1) == 1.0
    assert gsched._GNN_EB_COARSE_FACTOR == pytest.approx(0.9)
    smooth, rough = _smooth_and_rough(48)
    mostly_flat = np.zeros((48, 48, 48))
    mostly_flat[:, :, :8] = rough[:, :, :8]
    for x, eb, want in [
        (smooth, 1e-3, gsched._GNN_EB_COARSE_SMOOTH),
        (rough, 1e-3, gsched._GNN_EB_COARSE_FACTOR),
        (rough, 1.0, gsched._GNN_EB_COARSE_SMOOTH),  # loose enough: noise is "smooth"
        (np.zeros((4, 4, 4)), 1e-3, gsched._GNN_EB_COARSE_FACTOR),  # no 4-point stencil
        (mostly_flat, 1e-3, gsched._GNN_EB_COARSE_FACTOR),  # judged on the rough patch
    ]:
        assert auto_coarse_factor(x, float(np.ptp(x)) or 1.0, eb) == want


def test_auto_chunk_edges():
    """Near-isotropic chunks of stride multiples filling the 2**21-point
    budget: one chunk for small inputs, then one axis doubled at a time
    (ties to the shortest edge), sized in integers."""
    assert chunk_edges((16, 16), 4, None) == (16, 16)
    for shape, stride, want in [
        ((64, 64, 64, 64), 32, (64, 32, 32, 32)),
        ((256, 256, 256), 64, (128, 128, 128)),  # (2**21) ** (1/3) = 127.99...
        ((512, 256, 256), 128, (128, 128, 128)),
        ((32,) * 5, 16, (32, 16, 16, 16, 16)),
        ((48,) * 5, 16, (32, 16, 16, 16, 16)),
        ((32,) * 6, 8, (16, 16, 16, 8, 8, 8)),
        ((16,) * 8, 4, (8, 8, 8, 8, 8, 4, 4, 4)),
    ]:
        assert auto_chunk_edges(shape, stride) == want, shape
    big = chunk_edges((1 << 12, 1 << 12), 4, None)
    assert np.prod(big) <= 1 << 21 < np.prod([e + 4 for e in big])
    assert chunk_edges((1 << 20, 16), 4, None)[0] > big[0]  # a short axis leaves room
    rng = np.random.default_rng(0)
    budget = gsched._AUTO_CHUNK_THRESHOLD
    for _ in range(200):
        ndim, stride = int(rng.integers(2, 7)), 1 << int(rng.integers(1, 8))
        shape = tuple(int(v) for v in rng.integers(1, 40, ndim) * stride + rng.integers(0, stride, ndim))
        edges = auto_chunk_edges(shape, stride)
        assert all(e % stride == 0 and e >= stride for e in edges)
        ext = [min(e, n) for e, n in zip(edges, shape)]
        pts = int(np.prod(ext))
        assert pts <= budget or stride**ndim > budget
        for a, (n, e) in enumerate(zip(shape, edges)):
            count = -(-n // e)
            if count > 1:  # no further chunk-count step on a free axis still fits
                grown = -(-(-(-n // (count - 1))) // stride) * stride
                assert pts // ext[a] * min(grown, n) > budget


# --- round trips: the bound, every rank and dtype --------------------------------


def _source(shape, dtype, seed=0):
    if dtype == "int32-big":  # beyond 2**24: not float32-representable
        return (np.round(field(shape, seed) * 1e7) + 2.0e9).astype(np.int32)
    if dtype == "const":
        return np.full(shape, 3.25, np.float32)
    if dtype is bool:
        return field(shape, seed) > 0.3
    return field(shape, seed, dtype)


@pytest.mark.parametrize(
    "shape,dtype,eb",
    [
        ((), np.float32, 1e-3),  # 0-d: no range, eb is absolute
        ((41,), np.float32, 1e-3),
        ((24, 20, 16), np.float32, 1e-4),
        ((7, 5), np.float64, 1e-5),
        ((20, 18, 12), np.float16, 1e-3),
        ((24, 20), np.int16, 1e-3),
        ((16, 12, 8), np.uint8, 2e-2),
        ((20, 18, 12), "int32-big", 1e-6),
        ((16, 16, 8), bool, 1e-2),
        ((12, 10, 9), "const", 1e-3),
        ((6, 5, 4, 3, 4), np.float32, 1e-3),
        ((4, 3, 4, 3, 2, 3), np.float32, 1e-3),
    ],
)
def test_roundtrip_holds_the_bound(ckpt16, shape, dtype, eb):
    """Shape and dtype come back; the error is within ``eb * (max - min)``
    with no slack (integer, bool and float16 outputs are checked exactly in
    raw units; float ones quantize to a bound shrunk by the rounding)."""
    x = _source(shape, dtype)
    codec = GNNCodec(ckpt16)
    stream = codec.compress(x, eb, levels="auto" if len(shape) > 1 else 2)
    y = codec.uncompress(stream)
    assert tuple(y.shape) == x.shape and y.numpy().dtype == x.dtype
    assert _bound_ok(y, x, eb)
    if x.dtype == bool:
        np.testing.assert_array_equal(y.numpy(), x)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_float_bound_strict_far_from_zero(ckpt8, dtype):
    """Values far from 0 relative to their range leave one float32 step of
    the output worth ~7e-7 of the range: the shrunk quantization bound keeps
    the bound strict in original units, also from torch tensor input."""
    x = (5.0 + np.cumsum(np.random.RandomState(0).rand(24, 24, 24), axis=2) / 24).astype(dtype)
    codec = GNNCodec(ckpt8)
    for eb in (1e-4, 2e-6):
        stream = codec.compress(torch.from_numpy(x), eb, levels=2)
        meta = read_stream(stream)[0]
        assert meta["error_bound"] == eb and 0 < meta["quant_eb"] < eb
        y = codec.uncompress(stream)
        assert y.dtype == torch.from_numpy(x).dtype and _bound_ok(y, x, eb)


PATHS = {
    "fused": ("cuda", True, pytest.mark.triton),
    "eager-cuda": ("cuda", False, pytest.mark.cuda),
    "cpu": ("cpu", False, None),
}


@pytest.mark.parametrize("path,shape,dtype", [
    pytest.param(p, s, d, marks=[m] if (m := PATHS[p][2]) else [], id=f"{p}-{len(s)}d-{np.dtype(d).name}")
    for p, s, d in [
        ("fused", (20, 18, 12), np.float32), ("fused", (12, 12, 8, 8), np.float32),
        ("fused", (24, 20), np.int16), ("eager-cuda", (20, 18, 12), np.float32),
        ("cpu", (16, 12, 8), np.float32), ("cpu", (24, 20), np.int16),
    ]
])  # fmt: skip
def test_decoder_replays_the_encoder(ckpt16, monkeypatch, path, shape, dtype):
    """The decoder's reconstruction is the encoder's, bit for bit, on every
    forward path, across repeated decodes and codec instances; the stream
    records the path ("fwd", and "dev" for the eager one)."""
    device, fused, _ = PATHS[path]
    x = field(shape, dtype=dtype)
    seen = capture_recons(monkeypatch)
    codec = GNNCodec(ckpt16, device)
    stream = codec.compress(x, 1e-3, levels=2, chunk_size=8, fused=fused)
    meta = read_stream(stream)[0]
    assert meta["fwd"] == ("triton" if fused else "eager")
    assert meta.get("dev") == (None if fused else device)
    enc = seen[0].detach().cpu().clone()
    outs = [codec.uncompress(stream), codec.uncompress(stream),
            GNNCodec(ckpt16, device).uncompress(stream)]  # fmt: skip
    assert len(seen) == 4 and all(torch.equal(d.detach().cpu(), enc) for d in seen[1:])
    assert all(torch.equal(o, outs[0]) for o in outs[1:])
    assert _bound_ok(outs[0], x, 1e-3)


def test_forward_path_rules(ckpt16, ckpt8, monkeypatch):
    """CPU and unsupported configs stay eager under "auto" and refuse
    ``fused=True``; a stream decodes only on the path that wrote it: fused
    streams need Triton, eager CUDA ones refuse a CPU decode."""
    x = field((16, 16, 8))
    kw = dict(levels=2, chunk_size=8)
    assert read_stream(GNNCodec(ckpt16, "cpu").compress(x, 1e-2, **kw))[0]["fwd"] == "eager"
    with pytest.raises(RuntimeError, match="fused=True"):
        GNNCodec(ckpt16, "cpu").compress(x, 1e-2, fused=True, **kw)
    if not CUDA:
        return
    cuda = GNNCodec(ckpt16, "cuda")
    for codec, kw2 in ((cuda, {"fp16": False}), (GNNCodec(ckpt8, "cuda"), {})):
        assert read_stream(codec.compress(x, 1e-2, **kw, **kw2))[0]["fwd"] == "eager"
    eager = cuda.compress(x, 1e-3, fused=False, **kw)
    with pytest.raises(RuntimeError, match="device-specific"):
        GNNCodec(ckpt16, "cpu").uncompress(eager)
    from latec.kernels import triton_gnn

    if not triton_gnn.is_available("cuda"):
        return
    fused = cuda.compress(x, 1e-3, **kw)
    meta = read_stream(fused)[0]
    assert meta["fwd"] == "triton" and not {"m_tile", "dev"} & set(meta)
    monkeypatch.setattr(triton_gnn, "is_available", lambda device=None: False)
    with pytest.raises(RuntimeError, match="fused Triton"):
        GNNCodec(ckpt16, "cuda").uncompress(fused)
    GNNCodec(ckpt16, "cuda").uncompress(eager)  # eager streams need no Triton


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs two CUDA devices")
def test_codec_on_a_second_gpu(ckpt16):
    x = field((16, 16, 8))
    codec = GNNCodec(ckpt16, "cuda:1")
    with torch.cuda.device(0):
        assert _bound_ok(codec.uncompress(codec.compress(x, 1e-3, levels=2)), x, 1e-3)


# --- header: what decode replays ----------------------------------------------------


def test_header_drives_the_decoder(ckpt8, monkeypatch):
    """The stream records everything decode needs (and no redundant keys):
    the auto coarse factor, an explicit eb_ratio, fp16, the chunk
    edges, the eager query tile; a decoder at defaults replays them."""
    codec = GNNCodec(ckpt8, "cpu")
    smooth, rough = _smooth_and_rough(32)
    for x, coarse in ((smooth, 0.5), (rough, 0.9)):
        s = codec.compress(x, 1e-3, levels=2)
        assert read_stream(s)[0]["eb_ratio"] == pytest.approx(per_step_eb_ratio(coarse, 2))
        assert _bound_ok(codec.uncompress(s), x, 1e-3)
    s = codec.compress(smooth, 1e-3, levels=3, eb_ratio=0.9)
    assert read_stream(s)[0]["eb_ratio"] == pytest.approx(per_step_eb_ratio(0.9, 3))
    x = field((16, 16, 16))
    seen = capture_recons(monkeypatch)
    with monkeypatch.context() as m:
        m.setattr(gsched, "_AUTO_CHUNK_THRESHOLD", 128)
        m.setattr(gc, "M_TILE", 7)
        s = GNNCodec(ckpt8, "cpu").compress(x, 1e-2, levels=2, fp16=True)
    enc = seen[-1].detach().clone()
    decoded = GNNCodec(ckpt8, "cpu").uncompress(s)  # default M_TILE and budget
    assert torch.equal(seen[-1], enc) and _bound_ok(decoded, x, 1e-2)
    meta = read_stream(s)[0]
    assert (meta["chunks"], meta["fp16"], meta["m_tile"]) == ([8, 4, 4], True, 7)
    assert meta["shape"] == [16, 16, 16] and meta["dtype"] == x.dtype.str
    assert not {"codec", "coded_shape", "anchor_stride", "anchor_block", "max_radius",
                "agg_level", "entropy_coder", "chunk_batch", "compiled"} & set(meta)  # fmt: skip


# --- chunking ------------------------------------------------------------------------


@pytest.mark.parametrize("shape,chunk,gate", [
    ((12, 8), 4, False),  # ragged grid of 4 x 4 chunks
    ((24, 24), 8, True),  # a sharp front across chunk seams, gated
    ((16, 16, 16), (8, 4, 8), True),  # per-axis edges
    ((8, 8, 8, 8), 4, False),
    ((20, 24), None, True),  # one chunk covering the shape
])  # fmt: skip
def test_chunked_roundtrip(ckpt8, shape, chunk, gate):
    """Every off-grid cell is coded exactly once over the extended-block
    chunk grid (each chunk owns its internal high faces, the next inherits
    them as decoded low faces): the bound holds, the encoder is deterministic,
    the chunk edges are recorded."""
    coords = np.meshgrid(*[np.linspace(0, 1, n) for n in shape], indexing="ij")
    x = (np.tanh(20 * (coords[0] - 0.5)) + 0.05 * np.random.RandomState(0).randn(*shape))
    x = x.astype(np.float32)
    codec = GNNCodec(ckpt8, "cpu")
    kw = dict(levels=2, chunk_size=chunk, gate=gate, fp16=False)
    s = codec.compress(x, 1e-3, **kw)
    assert codec.compress(x, 1e-3, **kw) == s
    edges = read_stream(s)[0]["chunks"]
    assert edges == list(chunk_edges(shape, 4, chunk))
    assert _bound_ok(codec.uncompress(s), x, 1e-3)


def test_predictor_cache_per_float_path(ckpt8):
    codec = GNNCodec(ckpt8, "cpu")
    first = codec._chunked_predictor(2, fp16=False)
    assert codec._chunked_predictor(2, fp16=False) is first
    assert codec._chunked_predictor(2, fp16=True) is not first
    assert len(codec._chunked_predictors) == 1  # one geometry cache at a time


@pytest.mark.parametrize("cshape", [(4, 3), (1, 3), (8, 12), (3, 5, 2), (8, 4, 12, 8)])
def test_stage_layouts_address_the_schedule(cshape):
    """The strided class layouts select the schedule masks' points in their
    order: in the chunk grid, in the compact stage array, after the
    extended-block low-face split (``low`` faces inherited from the up/left
    neighbour), on remainder chunks shorter than the stride."""
    origin = cshape
    full_shape = tuple(2 * n for n in cshape)
    sls = tuple(slice(o, o + n) for o, n in zip(origin, cshape))
    plan = list(iter_stage_plan(cshape, 2, 4))
    for low in [(), (0,), tuple(range(len(cshape)))]:
        geom = ChunkGeom(cshape, sls, 2, 4, low)
        vals = torch.arange(np.prod(cshape), dtype=torch.float64).reshape(1, *cshape)
        recon = torch.zeros((1, *full_shape))
        expected = np.zeros((1, *full_shape), np.float32)
        for i, (mask, _, _) in enumerate(plan):
            pos = np.flatnonzero(mask)
            coords = np.unravel_index(pos, cshape)
            keep = np.ones(pos.shape, bool)
            for a in low:
                keep &= coords[a] != 0
            assert geom.full_counts[i] == pos.size and geom.counts[i] == int(keep.sum())
            if i == 0:
                continue
            got = _stage_values(vals, geom, i)[0].numpy()
            np.testing.assert_array_equal(got, pos[keep])
            full_rows = torch.arange(pos.size, dtype=torch.float32)[None]
            np.testing.assert_array_equal(_split_rows(geom, i, full_rows).numpy()[0], np.flatnonzero(keep))
            marks = torch.arange(1, int(keep.sum()) + 1, dtype=torch.float32)[None]
            _write_stage(recon, geom, i, marks)
            expected[(0,) + tuple(c[keep] + o for c, o in zip(coords, origin))] = marks[0].numpy()
        np.testing.assert_array_equal(recon.numpy(), expected)


# --- entropy coder ---------------------------------------------------------------------


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu_rans)])
def test_rans_runs_anywhere_with_the_same_stream(ckpt16, device, monkeypatch):
    """Where the rANS segments code (lcrans' GPU or host backend) never
    changes the stream, nor where they decode; a stream cut into many
    segments decodes the same field."""
    x = field((24, 20, 16))
    codec = GNNCodec(ckpt16, device)
    s = codec.compress(x, 1e-3)
    ref = codec.uncompress(s).numpy()
    assert _bound_ok(ref, x, 1e-3)
    seen = []
    real_init = gr.StageDecoder.__init__

    def spy(self, *a, **k):
        real_init(self, *a, **k)
        seen.append(len(self.segments))

    monkeypatch.setattr(gr.StageDecoder, "__init__", spy)
    monkeypatch.setattr(gr, "SEGMENT_POINTS", 300)
    many = codec.compress(x, 1e-3)
    np.testing.assert_array_equal(codec.uncompress(many).numpy(), ref)
    assert seen[-1] >= 5
    monkeypatch.setattr(gr, "is_available", lambda device=None: False)  # host only
    assert codec.compress(x, 1e-3) == many
    np.testing.assert_array_equal(codec.uncompress(many).numpy(), ref)


@pytest.mark.parametrize("device,radius", [
    ("cpu", 4), pytest.param("cuda", 4, marks=pytest.mark.cuda),
    pytest.param("cuda", 1 << 16, marks=pytest.mark.cuda)])  # fmt: skip
def test_outlier_heavy_and_wide_radius_streams(ckpt8, monkeypatch, device, radius):
    """A tiny radius makes most points outliers (the anchor stage's too);
    radius 2**16 stores int32 codes. The decoder lands on the encoder's
    reconstruction."""
    x = (field((20, 12, 16), seed=2) * 40).astype(np.int16 if radius == 4 else np.float32)
    codec = GNNCodec(ckpt8, device)
    kw = dict(levels=2, chunk_size=8, fp16=False, gate=False, radius=radius)
    seen = capture_recons(monkeypatch)
    s = codec.compress(x, 1e-3, **kw)
    enc = seen[-1].detach().cpu().clone()
    y = codec.uncompress(s)
    assert torch.equal(seen[-1].cpu(), enc) and _bound_ok(y, x, 1e-3)


# --- stream container and malformed streams -----------------------------------------


@pytest.fixture()
def raw_stream(ckpt8, monkeypatch):
    """A small CPU stream stored raw (no zstd frame) and its codec."""
    monkeypatch.setattr(gstream, "_ZSTD_MIN_GAIN", 2.0)
    codec = GNNCodec(ckpt8, "cpu")
    x = field((16, 12, 8))
    return codec, codec.compress(x, 1e-2, levels=2, chunk_size=8, fp16=False, gate=False)


def test_stream_is_read_in_place(raw_stream):
    """``prefix | JSON header | payload``, the payload raw and read as a
    zero-copy view; any bytes-like input at any address decodes the same."""
    codec, s = raw_stream
    magic, version, header_len = struct.unpack_from(gstream._PREFIX, s, 0)
    assert magic == gstream._MAGIC and version == gstream._VERSION
    meta, payload = read_stream(s)
    assert payload.obj is s and len(payload) == len(s) - gstream._PREFIX_SIZE - header_len
    ref = codec.uncompress(s).numpy()
    buf = bytearray(b"\0" * 3 + s + b"\0" * 5)
    for alt in (bytearray(s), memoryview(buf)[3 : 3 + len(s)], np.frombuffer(b"\0" + s, np.uint8)[1:]):
        np.testing.assert_array_equal(codec.uncompress(alt).numpy(), ref)
    parts = [b"ab", bytearray(b"cde"), memoryview(b"fgh")]
    assert bytes(read_stream(write_stream({"k": 1}, parts))[1]) == b"abcdefgh"


@pytest.mark.parametrize("min_gain", [2.0, -1.0], ids=["raw", "zstd"])
def test_malformed_streams_are_rejected(ckpt8, make_ckpt, monkeypatch, min_gain):
    """Truncation, corruption, a foreign checkpoint and gate words the encoder
    cannot emit are ValueErrors, whether or not the payload is framed."""
    monkeypatch.setattr(gstream, "_ZSTD_MIN_GAIN", min_gain)  # never / always framed
    codec = GNNCodec(ckpt8, "cpu")
    x = field((40, 36, 9))
    s = codec.compress(x, 1e-3, levels=2, chunk_size=16, fp16=False)
    _m, _v, header_len = struct.unpack_from(gstream._PREFIX, s, 0)
    start = gstream._PREFIX_SIZE + header_len
    meta, payload = read_stream(s)
    assert (b'"z":1' in s[:start]) == (min_gain < 0) and "gates" in meta
    bad = [
        s[:5],
        b"NOTLATEC" + s[8:],
        s[:8] + struct.pack("<I", gstream._VERSION - 1) + s[12:],
        s[:12] + struct.pack("<I", len(s)) + s[16:],  # header past the end
        s[: gstream._PREFIX_SIZE] + b"{" * header_len + s[start:],
        write_stream([], b""),  # header not an object
        s[:-7],
        s[:start],
        s + b"\0\0\0\0",
        s[:start] + b"\x28\xb5\x2f\xfd" + b"\xff" * 32,  # corrupt zstd frame
    ]
    no_vmin = {k: v for k, v in meta.items() if k != "vmin"}
    bad.append(write_stream(no_vmin, payload, 3))  # a header field lost
    bad.append(write_stream({**meta, "dtype": "<c8"}, payload, 3))  # non-numeric
    bad.append(write_stream({**meta, "gates": "AAAA"}, payload, 3))  # gates blob junk
    gates = unpack_gates(meta["gates"])
    for word in (0x0F0, 0x1F0, 0x125, 0x8125):  # kind 0 with a threshold, off-grid T / shift
        bad.append(write_stream({**meta, "gates": pack_gates([word] + gates[1:])}, payload, 3))
    bad.append(write_stream({**meta, "gates": pack_gates(gates[:-1])}, payload, 3))
    for stream in bad:
        with pytest.raises(ValueError):
            codec.uncompress(stream)
    with pytest.raises(ValueError):
        codec.uncompress(12345)
    with pytest.raises(ValueError, match="checkpoint hash"):
        GNNCodec(make_ckpt(8, seed=1), "cpu").uncompress(s)


def test_zstd_frame_only_where_it_pays(ckpt8):
    """rANS words are incompressible but raw float32 outliers are not: a
    radius-2 stream (nearly all outliers) keeps the outer zstd frame and
    round-trips; incompressible payloads stay raw; the scout samples full
    windows across short records."""
    codec = GNNCodec(ckpt8, "cpu")
    x = field((24, 20, 16))
    heavy = codec.compress(x, 1e-4, levels=2, chunk_size=8, fp16=False, gate=False, radius=2)
    _m, _v, header_len = struct.unpack_from(gstream._PREFIX, heavy, 0)
    start = gstream._PREFIX_SIZE + header_len
    assert heavy[start : start + 4] == b"\x28\xb5\x2f\xfd" and b'"z":1' in heavy[:start]
    meta, payload = read_stream(heavy)
    assert "z" not in meta and len(heavy) < 0.9 * (start + len(payload))
    assert _bound_ok(codec.uncompress(heavy), x, 1e-4)
    fast = codec.compress(  # zstd_level reaches the outer frame
        x, 1e-4, levels=2, chunk_size=8, fp16=False, gate=False, radius=2, zstd_level=1
    )
    assert fast != heavy and _bound_ok(codec.uncompress(fast), x, 1e-4)
    noise = np.random.default_rng(0).integers(0, 256, 3 << 20, dtype=np.uint8).tobytes()
    raw = write_stream({"k": 1}, [noise[: 1 << 20], noise[1 << 20 :]])
    assert read_stream(raw)[1].obj is raw
    smooth = np.repeat(np.arange(1 << 16, dtype=np.float32), 16).tobytes()
    framed = write_stream({"k": 1}, [smooth[:5], smooth[5:]])
    assert len(framed) < len(smooth) // 2 and bytes(read_stream(framed)[1]) == smooth
    parts = [bytes([i % 251]) * 100 for i in range(20_000)]
    scout = gstream._payload_scout(parts, 2_000_000)
    win, joined = gstream._ZSTD_SCOUT_BYTES, b"".join(parts)
    for j, pos in enumerate(np.linspace(0, 2_000_000 - win, gstream._ZSTD_SCOUT_WINDOWS)):
        assert scout[j * win : (j + 1) * win] == joined[int(pos) : int(pos) + win]


# --- the gate: rate-selected classical fallback ------------------------------------


def test_gate_header_and_off_gate(ckpt8):
    """A gated stream stores well-formed words, at least one of them firing,
    and differs from the gate=False stream; both hold the bound."""
    gx, gy = np.meshgrid(np.linspace(0, 4, 16), np.linspace(0, 4, 16), indexing="ij")
    f = (np.sin(gx) * np.cos(gy) + np.random.RandomState(7).rand(16, 16) * 0.01).astype(np.float32)
    codec = GNNCodec(ckpt8, "cpu")
    kw = dict(levels=2, chunk_size=4, fp16=False)
    on, off = codec.compress(f, 1e-6, gate=True, **kw), codec.compress(f, 1e-6, gate=False, **kw)
    packed = read_stream(on)[0]["gates"]
    assert any((g >> 4) & 15 for g in unpack_gates(packed)) and on != off
    for s in (on, off):
        assert _bound_ok(codec.uncompress(s), f, 1e-6)
    gates = [0, 0, 256, 1 << 10 | 3 << 8 | 13 << 4 | 6, 0, 4095, 0, 0, 0]
    assert unpack_gates(pack_gates(gates)) == gates


@pytest.mark.parametrize("winner", [1, 2, 3])
def test_gate_selector_picks_the_cheapest_candidate(winner):
    eb = 1e-3
    candidates = [torch.full((1, 32), 5 * eb) for _ in range(3)]
    candidates[winner - 1] = torch.zeros((1, 32))
    kind, _dir, threshold, _shift = gate_select_t(
        torch.zeros((1, 32)), torch.full((1, 32), 10 * eb), tuple(candidates),
        torch.full((32,), eb), eb)  # fmt: skip
    assert int(kind) == winner and int(threshold) > 0
    # high side: the model is wrong only where it is uncertain (large scale)
    n = 64
    scale = torch.cat([torch.full((n // 2,), eb), torch.full((n // 2,), eb * 4096)])
    model = torch.cat([torch.zeros(n // 2), torch.full((n // 2,), 50 * eb)])[None]
    cubic = torch.cat([torch.full((n // 2,), 50 * eb), torch.zeros(n // 2)])[None]
    others = torch.full((1, n), 50 * eb)
    kind, direction, threshold, _ = gate_select_t(torch.zeros((1, n)), model, (cubic, others, others), scale, eb)
    assert (int(kind), int(direction)) == (1, 1) and int(threshold) > 0
    # the rate proxy charges a raw float for an outlier
    bits = _laplace_bits_t(torch.tensor([2 * eb * 7, 2 * eb * 8]), torch.tensor([eb, eb]), eb, 8)
    assert float(bits[0]) <= 24.0 and float(bits[1]) == 56.0


def test_gate_choice_is_independent_of_point_order():
    """The per-bucket rate sums are fixed-point integers, so the decision
    cannot depend on the reduction order; a NaN rate keeps the gate off."""
    g = torch.Generator().manual_seed(4)
    eb, n = 1e-3, 4000
    b = eb * torch.exp2(torch.rand(n, generator=g) * 16 - 2)
    base = torch.rand(n, generator=g, dtype=torch.float64) * 20
    W = torch.stack([base] + [base - (b.double() > eb * 2 ** (4 + c)) * (1e-9 * (sh + 1) + 0.5 * c)
                              for c in range(3) for sh in range(4)])  # fmt: skip
    want = [int(t) for t in _gate_choose(W, b, eb, 3)]
    assert want[0] != 0
    for seed in range(5):
        perm = torch.randperm(n, generator=torch.Generator().manual_seed(seed))
        assert [int(t) for t in _gate_choose(W[:, perm], b[perm], eb, 3)] == want
    W[3, 17] = float("nan")
    assert [int(t) for t in _gate_choose(W, b, eb, 3)] == [0, 0, 0, 0]


@pytest.mark.parametrize("shape", [(9, 7), (17, 9, 11), (8, 6, 6, 8), (2, 1, 3, 5), (6,)])
def test_gate_candidates_match_sz3_interpolation(shape):
    """The gate's device interpolation candidates agree with the numpy SZ3
    interpolation oracle (``helpers.interp_axis_ref``) on every sub-stage,
    odd extents (a line's last point lacks its +s neighbour: the peeled end
    slabs) included. A divergence would silently cost rate, not break a round
    trip."""
    rng = np.random.RandomState(5)
    W = torch.from_numpy(rng.rand(1, *shape).astype(np.float32))
    flat_w = W.numpy().reshape(-1)
    levels, stride = (1, 2) if len(shape) == 1 else (2, 4)
    geom = ChunkGeom(shape, tuple(slice(0, n) for n in shape), levels, stride, ())

    def oracle(mask, s, axes, order, center):
        flat = np.flatnonzero(mask)
        coords = np.unravel_index(flat, shape)
        preds = {a: interp_axis_ref(flat_w, flat, coords, shape, a, s, order) for a in axes}
        odd = {a: (coords[a] & s) != 0 for a in axes}
        if center == 0 or len(axes) == 1:
            return (sum(preds[a] * odd[a] for a in axes) / sum(odd[a] for a in axes))[None]
        out = None
        for a in reversed(axes) if center == 1 else axes:  # first- / last-wins
            out = preds[a] if out is None else np.where(odd[a], preds[a], out)
        return out[None]

    for i, (mask, s, axes) in enumerate(iter_stage_plan(shape, levels, stride)):
        if i == 0 or not mask.any():
            continue
        ips = stage_interps(W, geom, i, (1, 2, 3))
        for kind, order, center in ((1, "cubic", geom.center), (2, "linear", 1), (3, "linear", 2)):
            np.testing.assert_allclose(ips[kind].numpy(), oracle(mask, s, axes, order, center).astype(np.float32),
                                       rtol=0, atol=1e-6)  # fmt: skip
            assert list(stage_interps(W, geom, i, (kind,))) == [kind]
