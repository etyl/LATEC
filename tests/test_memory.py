"""Bounded memory: the entropy coder's transients, the codec's per-call state
and the rANS model cache. Device numbers are allocator deltas after a warm-up
call; bounds sit ~10-20% above the values measured on an RTX 5070.
"""

import gc

import numpy as np
import pytest
import torch

import latec.gnn.geometry as ggeom
import latec.gnn.predictor as gp
from latec import GNNCodec
from latec.entropy import gpu_rans as gr
from latec.entropy import rans
from latec.gnn.predictor import ChunkedGNNPredictor
from tests.helpers import clear_model_cache, field, maxerr

RADIUS = 1 << 15
MiB = 1 << 20


def _stage(rng, n, b=3.0):
    """Laplace codes of scale ``b`` bins (a few outliers), scale levels
    around the middle of the grid, float32 values."""
    q = np.rint(rng.laplace(0, b, n)).astype(np.int64)
    q[::4099] = RADIUS
    codes = np.where(np.abs(q) < 30000, q + RADIUS, 0).astype(np.int32)
    levels = np.clip(rng.normal(30, 3, n), 0, 63).astype(np.uint8)
    return codes, levels, rng.standard_normal(n).astype(np.float32)


def _dev_bytes(stat="current"):
    """Device bytes the caller asked for (not the rounded blocks it got)."""
    return torch.cuda.memory_stats()[f"requested_bytes.all.{stat}"]


def _peak(fn):
    """``(fn(), peak device bytes over the allocated bytes at the call)``."""
    gc.collect()
    torch.cuda.synchronize()
    base = _dev_bytes()
    torch.cuda.reset_peak_memory_stats()
    out = fn()
    torch.cuda.synchronize()
    return out, _dev_bytes("peak") - base


@pytest.fixture()
def build_spy(monkeypatch):
    """Counts the lcrans models built (``from_pmf``) from now on."""
    import lcrans

    built = []
    orig = lcrans.Model.from_pmf.__func__

    def spy(cls, *a, **k):
        m = orig(cls, *a, **k)
        built.append(rans._nbytes(m))
        return m

    def start():
        monkeypatch.setattr(lcrans.Model, "from_pmf", classmethod(spy))
        return built

    return start


def _route(monkeypatch, coder):
    """Pin where rANS segments code: ``"host"`` (GPU coder unavailable) or
    ``"gpu"`` (lcrans' ``"auto"`` always on Triton); ``None`` leaves it."""
    import lcrans.coder

    if coder == "host":
        monkeypatch.setattr(gr, "is_available", lambda device=None: False)
    elif coder == "gpu":
        monkeypatch.setattr(lcrans.coder, "on_host", lambda *a, **k: False)


# --- segment coder (device) ------------------------------------------------------------

STAGE = 1 << 16


def _device_stages(n_stages, b=3.0, seed=0):
    rng = np.random.default_rng(seed)
    return [tuple(torch.from_numpy(a).cuda() for a in _stage(rng, STAGE, b))
            for _ in range(n_stages)]  # fmt: skip


def _encode(stages, overlap=True, **kw):
    enc = gr.StageEncoder("cuda", RADIUS, **kw)
    enc.overlap = overlap
    for s in stages:
        enc.add(*s)
    return enc.finish()


@pytest.mark.gpu_rans
@pytest.mark.parametrize("b,coder", [(3.0, "gpu"), (40.0, "gpu"), (40.0, "host")])
def test_segment_coding_peak_per_point(monkeypatch, b, coder):
    """Filling a segment holds ~7 B/pt (int16 code, uint8 level, float32
    value). Coding it peaks in the model choice, on the segment's device
    whichever coder follows: its (level, symbol) keys and their sort, 36.0 /
    38.2 B/pt (b = 3 / 40) with the segment held. That is above lcrans' GPU
    transient (22.6 / 24.2 B/pt: int32 symbols and rows, int64 slots, lane
    words); on the host lcrans' transient is host memory. All released
    afterwards."""
    _route(monkeypatch, coder)
    stages = _device_stages(32, b)
    n = STAGE * len(stages)
    kw = dict(segment_points=n, total_points=n, overlap=False)
    ref = _encode(stages, **kw)  # warm-up
    gc.collect()
    torch.cuda.synchronize()
    base = _dev_bytes()
    torch.cuda.reset_peak_memory_stats()
    enc = gr.StageEncoder("cuda", RADIUS, segment_points=n, total_points=n)
    enc.overlap = False
    for s in stages:
        enc.add(*s)
    torch.cuda.synchronize()
    held = _dev_bytes() - base
    blob = enc.finish()
    torch.cuda.synchronize()
    peak = _dev_bytes("peak") - base
    del enc
    gc.collect()
    assert blob == ref
    assert held <= 7 * n + (64 << 10), held / n
    assert peak <= 40 * n + MiB, peak / n
    assert _dev_bytes() - base < (64 << 10)


@pytest.mark.gpu_rans
def test_segment_coder_peak_independent_of_segment_count():
    """With background coding the encoder holds one filling and one coding
    segment: twice the segments, the same peak (43.0 B per segment point:
    one segment filling while the other's model choice runs)."""
    stages = _device_stages(16)
    kw = dict(segment_points=4 * STAGE, overlap=True)
    _encode(stages, **kw)
    _, p8 = _peak(lambda: _encode(stages[:8], **kw))
    _, p16 = _peak(lambda: _encode(stages, **kw))
    assert p16 <= p8 + MiB, (p8, p16)
    assert p16 <= 45 * 4 * STAGE + MiB, p16 / (4 * STAGE)


@pytest.mark.gpu_rans
def test_stage_decoder_holds_one_segment():
    """Decode holds one segment's stream plus one stage's transient (its
    int32 rows and symbols, which become the codes in place: 8.05 B/pt),
    frees each segment after its last stage and keeps nothing after
    ``finish``: twice the segments, the same peak; repeated runs allocate
    nothing that survives them."""
    stages = _device_stages(16, b=40.0)
    kw = dict(segment_points=2 * STAGE, overlap=False)
    blob8, blob16 = _encode(stages[:8], **kw), _encode(stages, **kw)

    def decode(blob, sts):
        dec = gr.StageDecoder(blob, 0, "cuda", RADIUS, coder_device="cuda")
        for codes, levels, _x in sts:
            got, _o = dec.decode(levels)
            assert torch.equal(got, codes)
            del got, _o
        assert dec.finish() == len(blob)

    decode(blob8, stages[:8])
    decode(blob16, stages)
    base = _dev_bytes()
    _, p8 = _peak(lambda: decode(blob8, stages[:8]))
    _, p16 = _peak(lambda: decode(blob16, stages))
    gc.collect()
    assert p16 <= p8 + (64 << 10), (p8, p16)
    assert p16 <= len(blob16) // 8 + 4096 + 9 * STAGE + (64 << 10), p16 / STAGE
    assert _dev_bytes() - base < (64 << 10)
    after = []
    for _ in range(3):
        decode(_encode(stages[:8], segment_points=2 * STAGE), stages[:8])
        gc.collect()
        torch.cuda.synchronize()
        after.append(torch.cuda.memory_allocated())
    assert after[1] == after[2], after


# --- the codec: nothing per call survives -----------------------------------------------


@pytest.mark.parametrize("coder", [pytest.param("host", marks=pytest.mark.cuda),
                                   pytest.param("gpu", marks=pytest.mark.gpu_rans)])  # fmt: skip
def test_repeated_roundtrips_hold_no_memory(ckpt8, monkeypatch, coder):
    """Wherever the rANS coder runs, a call keeps no device memory, and
    the pinned staging stops growing once warm."""
    _route(monkeypatch, coder)
    codec = GNNCodec(ckpt8, "cuda")
    x = field((32, 32, 32))
    kw = dict(levels=2, fp16=False, gate=False)
    dev, pinned = [], []
    for _ in range(4):
        y = codec.uncompress(codec.compress(x, 1e-3, **kw))
        del y
        gc.collect()
        torch.cuda.synchronize()
        dev.append(torch.cuda.memory_allocated())
        pinned.append(int(torch.cuda.host_memory_stats().get("allocated_bytes.current", 0)))
    assert dev[1] == dev[2] == dev[3], dev
    # the host allocator may add a tiny block for a stage still in flight
    assert pinned[3] <= pinned[1] + (64 << 10), pinned


def test_codec_keeps_no_geometry_after_a_call(ckpt8, monkeypatch):
    """Chunk geometry and compact frames live for one tensor: nothing per
    point survives a compress or a decompress, each chunk shape's geometry is
    built once and dropped after its last chunk, and a decode rebuilds its
    own frames rather than hitting the encoder's."""
    codec = GNNCodec(ckpt8, "cpu")
    x = field((24, 20))
    stream = codec.compress(x, 0.02, levels=2, chunk_size=4, fp16=False, gate=False)
    pred = next(iter(codec._chunked_predictors.values()))
    assert pred.n_chunks > 1 and not pred._geom_cache and not pred._geom_last_use
    assert pred._E is None and pred._geoms is None
    frames, shapes = [], []
    orig_frame, orig_geoms = ggeom.CompactFrame.__init__, ggeom._ChunkGeoms.__init__
    monkeypatch.setattr(ggeom.CompactFrame, "__init__",
                        lambda self, *a, **k: frames.append(1) or orig_frame(self, *a, **k))  # fmt: skip
    monkeypatch.setattr(ggeom._ChunkGeoms, "__init__", lambda self, cshape, *a, **k: shapes.append(
        tuple(cshape)) or orig_geoms(self, cshape, *a, **k))  # fmt: skip
    assert maxerr(codec.uncompress(stream), x) <= 0.02 * float(x.max() - x.min())
    assert len(frames) == pred.n_chunks and not pred._geom_cache
    assert pred._E is None and pred._geoms is None
    real = set(map(tuple, pred.chunk_shapes()))
    assert len(real) == 4 and sorted(s for s in shapes if s in real) == sorted(real)
    # released right after the last chunk of each shape
    shapes.clear()
    pred.begin(x.shape, (4, 4))
    last = dict(pred._geom_last_use)
    recon = torch.zeros(1, *x.shape)
    for ci in range(pred.n_chunks):
        pred.start_chunk(ci, recon)
        for s in pred._cg.chain[1:]:
            pred.predict_stage(s, recon, 0.01)
        pred.finish_chunk()
        assert set(pred._geom_cache) == {k for k, c in last.items() if c > ci}
    assert sorted(s for s in shapes if s in real) == sorted(real)


def test_working_budget_estimates(ckpt8, monkeypatch):
    """The field-size estimate warns rather than aborting; the CUDA budget
    counts the allocator's reusable cache (80% margin)."""
    pred = ChunkedGNNPredictor(ckpt8, levels=2)
    pred.shape, pred.edges, pred.d = (8, 8), (8, 8), 1 << 30
    with pytest.warns(RuntimeWarning, match="estimate is advisory"):
        pred._check_field_budget(ndim=2)

    class FakeCuda:
        mem_get_info = staticmethod(lambda device: (2_000, 10_000))
        memory_reserved = staticmethod(lambda device: 5_000)
        memory_allocated = staticmethod(lambda device: 1_000)

    monkeypatch.setattr(gp, "torch", type("T", (), {"cuda": FakeCuda()})())
    assert gp._cuda_working_budget("cuda") == 4_800  # (2000 free + 4000 cached) * 0.8


# --- the rANS model cache across codec calls --------------------------------------------


@pytest.mark.parametrize("device,coder", [
    ("cpu", None), pytest.param("cuda", "host", marks=pytest.mark.cuda),
    pytest.param("cuda", "gpu", marks=pytest.mark.gpu_rans)])  # fmt: skip
def test_warm_roundtrip_builds_no_models(ckpt8, monkeypatch, build_spy, device, coder):
    """A warm round trip of the same field finds every stage model in the
    cache (a 64-level model at kexp 15 is ~35 MB to rebuild); this catches a
    cache that stops caching (a budget below one model, a key that changes
    from call to call)."""
    _route(monkeypatch, coder)
    codec = GNNCodec(ckpt8, device)
    x = field((32, 32, 32))
    kw = dict(levels=2, fp16=False, gate=False)
    codec.uncompress(codec.compress(x, 1e-5, **kw))
    built = build_spy()
    codec.uncompress(codec.compress(x, 1e-5, **kw))
    assert not built, len(built)


@pytest.mark.gpu_rans
def test_models_a_call_holds_outlive_a_small_budget(monkeypatch, build_spy):
    """The decoder holds every model of its stream; the cache neither
    evicts nor counts a model in use, so a call whose models outgrow the
    budget builds each once (an LRU that evicted them rebuilt a model per
    stage). Once released, ``trim_model_cache`` drops them to the budget."""
    rng = np.random.default_rng(0)
    stages = [tuple(torch.from_numpy(a).cuda() for a in _stage(rng, 1 << 12, b))
              for b in (3.0, 40.0, 400.0, 3000.0)]  # four windows, two segments  # fmt: skip
    monkeypatch.setattr(rans, "_MODEL_BUDGET_BYTES", 1)
    blob = _encode(stages, segment_points=2 << 12)
    gr.StageDecoder(blob, 0, "cuda", RADIUS)  # warm-up: the availability probe
    clear_model_cache()
    built = build_spy()
    dec = gr.StageDecoder(blob, 0, "cuda", RADIUS)
    used = set(rans._models)
    assert len(used) >= 4 and len(built) == len(used)
    rans.stage_model(1, 0)  # an insertion over the budget
    assert used <= set(rans._models) and rans.stage_model(1, 1) is not None
    assert len(built) == len(used) + 2  # nothing in use evicted or rebuilt
    for codes, levels, _x in stages:
        assert torch.equal(dec.decode(levels)[0], codes)
    assert dec.finish() == len(blob)
    del dec
    rans.trim_model_cache()
    assert not used & set(rans._models) and rans._model_bytes == 0


@pytest.mark.slow
@pytest.mark.parametrize("device,coder", [
    ("cpu", None), pytest.param("cuda", "host", marks=pytest.mark.cuda),
    pytest.param("cuda", "gpu", marks=pytest.mark.gpu_rans)])  # fmt: skip
def test_codec_calls_bound_the_models_they_keep(ckpt8, monkeypatch, build_spy, device, coder):
    """Between codec calls the cache keeps at most 7/8 of
    ``_MODEL_BUDGET_BYTES`` of host tables and ``_DEVICE_BUDGET_BYTES`` of
    device tables, whatever the calls before: two fields, two bounds, whose
    models outgrow both budgets."""
    import lcrans

    gpu = coder == "gpu"
    host_budget, dev_budget = (4 * MiB, 2 * MiB) if gpu else (MiB // 4, 0)
    monkeypatch.setattr(rans, "_MODEL_BUDGET_BYTES", host_budget)
    monkeypatch.setattr(rans, "_DEVICE_BUDGET_BYTES", dev_budget)
    clear_model_cache()
    built = build_spy()
    uploaded = []
    orig_dev = lcrans.Model.device_tables

    def dev_spy(m, *a, **k):
        n = rans._dev_nbytes(m)
        t = orig_dev(m, *a, **k)
        uploaded.append(rans._dev_nbytes(m) - n)
        return t

    _route(monkeypatch, coder)
    if device == "cuda":
        gr.is_available(device)  # the availability probe's own uploads
    monkeypatch.setattr(lcrans.Model, "device_tables", dev_spy)
    codec = GNNCodec(ckpt8, device)
    kw = dict(levels=2, fp16=False, gate=False)

    def kept():
        gc.collect()
        ms = list(rans._models.values())
        assert sum(rans._nbytes(m) for m in ms) == rans._model_bytes
        return rans._model_bytes, sum(rans._dev_nbytes(m) for m in ms)

    seen = []
    for shape in ((32, 32, 32), (24, 40, 40)):
        x = field(shape)
        for eb in (1e-4, 1e-3):
            s = codec.compress(x, eb, **kw)
            seen.append(kept())
            codec.uncompress(s)
            seen.append(kept())
    assert sum(built) > host_budget  # the bounds are exercised
    assert (sum(uploaded) > dev_budget) if gpu else not sum(uploaded)
    assert max(h for h, _ in seen) <= host_budget - (host_budget >> 3), seen
    assert max(d for _, d in seen) <= dev_budget, seen
    clear_model_cache()


@pytest.mark.slow
@pytest.mark.gpu_rans
def test_gpu_coder_device_peak_close_to_host_coder(real_ckpt, monkeypatch):
    """With the real checkpoint the GNN's working set dominates: lcrans on
    the GPU adds at most a few B/pt to the compress peak of a host-coded
    encode, for the same stream."""
    x = field((96, 96, 96))
    peaks, streams = {}, {}
    for coder in ("host", "gpu"):
        with monkeypatch.context() as m:
            _route(m, coder)
            codec = GNNCodec(real_ckpt, "cuda")
            codec.uncompress(codec.compress(x, 1e-3))  # warm-up
            streams[coder], peaks[coder] = _peak(lambda: codec.compress(x, 1e-3))
    assert streams["host"] == streams["gpu"]
    y = codec.uncompress(streams["gpu"])
    assert maxerr(y, x) <= 1e-3 * float(x.max() - x.min())
    assert peaks["gpu"] <= peaks["host"] + 8 * x.size + MiB, peaks
