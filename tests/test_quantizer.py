"""Error-bounded quantization: the numpy quantizer, its device twin in the GNN
stage tail, the decode output conversion and the scale-level quantizers.

Every device path must reproduce the host arithmetic bit for bit: the encoder
and the decoder (possibly on another device) replay it.
"""

import numpy as np
import pytest
import torch

from latec.entropy.rans import SCALE_HI_MULT, SCALE_LO_DIV, scale_to_level
from latec.gnn.gate import _gate_quantized_scales, _gate_scale_thresholds
from latec.gnn.stages import (
    _quantize_t,
    _scale_level_thresholds,
    _scale_to_level_t,
    output_from_device,
    output_kind,
)
from latec.quantizer import cast_output, dequantize, quantize

DEVICES = ["cpu", pytest.param("cuda", marks=pytest.mark.cuda)]


def _roundtrip(x, pred, eb, **kw):
    codes, outliers = quantize(x, pred, eb, **kw)
    kw.pop("round_output", None)
    return codes, outliers, dequantize(pred, codes, outliers, eb, **kw)


@pytest.mark.parametrize("scale,eb", [(1.0, 0.01), (1e6, 1e-3), (1e-3, 1e-7)])
def test_bound_holds_random(scale, eb):
    rng = np.random.RandomState(42)
    x = (rng.randn(10000) * scale).astype(np.float32)
    pred = x + (rng.randn(10000) * eb * 10).astype(np.float32)
    codes, outliers, rec = _roundtrip(x, pred, eb)
    assert np.abs(x - rec).max() <= eb
    # the decoder's reconstruction is a pure function of the stream
    again = dequantize(pred.copy(), codes.copy(), outliers.copy(), eb)
    assert np.array_equal(rec.view(np.uint32), again.view(np.uint32))


@pytest.mark.parametrize(
    "x,pred,eb",
    [
        # residuals at odd multiples of eb: rounding ties
        ((np.arange(-4, 5) * 2 + 1) * 0.1, np.zeros(9), 0.1),
        # |pred| >> eb: pred + 2 eb q loses the correction in float32 -> outlier
        (1e7 + np.linspace(0, 1, 100), np.full(100, 1e7), 1e-3),
        # residual far beyond the radius -> outlier
        (np.array([0.0, 1e6]), np.zeros(2), 0.5),
    ],
)
def test_bound_at_edges(x, pred, eb):
    x, pred = np.float32(x), np.float32(pred)
    codes, outliers, rec = _roundtrip(x, pred, eb)
    assert np.abs(x - rec).max() <= eb
    assert len(outliers) == int((codes == 0).sum())


def test_invalid_arguments():
    z = np.zeros(1, np.float32)
    with pytest.raises(ValueError):
        quantize(z, z, 0.0)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("kind", [None, "int", "f16"])
def test_device_quantize_matches_host(device, kind):
    """``stages._quantize_t`` gives the numpy quantizer's codes, outliers and
    reconstruction exactly, also with the exact raw-unit output check
    (integer / float16 sources, ``round_output=(span, offset, kind)``)."""
    rng = np.random.RandomState(7)
    n = 100_000
    if kind is None:
        x = rng.uniform(-4, 4, n).astype(np.float32)
        x[:3] = (100.0, -100.0, np.nextafter(np.float32(1), np.float32(2)))
        pred = rng.uniform(-4, 4, n).astype(np.float32)
        eb, radius, ro, raw = 0.013, 17, None, None
    else:
        if kind == "int":
            src = rng.randint(2_000_000_000 - 4_000_000, 2_000_000_000, n).astype(np.int64)
        else:
            src = (rng.randn(n) * 3).astype(np.float16).astype(np.float64)
        offset = float(np.float32(src.min()))
        span = float(np.float32(src.max())) - offset
        raw = src.astype(np.float64) - offset
        x = (raw / span).astype(np.float32)
        eb, radius, ro = 3e-4, 1 << 15, (span, offset, kind)
        pred = (x + rng.randn(n).astype(np.float32) * np.float32(eb * 3)).astype(np.float32)
    hc, ho = quantize(x, pred, eb, radius, round_output=ro, x_raw=raw)
    t = (lambda a: None if a is None else torch.from_numpy(a).to(device))
    dc, drec, dx = _quantize_t(t(x), t(pred), eb, radius, ro, t(raw))
    np.testing.assert_array_equal(dc.cpu().numpy().astype(np.uint32), hc)
    np.testing.assert_array_equal(dx[dc == 0].cpu().numpy(), ho)
    rec = dequantize(pred, hc, ho, eb, radius)
    np.testing.assert_array_equal(drec.cpu().numpy(), rec)
    if kind is not None:  # the decoder's cast honours the bound in raw units
        out = cast_output(rec[hc != 0], ro[0], ro[1], kind)
        assert np.abs(out - src[hc != 0]).max() <= eb * ro[0]


def _host_output(values, vmin, vmax, dtype):
    """Numpy twin of ``stages.output_from_device``: a float64 denormalize,
    then one rounding to ``dtype`` (``cast_output``, clipped to the dtype, for
    integer, bool and float16 outputs)."""
    kind = output_kind(dtype)
    span = vmax - vmin
    if kind is None:
        return (values.astype(np.float64) * span + vmin).astype(dtype)
    v = cast_output(values, span, vmin, kind)
    if dtype.kind == "b":
        v = np.clip(v, 0, 1)
    elif kind == "int":
        v = np.clip(v, np.iinfo(dtype).min, np.iinfo(dtype).max)
    return v.astype(dtype)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    "dtype", [np.float32, np.float64, np.float16, np.int16, np.uint8, np.int32, bool]
)
def test_output_conversion_matches_host_arithmetic(device, dtype):
    """Integer outputs land on half-integer ties of the raw values, where a
    float32 denormalize would round differently from the float64 one the
    encoder's exact check used."""
    rng = np.random.default_rng(1)
    dtype = np.dtype(dtype)
    vmin, vmax = {"u": (0.0, 255.0), "b": (0.0, 1.0)}.get(dtype.kind, (-977.0, 979.0))
    n = 50_000
    if dtype.kind in "iub":
        span = vmax - vmin
        v = ((rng.integers(0, int(span), n) + 0.5) / span).astype(np.float32)
        v = np.nextafter(v, rng.choice([-1, 1], n).astype(np.float32))
    else:
        v = rng.random(n, dtype=np.float32)
    v[:3] = (0.0, 1.0, 0.5)
    ref = _host_output(v.copy(), vmin, vmax, dtype)
    out = output_from_device(torch.from_numpy(v).to(device), vmin, vmax, dtype, block=4096)
    assert out.dtype == ref.dtype
    np.testing.assert_array_equal(out, ref)


def _around(thresholds, eb, seed):
    rng = np.random.default_rng(seed)
    return np.concatenate(
        [
            np.nextafter(thresholds, np.float32(-np.inf)),
            thresholds,
            np.nextafter(thresholds, np.float32(np.inf)),
            np.exp(rng.uniform(np.log(eb / 32), np.log(eb * 8192), 10_000)).astype(np.float32),
        ]
    )


@pytest.mark.parametrize("eb", [1e-6, 1e-3, 0.25])
def test_scale_levels_match_host_exactly(eb):
    values = _around(_scale_level_thresholds(eb), eb, 12)
    got = _scale_to_level_t(torch.from_numpy(values), eb).numpy()
    np.testing.assert_array_equal(got, scale_to_level(values, eb))


def test_gate_scale_buckets_match_log_round_exp():
    eb = 1e-3
    scale = torch.from_numpy(_around(_gate_scale_thresholds(eb)[0], eb, 13))
    lo, hi = eb / SCALE_LO_DIV, eb * SCALE_HI_MULT
    step = (np.log(hi) - np.log(lo)) / 63.0
    level = torch.round((torch.log(scale.double().clamp(lo, hi)) - np.log(lo)) / step)
    assert torch.equal(_gate_quantized_scales(scale, eb), torch.exp(np.log(lo) + level * step))
