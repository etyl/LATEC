"""The trainer's loss, batch and EMA plumbing (``scripts/train_gnn.py``,
``scripts/synthetic_data.py``) on tiny CPU inputs. Skipped unless the
``train`` extra (tqdm, pyyaml) is installed."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

pytest.importorskip("tqdm")
pytest.importorskip("yaml")

from latec.gnn.model import build_model
from scripts.train_gnn import (
    ModelEMA,
    discretized_laplace_nll,
    mixed_batch_sizes,
    prediction_sq_err,
    run_chunked_scene,
    sample_noise,
    sample_synthetic_batch,
)


def test_chunked_scene_trains_under_mixed_precision():
    """One chunk scene forward + backward on CPU under bf16 autocast (the
    mixed-dtype boundary CUDA fp16 finalization crosses): finite loss and
    gradients, and the squared-error term trains the mean head."""
    torch.manual_seed(0)
    model = build_model(8)
    x = torch.rand(1, 8 * 8)
    kw = dict(axis=1, order=(0, 1), levels=2, stride=4, d=8, device=torch.device("cpu"), eb=0.01)
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        nll, npix, aux = run_chunked_scene(model, x, (8, 8), **kw)
    (nll / npix + aux["sq_err"] / npix).backward()
    assert torch.isfinite(nll) and aux["sq_err"].requires_grad
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)


def test_losses():
    """The discretized Laplace NLL stays finite in its tails; where it is
    flat (b << eb, all the mass in the zero bin) its gradient on the mean
    vanishes and the squared error, in normalized units, keeps pushing."""
    mu = torch.tensor([[0.0, 1.0, 0.5, 0.999999]], requires_grad=True)
    log_b = torch.full_like(mu, -8.0, requires_grad=True)
    nll = discretized_laplace_nll(mu, log_b, torch.tensor([[1.0, 0.0, 0.5001, 0.0]]),
                                  torch.tensor([1e-4]))  # fmt: skip
    nll.mean().backward()
    assert torch.isfinite(nll).all() and torch.isfinite(mu.grad).all()
    assert torch.isfinite(log_b.grad).all()
    tgt, mu = torch.tensor([[0.004]]), torch.zeros(1, 1, requires_grad=True)
    flat = discretized_laplace_nll(mu, torch.full((1, 1), -12.0), tgt, torch.tensor([0.1]))
    (g_nll,) = torch.autograd.grad(flat.sum(), mu)
    (g_mse,) = torch.autograd.grad(prediction_sq_err(mu, tgt), mu)
    assert float(g_nll) == 0.0 and float(g_mse) < 0
    assert float(prediction_sq_err(torch.zeros(1, 2), torch.tensor([[0.02, -0.04]]))) == (
        pytest.approx(0.02**2 + 0.04**2)
    )


def test_noise_and_batch_mix():
    torch.manual_seed(0)
    noise = sample_noise(8192, SimpleNamespace(noise=0.01, noise_range=(1e-3, 1.0)), "cpu")
    assert 1e-3 <= float(noise.min()) and float(noise.max()) <= 1.0
    assert abs(float(noise.log().mean()) - np.log(1e-3) / 2) < 0.08  # log-uniform
    fixed = sample_noise(4, SimpleNamespace(noise=0.02, noise_range=None), "cpu")
    assert torch.equal(fixed, torch.full((4,), 0.02))
    # the synthetic fraction counts scalar points
    assert mixed_batch_sizes(128, (16,) * 4, 0.25, 8, 1) == (12, 1, 0.25)
    assert mixed_batch_sizes(128, (16,) * 4, 0, 7, 2) == (7, 0, 0.0)
    assert mixed_batch_sizes(128, (16,) * 4, 1, 7, 2) == (0, 2, 1.0)


@pytest.mark.parametrize("shape,corr,kw", [
    ((12, 10, 8, 6), (4.0, 2.5, 1.5, 0.75), {}),
    ((48, 40), (2.0, 32.0), {"turbulence_frac": 0.5, "max_discontinuities": 3}),
])  # fmt: skip
def test_synthetic_batches_are_normalized_and_seeded(shape, corr, kw):
    a = sample_synthetic_batch(2, shape, corr, np.random.default_rng(123), **kw)
    b = sample_synthetic_batch(2, shape, corr, np.random.default_rng(123), **kw)
    assert a.shape == (2, np.prod(shape)) and a.dtype == torch.float32
    assert torch.equal(a, b) and torch.isfinite(a).all()
    assert 0.0 <= float(a.min()) and float(a.max()) <= 1.0


def test_ema_warms_up_and_loads_into_a_fresh_model():
    """The effective decay ramps as min(decay, (1 + step) / (10 + step)), so
    the first update mostly takes the live weights; ``copy_to`` loads the
    shadow."""
    model = build_model(16)
    ema = ModelEMA(model, 0.999)
    key = next(k for k, v in model.state_dict().items() if v.is_floating_point())
    init = ema.shadow[key].clone()
    with torch.no_grad():
        for v in model.state_dict().values():
            if v.is_floating_point():
                v.add_(1.0)
    ema.update(model, step=0)  # effective decay 0.1
    assert abs(float((ema.shadow[key] - init).mean()) - 0.9) < 1e-5
    target = build_model(16)
    ema.copy_to(target)
    for k, v in target.state_dict().items():
        assert v.dtype == model.state_dict()[k].dtype
        assert torch.allclose(v.float(), ema.shadow[k].float(), atol=1e-6)

