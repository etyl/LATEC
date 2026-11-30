"""Fused Triton kernels for the predictor's per-stage glue (CUDA only), bit for
bit equal to their torch fallbacks."""
from __future__ import annotations

import numpy as np
import torch

from ._triton_env import setup_env as _setup_env
from .fast_launch import fast as _fast

_setup_env()

try:
    import triton
    import triton.language as tl

    _HAVE_TRITON = True
except Exception:  # pragma: no cover - depends on the install
    triton = tl = None
    _HAVE_TRITON = False

_BLOCK = 512
_WARPS = 4


if _HAVE_TRITON:

    @triton.jit
    def _clamp(v, lo, hi):
        """torch ``clamp``: NaN passes."""
        return tl.where(v != v, v, tl.minimum(tl.maximum(v, lo), hi))

    @triton.jit(do_not_specialize=["n"])
    def _gather_norm_kernel(
        rec_ptr,  # float32 flat
        idx_ptr,  # int64 (n,)
        out_ptr,  # float32 (n,)
        k_ptr,  # float32 [vmin, vmax, 1 / span, span]
        n,
        BLOCK: tl.constexpr,
    ):
        i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        m = i < n
        g = tl.load(idx_ptr + i, mask=m, other=0)
        v = tl.load(rec_ptr + g, mask=m, other=0.0)
        lo = tl.load(k_ptr)
        hi = tl.load(k_ptr + 1)
        inv = tl.load(k_ptr + 2)
        tl.store(out_ptr + i, (_clamp(v, lo, hi) - lo) * inv, mask=m)

    @triton.jit(do_not_specialize=["n"])
    def _model_out_kernel(
        mu_ptr,  # float32 (n,)
        lb_ptr,  # float32 (n,) log2 scale
        pred_ptr,  # float32 (n,)
        scale_ptr,  # float32 (n,)
        k_ptr,
        n,
        BLOCK: tl.constexpr,
    ):
        i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        m = i < n
        lo = tl.load(k_ptr)
        hi = tl.load(k_ptr + 1)
        span = tl.load(k_ptr + 3)
        mu = tl.load(mu_ptr + i, mask=m, other=0.0)
        lb = tl.load(lb_ptr + i, mask=m, other=0.0)
        tl.store(pred_ptr + i, _clamp(mu * span + lo, lo, hi), mask=m)
        e = tl.inline_asm_elementwise(
            "ex2.approx.f32 $0, $1;", "=r,r", [lb], dtype=tl.float32, is_pure=True,
            pack=1,
        )  # fmt: skip
        tl.store(scale_ptr + i, e * span, mask=m)

    _GATHER = _fast(
        _gather_norm_kernel, BLOCK=_BLOCK, num_warps=_WARPS, enable_fp_fusion=False
    )
    _MODEL_OUT = _fast(
        _model_out_kernel, BLOCK=_BLOCK, num_warps=_WARPS, enable_fp_fusion=False
    )


VMIN, VMAX, SPAN = 0.0, 1.0, 1.0


def norm_consts(device) -> torch.Tensor:
    """float32 ``[VMIN, VMAX, 1 / SPAN, SPAN]`` as torch's float32 ops see them."""
    f = np.float32
    vals = np.array(
        [f(VMIN), f(VMAX), f(1.0) / f(SPAN), f(SPAN)], dtype=np.float32
    )
    t = torch.from_numpy(vals)
    if torch.device(device).type == "cuda":
        return t.pin_memory().to(device, non_blocking=True)
    return t.to(device)


def gather_norm(rec_flat, idx, consts) -> torch.Tensor:
    """``torch_norm(rec_flat[idx])``; ``idx`` int64 contiguous."""
    out = torch.empty(idx.shape, dtype=torch.float32, device=idx.device)
    n = idx.numel()
    if n:
        _GATHER((triton.cdiv(n, _BLOCK),), rec_flat, idx, out, consts, n)
    return out


def model_out(mu, log_b, consts):
    """``torch_model_out``; contiguous float32 inputs."""
    pred = torch.empty_like(mu)
    scale = torch.empty_like(log_b)
    n = mu.numel()
    if n:
        _MODEL_OUT((triton.cdiv(n, _BLOCK),), mu, log_b, pred, scale, consts, n)
    return pred, scale


def torch_norm(v):
    return (v.clamp(VMIN, VMAX).float() - VMIN) / SPAN


def torch_model_out(mu, log_b):
    return (mu.float() * SPAN + VMIN).clamp(VMIN, VMAX), torch.exp2(log_b.float()) * SPAN


_AVAILABLE: dict = {}


def is_available(device) -> bool:
    """True when the kernels run on ``device`` and match torch bit for bit."""
    device = torch.device(device)
    if device.type != "cuda" or not _HAVE_TRITON:
        return False
    key = str(device)
    ok = _AVAILABLE.get(key)
    if ok is None:
        ok = _AVAILABLE[key] = _probe(device)
    return ok


def _probe_values(device) -> torch.Tensor:
    special = torch.tensor(
        [0.0, -0.0, 1.0, -1.0, 0.5, float("inf"), float("-inf"), float("nan"),
         1e-45, -1e-45, 1.17e-38, -1.17e-38, 3.4e38, -3.4e38, 127.9999, 128.0,
         -126.0, -126.00001, -149.0, -149.5, -150.0, 0.999999, 1.0000001],
        dtype=torch.float32,
    )  # fmt: skip
    g = torch.Generator().manual_seed(0)
    sweep = torch.linspace(-160.0, 140.0, 1 << 16, dtype=torch.float64).float()
    jitter = (torch.rand(1 << 14, generator=g) * 4 - 1.5).float()
    return torch.cat([special, sweep, jitter]).to(device)


def _probe(device) -> bool:
    try:
        x = _probe_values(device)
        idx = torch.arange(x.numel() - 1, -1, -1, device=device)
        k = norm_consts(device)
        got = gather_norm(x, idx, k)
        pred, scale = model_out(x, x.flip(0).contiguous(), k)
        wp, ws = torch_model_out(x, x.flip(0))
        for a, b in ((got, torch_norm(x[idx])), (pred, wp), (scale, ws)):
            same = (a.view(torch.int32) == b.view(torch.int32)) | (
                torch.isnan(a) & torch.isnan(b)
            )
            if not bool(same.all()):
                return False
        return True
    except Exception:  # pragma: no cover - depends on the install
        return False
