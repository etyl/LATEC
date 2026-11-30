"""Shared fixtures and hardware markers (``cuda``, ``triton``, ``gpu_rans``:
skipped where missing). ``make_ckpt`` writes tiny random checkpoints (the
bound never depends on the predictor's quality); ``real_ckpt`` is the shipped
``default`` model (or ``$LATEC_TEST_CKPT``).
"""

import functools
import os
from pathlib import Path

import pytest
import torch

# lcrans' built-in routing costs: no GPU probe, nothing written to ~/.cache.
os.environ["LCRANS_TUNE"] = "0"

from latec.gnn.model import CKPT_VERSION, MODELS_DIR, build_model

ROOT = Path(__file__).resolve().parent.parent
REAL_CKPT = Path(os.environ.get("LATEC_TEST_CKPT", MODELS_DIR / "default.pt"))

_NEEDS = {
    "cuda": "needs CUDA",
    "triton": "needs CUDA and the fused Triton kernels",
    "gpu_rans": "needs CUDA and the GPU rANS coder",
}


@functools.cache
def have(feature: str) -> bool:
    """Whether the hardware / toolchain a marker names is usable here."""
    if not torch.cuda.is_available():
        return False
    if feature == "triton":
        from latec.kernels import glue_kernels, stage_kernels, triton_gnn

        return (
            triton_gnn.is_available("cuda")
            and stage_kernels.is_available("cuda")
            and glue_kernels.is_available("cuda")
        )
    if feature == "gpu_rans":
        from latec.entropy import gpu_rans

        return gpu_rans.is_available("cuda")
    return True


def pytest_runtest_setup(item):
    for name, reason in _NEEDS.items():
        if item.get_closest_marker(name) is not None and not have(name):
            pytest.skip(reason)


def write_ckpt(path, d, seed=0, perturb=False):
    """A random v7 checkpoint of width ``d``; ``perturb`` gives the null
    tokens non-trivial values, as a trained model has."""
    torch.manual_seed(seed)
    model = build_model(d).eval()
    if perturb:
        with torch.no_grad():
            model.line_pool.null_v.normal_(0, 0.3)
            model.axis_pool.null_v.normal_(0, 0.3)
    torch.save(
        {"version": CKPT_VERSION, "d": d, "state_dict": model.state_dict()}, path
    )
    return path


@pytest.fixture(scope="session")
def make_ckpt(tmp_path_factory):
    """``make_ckpt(d=8, seed=0, perturb=False)``: the path of a random v7
    checkpoint, written once per session and argument set."""
    made = {}

    def make(d=8, seed=0, perturb=False):
        key = (d, seed, perturb)
        if key not in made:
            path = tmp_path_factory.mktemp("ckpt") / f"d{d}_s{seed}_p{int(perturb)}.pt"
            made[key] = write_ckpt(path, d, seed, perturb)
        return made[key]

    return make


@pytest.fixture(scope="session")
def ckpt8(make_ckpt):
    return make_ckpt(8)


@pytest.fixture(scope="session")
def ckpt16(make_ckpt):
    return make_ckpt(16)


@pytest.fixture(scope="session")
def real_ckpt():
    if not REAL_CKPT.exists():
        pytest.skip(f"checkpoint {REAL_CKPT} not found")
    return REAL_CKPT
