"""Shared Triton environment setup for the kernel modules."""

from __future__ import annotations

import os


def setup_env(no_fp_fusion: bool = False) -> None:
    """On Windows with ``CC`` unset, use Triton's bundled tcc; ``no_fp_fusion``
    defaults ``TRITON_DEFAULT_FP_FUSION`` to 0."""
    if no_fp_fusion:
        os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "0")
    if os.name != "nt" or os.environ.get("CC"):
        return
    try:
        import importlib.util

        spec = importlib.util.find_spec("triton")
        if spec is None or not spec.submodule_search_locations:
            return
        pkg = list(spec.submodule_search_locations)[0]
        tcc = os.path.join(pkg, "runtime", "tcc", "tcc.exe")
        if os.path.isfile(tcc):
            os.environ["CC"] = tcc
    except Exception:  # pragma: no cover - best effort
        pass
