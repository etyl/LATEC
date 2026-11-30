"""Low-overhead Triton launches: cached compiled variants called via their C launcher."""
from __future__ import annotations

try:
    from triton.runtime.jit import JITFunction as _JITFunction

    _HAVE_TRITON = True
except Exception:  # pragma: no cover - depends on the install
    _JITFunction = None
    _HAVE_TRITON = False

try:  # Triton >= 3.4 internals
    from triton import knobs as _knobs
    from triton.runtime.driver import driver as _driver

    _FAST = _HAVE_TRITON and hasattr(_knobs, "runtime")
except Exception:  # pragma: no cover - depends on the install
    _knobs = _driver = None
    _FAST = False

try:
    from torch._C import _cuda_getDevice as _get_device
except Exception:  # pragma: no cover - depends on the install
    _get_device = None

_READY: list = []  # non-empty once a launch initialized CUDA

_MAX_VARIANTS = 64


def _hooked() -> bool:
    """Whether a hook or debug knob forces ``JITFunction.run``."""
    rt = _knobs.runtime
    if getattr(rt, "add_stages_inspection_hook", None) is not None:
        return True
    if getattr(rt, "debug", False) or getattr(
        getattr(_knobs, "compilation", None), "instrumentation_mode", ""
    ):
        return True
    for h in (rt.launch_enter_hook, rt.launch_exit_hook):
        # Triton >= 3.6: a HookChain; older: a callable or None
        if h is not None and getattr(h, "calls", True):
            return True
    return False


def _direct(k):
    """``k.run``'s C launch fields, or None when ``k.run`` does more than forward."""
    try:
        L = k.run
        if (
            L.global_scratch_size
            or L.profile_scratch_size
            or getattr(L, "gsan_enabled", False)
            or getattr(k.metadata, "tensordesc_meta", None)
        ):
            return None
        return (
            L.launch, k.function, L.launch_cooperative_grid, L.launch_pdl,
            k.packed_metadata, L.arg_annotations, L.kernel_signature,
        )  # fmt: skip
    except Exception:
        return None


def _binder(fn, dev):
    try:
        b = fn.device_caches[dev][4]
    except Exception:  # pragma: no cover - depends on the install
        return None
    return b if callable(b) else None


def _launch(fn, variants, grid, args, kwargs, opt_key):
    if not _FAST or _hooked() or getattr(fn, "pre_run_hooks", None):
        return _JITFunction.run(fn, *args, grid=grid, warmup=False, **kwargs)
    dev = (
        _get_device()
        if _READY and _get_device is not None
        else _driver.active.get_current_device()
    )
    binder = _binder(fn, dev)
    if binder is None:  # pragma: no cover - depends on the install
        return _JITFunction.run(fn, *args, grid=grid, warmup=False, **kwargs)
    bound, spec, _opts = binder(*args, **kwargs)
    key = (dev, opt_key, *spec)
    hit = variants.get(key)
    if hit is None:
        k = _JITFunction.run(fn, *args, grid=grid, warmup=False, **kwargs)
        if not _READY:
            _READY.append(True)
        if k is not None:
            k.run  # noqa: B018 - loads the module (``_init_handles``)
            if len(variants) >= _MAX_VARIANTS:
                variants.clear()
            variants[key] = (k, _direct(k))
        return k
    k, d = hit
    n = len(grid)
    g1 = grid[1] if n > 1 else 1
    g2 = grid[2] if n > 2 else 1
    stream = _driver.active.get_current_stream(dev)
    if d is None:
        k.run(
            grid[0], g1, g2, stream, k.function, k.packed_metadata, None, None, None,
            *bound.values(),
        )  # fmt: skip
    else:
        d[0](
            grid[0], g1, g2, stream, d[1], d[2], d[3], d[4], None, None, None, None,
            None, d[5], d[6], tuple(bound.values()),
        )  # fmt: skip
    return k


class FastKernel:
    """``FastKernel(fn, **fixed)(grid, *args)`` launches ``fn[grid](*args, **fixed)``.

    ``args`` are positional and must cover every non-constexpr parameter."""

    __slots__ = ("fn", "fixed", "_variants")

    def __init__(self, fn, **fixed):
        self.fn = fn
        self.fixed = fixed
        self._variants: dict = {}

    def __call__(self, grid, *args):
        return _launch(self.fn, self._variants, grid, args, self.fixed, None)


def fast(fn, **fixed) -> FastKernel | None:
    """``FastKernel(fn, **fixed)``, or None without Triton."""
    return FastKernel(fn, **fixed) if _HAVE_TRITON else None


class _FastRun:
    """Instance-level ``run`` of an accelerated ``JITFunction``."""

    __slots__ = ("fn", "variants")

    def __init__(self, fn):
        self.fn = fn
        self.variants: dict = {}

    def __call__(self, *args, grid, warmup, **kwargs):
        if not warmup and not callable(grid):
            try:
                opt_key = tuple(kwargs.items())
                hash(opt_key)
            except TypeError:
                pass
            else:
                return _launch(self.fn, self.variants, grid, args, kwargs, opt_key)
        return _JITFunction.run(self.fn, *args, grid=grid, warmup=warmup, **kwargs)


def accelerate(*fns) -> None:
    """Route each ``JITFunction``'s ``fn[grid](...)`` launches through the fast path
    (idempotent; no-op without a supported Triton)."""
    if not _FAST:
        return
    for fn in fns:
        if isinstance(fn, _JITFunction) and not isinstance(
            fn.__dict__.get("run"), _FastRun
        ):
            fn.run = _FastRun(fn)
