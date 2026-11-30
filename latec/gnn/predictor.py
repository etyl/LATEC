"""``ChunkedGNNPredictor``: the GNN's stage predictions, chunk by chunk.

Fused Triton and eager torch forwards round differently; the decoder must replay the encoder's.
"""

from __future__ import annotations

import contextlib
import itertools
import warnings
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

from ..kernels import glue_kernels as _gl
from ..levels import n_stages, row_major_strides
from .geometry import (
    M_TILE,
    CompactFrame,
    axial_cos,
    axial_plan,
    build_chunk_geoms,
    to_device_async,
)
from .model import load_model, stage_forward


_GEOM_BUILD_WORKERS = 4


class ChunkedGNNPredictor:
    """Chunk-by-chunk GNN predictor with memory bounded by the chunk.

    Encoder and decoder must drive it identically, after the global anchor pass:
        begin(shape, chunk_edges)
        for each chunk ci in raster order:
            start_chunk(ci, recon)
            for each non-empty local stage s >= 1, in order:
                pred, scale = predict_stage(s, recon, eb); caller writes recon
            finish_chunk()
    """

    def __init__(
        self,
        checkpoint_path,
        device: str = "cpu",
        levels: int = 4,
        *,
        fp16: bool = False,
        fused: bool = False,
        m_tile: int = M_TILE,
    ):
        self.device = torch.device(device)
        self.fp16 = bool(fp16)
        # Must match between encoder and decoder (cuda + fp16 only).
        self.fused = bool(fused)
        self.levels = int(levels)
        self.anchor_stride = 1 << self.levels
        self.m_tile = int(m_tile)
        self._geom_cache: dict = {}
        self._geom_last_use: dict = {}
        self._axial_descs: dict = {}
        self._packs: dict = {}
        self._E = self._ctx = self._cg = self._axial = None
        self._geoms = self._chunk_gidx = self._chunk = None
        self._chunk_fused = False
        self._glue = False
        self._glue_k = None
        self._axial_bias: dict = {}
        self.model = load_model(checkpoint_path, self.device)
        self.d = int(self.model.d)

    def begin(self, shape, chunk_edges, geometry_progress=None):
        """Start a tensor; ``chunk_edges`` must be positive multiples of ``anchor_stride``."""
        self.shape = tuple(int(n) for n in shape)
        self.edges = tuple(int(e) for e in chunk_edges)
        if len(self.edges) != len(self.shape):
            raise ValueError("chunk_edges must have one entry per axis")
        for e in self.edges:
            if e < self.anchor_stride or e % self.anchor_stride:
                raise ValueError(
                    "chunk edges must be positive multiples of anchor_stride"
                )
        self.grid = tuple(-(-n // e) for n, e in zip(self.shape, self.edges))
        self.n_chunks = int(np.prod(self.grid))
        ndim = len(self.shape)
        self._geom_cache.clear()
        self._geom_last_use = {}
        if self._use_fused():
            self._check_axial_budget(ndim)
            if geometry_progress is not None:
                geometry_progress(n_stages(ndim, self.levels))
        else:
            self._check_field_budget(ndim, geometry_progress)
            self._prebuild_geometry()
            self._geom_last_use = self._shape_last_use()
            for key in [k for k in self._geom_cache if k not in self._geom_last_use]:
                del self._geom_cache[key]
        self._cg = None

    @property
    def builds_geometry(self) -> bool:
        """Whether ``begin`` builds chunk geometry (eager path only)."""
        return not self._use_fused()

    def chunk_shapes(self) -> list[tuple[int, ...]]:
        """Distinct chunk shapes of this tensor."""
        per_axis = []
        for e, n, g in zip(self.edges, self.shape, self.grid):
            extents = {n - (g - 1) * e}
            if g > 1:
                extents.add(e + 1)
            per_axis.append(sorted(extents))
        return [tuple(c) for c in itertools.product(*per_axis)]

    def _shape_last_use(self) -> dict:
        """``_geom_key`` of each chunk shape -> index of its last chunk."""
        out = {}
        for combo in itertools.product(
            *[[True, False] if g > 1 else [False] for g in self.grid]
        ):
            idx, cshape = [], []
            for internal, e, n, g in zip(combo, self.edges, self.shape, self.grid):
                idx.append(g - 2 if internal else g - 1)
                cshape.append(e + 1 if internal else n - (g - 1) * e)
            out[self._geom_key(cshape)] = int(np.ravel_multi_index(idx, self.grid))
        return out

    def _prebuild_geometry(self):
        shapes = self.chunk_shapes()
        if len(shapes) < 2:
            return
        pending = [c for c in shapes if self._geom_key(c) not in self._geom_cache]
        if not pending:
            return
        workers = min(len(pending), _GEOM_BUILD_WORKERS)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for cshape, cg in zip(pending, pool.map(self._build_geom, pending)):
                self._geom_cache[self._geom_key(cshape)] = cg

    def _geom_key(self, cshape):
        return (
            tuple(int(n) for n in cshape),
            self.levels,
            self.anchor_stride,
            str(self.device),
        )

    def _build_geom(self, cshape):
        return build_chunk_geoms(cshape, self.levels, self.anchor_stride, self.device)

    def _check_field_budget(self, ndim, geometry_progress=None):
        """Warn when the eager path's per-chunk memory estimate exceeds the budget."""
        cshape = tuple(min(e, n) for e, n in zip(self.edges, self.shape))
        cg = build_chunk_geoms(
            cshape,
            self.levels,
            self.anchor_stride,
            self.device,
            geometry_progress,
            cache=self._geom_cache,
        )
        n_interior = int(len(cg.interior_flat))
        n_band = int(len(cg.ref_halo_flat))
        field_bytes = (1 + n_interior + n_band) * ndim * self.d * 4
        M = max((g.M for g in cg.geoms if g is not None), default=0)
        L = ndim
        m = min(M, self.m_tile)
        act_bytes = 4 * L * m * ndim * self.d * 4
        need = field_bytes + act_bytes
        if self.device.type == "cuda":
            budget = _cuda_working_budget(self.device)
        else:
            budget = 64 << 30
        if need > budget:
            warnings.warn(
                f"chunked GNN needs up to {need / 1e9:.0f} GB per chunk "
                f"(field {field_bytes / 1e9:.1f} + stage activation "
                f"{act_bytes / 1e9:.1f} GB for tile={m:,} of M={M:,} queries "
                f"x L={L} lines, budget {budget / 1e9:.1f} GB). Lower "
                f"LATEC_M_TILE or --chunk-size. Continuing because "
                f"this estimate is advisory.",
                RuntimeWarning,
                stacklevel=2,
            )

    def _check_axial_budget(self, ndim):
        """`_check_field_budget` for the fused path."""
        cshape = tuple(min(e, n) for e, n in zip(self.edges, self.shape))
        plan = axial_plan(cshape, self.levels, self.anchor_stride)
        es = torch.empty((), dtype=self._field_dtype()).element_size()
        field_bytes = (1 + plan.n_points) * ndim * self.d * es
        M = plan.max_m
        act_bytes = M * ndim * self.d * 4 + 2 * M * (12 * ndim + 20)
        need = field_bytes + act_bytes
        if self.device.type == "cuda":
            budget = _cuda_working_budget(self.device)
        else:
            budget = 64 << 30
        if need > budget:
            warnings.warn(
                f"chunked GNN needs up to {need / 1e9:.0f} GB per chunk "
                f"(field {field_bytes / 1e9:.1f} + stage {act_bytes / 1e9:.1f} GB "
                f"for M={M:,} queries, budget {budget / 1e9:.1f} GB). Lower "
                f"--chunk-size. Continuing because this estimate is advisory.",
                RuntimeWarning,
                stacklevel=3,
            )

    def clear_runtime_cache(self):
        """Release per-tensor state; keeps the model and the fused-path descriptors."""
        self._E = self._ctx = self._cg = None
        self._geoms = self._chunk_gidx = self._chunk = None
        self._packs = {}
        self._axial = None
        self._geom_cache.clear()
        self._geom_last_use = {}

    def chunk_slices(self, ci: int):
        """Slices of chunk ``ci``; it extends one cell past each internal high face."""
        cidx = np.unravel_index(ci, self.grid)
        sls = []
        for i, e, n in zip(cidx, self.edges, self.shape):
            hi = min((i + 1) * e, n)
            if (i + 1) * e < n:
                hi = (i + 1) * e + 1
            sls.append(slice(i * e, hi))
        return tuple(sls)

    def low_axes(self, ci: int) -> tuple[int, ...]:
        """Axes where chunk ``ci``'s coord-0 plane belongs to an earlier (low) neighbour."""
        cidx = np.unravel_index(ci, self.grid)
        return tuple(a for a, i in enumerate(cidx) if i > 0)

    def _use_fused(self) -> bool:
        return bool(self.fused) and self.fp16 and self.device.type == "cuda"

    def _take_ctx(self):
        """Hand over the stage context without keeping a reference."""
        ctx, self._ctx = self._ctx, None
        return ctx

    def _fused_model(self):
        fz = getattr(self.model, "_latec_fused_gnn", None)
        if fz is None:
            from ..kernels.triton_gnn import FusedGNN

            fz = FusedGNN(self.model)
            self.model._latec_fused_gnn = fz
        return fz

    def _amp(self):
        if self.fp16 and self.device.type == "cuda":
            return torch.autocast(device_type="cuda", dtype=torch.float16)
        return contextlib.nullcontext()

    def _field_dtype(self):
        if self.fp16 and self.device.type == "cuda":
            return torch.float16
        return torch.float32

    def _chunk_flags(self):
        self._chunk_fused = self._use_fused()
        self._glue = self._chunk_fused and _gl.is_available(self.device)
        if self._glue and self._glue_k is None:
            self._glue_k = _gl.norm_consts(self.device)

    def _gather_norm(self, recon, gidx):
        if self._glue and recon.dtype == torch.float32 and recon.is_contiguous():
            return _gl.gather_norm(recon.reshape(-1), gidx.contiguous(), self._glue_k)
        return _gl.torch_norm(recon.reshape(-1)[gidx])

    def start_chunk(self, ci: int, recon):
        """Begin chunk ``ci``; ``recon`` is the device float32 ``(1, *shape)`` (unread here)."""
        self._chunk_flags()
        if self._chunk_fused:
            return self._start_chunk_fused(ci)
        ndim = len(self.shape)
        sls = self.chunk_slices(ci)
        origin = np.array([sl.start for sl in sls], np.int64)
        cshape = tuple(sl.stop - sl.start for sl in sls)
        cg = build_chunk_geoms(
            cshape,
            self.levels,
            self.anchor_stride,
            self.device,
            cache=self._geom_cache,
        )
        frame = CompactFrame(
            cg, origin, self.shape, self.edges, self.grid, None, self.device,
            m_tile=self.m_tile,
        )
        E = torch.zeros(
            1, frame.n_compact, ndim, self.d, device=self.device,
            dtype=self._field_dtype(),
        )
        obase = int(origin @ row_major_strides(self.shape))
        self._chunk_gidx = [
            None if off is None else off[None, :] + obase
            for off in cg.stage_offsets_device(row_major_strides(self.shape), self.device)
        ]  # (1, M) long
        self._cg = cg
        self._chunk = int(ci)
        self._E = E
        self._geoms = frame.geoms
        self._ctx = None
        self._pos = 0

    def _start_chunk_fused(self, ci):
        """`start_chunk` on the fused path; field row = chunk-local flat index + 1."""
        ndim = len(self.shape)
        sls = self.chunk_slices(ci)
        cshape = tuple(sl.stop - sl.start for sl in sls)
        plan = axial_plan(cshape, self.levels, self.anchor_stride)
        dkey = (plan.cshape, self.shape, self.levels, self.anchor_stride, str(self.device))
        desc = self._axial_descs.get(dkey)
        if desc is None:
            if len(self._axial_descs) >= 256:
                self._axial_descs.clear()
            desc = to_device_async(plan.descriptor(self.shape), self.device)
            self._axial_descs[dkey] = desc
        strides = row_major_strides(self.shape)
        base = int(np.asarray([sl.start for sl in sls], np.int64) @ strides)
        self._E = _axial_field(
            (1, 1 + plan.n_points, ndim, self.d), self._field_dtype(), self.device
        )
        self._axial = (plan, desc, base)
        self._packs = {}
        self._cg = plan
        self._chunk = int(ci)
        self._geoms = self._chunk_gidx = None
        self._ctx = None
        self._pos = 0

    def _axial_stage(self, si):
        """``(GeomPack, gidx (1, M))`` of stage ``si`` of the current chunk."""
        hit = self._packs.get(si)
        if hit is None:
            from ..kernels.triton_gnn import axial_stage_pack

            plan, desc, gbase = self._axial
            row0, n_cls, M, s = plan.stages[si]
            ndim = len(self.shape)
            cos, cos_key = axial_cos(ndim, self.device)
            pack, gidx = axial_stage_pack(
                desc, ndim, row0, n_cls, M, s, gbase, cos, cos_key
            )
            # All packs of a rank share the same folded first-layer biases.
            pack.bias = self._axial_bias.get(ndim)
            hit = self._packs[si] = (pack, gidx.view(1, M))
        return hit

    def _predict_stage_fused(self, prev, s, recon, eb):
        plan = self._cg
        gp = None if plan.stages[prev] is None else self._axial_stage(prev)
        gh = self._axial_stage(s)[0]
        fvals = None if gp is None else self._gather_norm(recon, gp[1])
        out, self._E, self._ctx = self._fused_model().stage_forward(
            self._E,
            None if gp is None else gp[0],
            gh,
            fvals,
            self._take_ctx(),
            eb=float(eb),
        )
        if gh.bias is not None and gh.M:
            self._axial_bias.setdefault(gh.L, gh.bias)
        self._packs.pop(prev, None)
        return out

    def predict_stage(self, s: int, recon, eb: float):
        """Device ``(pred, scale)`` ``(1, M)`` of stage ``s``, in ``np.nonzero`` mask order.

        Raises ValueError when ``s`` is not the chunk's next non-empty stage."""
        cg = self._cg
        j = self._pos + 1
        if j >= len(cg.chain) or cg.chain[j] != s:
            raise ValueError(f"stage {s} out of order for this chunk")
        prev = cg.chain[j - 1]
        if self._chunk_fused:
            values, log_b = self._predict_stage_fused(prev, s, recon, eb)
        else:
            values, log_b = self._predict_stage_eager(prev, s, recon, eb)
        self._pos = j
        if (
            self._glue
            and values.dtype == log_b.dtype == torch.float32
            and values.is_contiguous()
            and log_b.is_contiguous()
        ):
            return _gl.model_out(values, log_b, self._glue_k)
        return _gl.torch_model_out(values, log_b)

    def _predict_stage_eager(self, prev, s, recon, eb):
        gp, gh = self._geoms[prev], self._geoms[s]
        fvals = (
            None if gp is None else self._gather_norm(recon, self._chunk_gidx[prev])
        )  # (1, M)
        with torch.inference_mode(), self._amp():
            out, self._E, self._ctx = stage_forward(
                self.model,
                self._E,
                gp,
                gh,
                fvals,
                finalize_ctx=self._take_ctx(),
                eb=float(eb),
            )
        return out

    def finish_chunk(self):
        """Free the current chunk's state; raises ValueError if a stage is left."""
        cg = self._cg
        if self._pos != len(cg.chain) - 1:
            raise ValueError("finish_chunk before all non-empty stages predicted")
        last = self._chunk
        self._E = self._ctx = self._cg = None
        self._geoms = self._chunk_gidx = self._chunk = None
        self._packs = {}
        self._axial = None
        for key in [k for k, ci in self._geom_last_use.items() if ci <= last]:
            self._geom_cache.pop(key, None)
            del self._geom_last_use[key]
        if last == self.n_chunks - 1:
            self._geom_cache.clear()
            self._geom_last_use = {}


def _axial_field(shape, dtype, device):
    """Uninitialized fused-path field: the kernels must never read a row before writing it."""
    return torch.empty(shape, dtype=dtype, device=device)


def _cuda_working_budget(device, fraction: float = 0.8) -> int:
    """``fraction`` of driver-free plus torch-reserved-but-unallocated bytes."""
    driver_free = int(torch.cuda.mem_get_info(device)[0])
    reserved = int(torch.cuda.memory_reserved(device))
    allocated = int(torch.cuda.memory_allocated(device))
    reusable_cache = max(0, reserved - allocated)
    return int(fraction * (driver_free + reusable_cache))
