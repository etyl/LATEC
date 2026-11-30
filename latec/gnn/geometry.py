"""Closed-form stage geometry of the GNN's message pass."""

from __future__ import annotations

import itertools
import os

import numpy as np
import torch
import torch.nn.functional as F

from ..levels import check_plan, n_stages, point_levels, row_major_strides, stage_layouts


# Eager query tile; changes GEMM shapes, so streams record it and decode reuses it.
M_TILE = int(os.environ.get("LATEC_M_TILE", 1 << 16))


def half_directions(ndim: int) -> list[tuple[int, ...]]:
    """One ``+`` unit vector per axis; line ``l`` is axis ``ndim - 1 - l``."""
    return [tuple(int(j == a) for j in range(ndim)) for a in range(ndim - 1, -1, -1)]


_AXIAL_COS: dict = {}


def axial_cos(ndim, device):
    """``(cos, cos_key)``: ``(ndim, ndim)`` float32 line directions and their host bytes."""
    key = (int(ndim), str(device))
    hit = _AXIAL_COS.get(key)
    if hit is None:
        cos = torch.tensor(half_directions(ndim), dtype=torch.float32)
        hit = (cos.to(device).contiguous(), cos.numpy().tobytes())
        _AXIAL_COS[key] = hit
    return hit


def _broadcast_sum(vecs, dtype=None):
    nd = len(vecs)
    out = None
    for j, v in enumerate(vecs):
        v = np.asarray(v, dtype).reshape([-1 if i == j else 1 for i in range(nd)])
        out = v if out is None else out + v
    if out is None:
        return np.zeros((), dtype or np.int64)
    return out


_SUBSTAGE_LUT: dict = {}


def _substage_lut(ndim):
    """Parity code -> sub-stage: ``1 << a`` -> a, w >= 2 bits -> ndim + w - 2, 0 -> 255."""
    lut = _SUBSTAGE_LUT.get(ndim)
    if lut is None:
        lut = np.full(1 << ndim, 255, np.uint8)
        for c in range(1, 1 << ndim):
            w = bin(c).count("1")
            lut[c] = c.bit_length() - 1 if w == 1 else ndim + w - 2
        _SUBSTAGE_LUT[ndim] = lut
    return lut


def _parity_dtype(ndim):
    if ndim > 16:
        raise ValueError(f"the axial geometry supports up to 16 axes, got {ndim}")
    return np.uint8 if ndim <= 8 else np.uint16


def _axial_levels(shape, levels, stride):
    """Closed-form `levels.iter_stage_plan`: yields ``(s, ax, par, code, subs)``.

    ``subs``: per sub-stage, row-major ravel positions (must match the schedule).
    """
    ndim = len(shape)
    cdt = _parity_dtype(ndim)
    lut = _substage_lut(ndim)
    n_sub = 2 * ndim - 1
    for k in range(1, levels + 1):
        s = max(stride >> k, 1)
        ax = [np.arange(0, n, s, dtype=np.int64) for n in shape]
        par = [((a // s) & 1).astype(cdt) for a in ax]
        code = _broadcast_sum([p << cdt(j) for j, p in enumerate(par)], cdt).ravel()
        sid = lut[code]
        order = np.argsort(sid, kind="stable")
        ends = np.cumsum(np.bincount(sid, minlength=256)[:n_sub])
        yield s, ax, par, code, np.split(order[: ends[-1]], ends[:-1])
        if s == 1:
            break


_AXIAL_STATICS: dict = {}


def _axial_line_statics(ndim, pst, device):
    """``(off, cos)``: int64 flat offset and float32 direction per line."""
    key = (ndim, tuple(int(p) for p in pst), str(device))
    hit = _AXIAL_STATICS.get(key)
    if hit is not None:
        return hit
    dirs = half_directions(ndim)
    offs = [int(np.asarray(d) @ pst) for d in dirs]

    def t(x):
        return x.to(device) if device is not None else x

    out = (
        t(torch.from_numpy(np.asarray(offs, np.int64))),
        t(torch.tensor(dirs, dtype=torch.float32)),
    )
    if len(_AXIAL_STATICS) > 64:
        _AXIAL_STATICS.clear()
    _AXIAL_STATICS[key] = out
    return out


class _StageGeom:
    """One stage: ``M`` flat queries; per line and side, validity ``vp``/``vn``
    (bool ``(L, M)``) and step ``sp``/``sn`` (0 where invalid)."""

    __slots__ = (
        "sp",
        "sn",
        "off",
        "vp",
        "vn",
        "cos",
        "query_idx",
        "idx_np",
        "M",
        "ndim",
        "message_blocks",
    )

    def __init__(self, idx_np, code_p, code_n, s, ndim, statics, sdt, device):
        """Side valid on axis ``a`` where bit ``a`` of ``code_p``/``code_n`` is set."""
        self.ndim = ndim
        self.M = int(len(idx_np))
        self.idx_np = np.ascontiguousarray(idx_np, np.int64)

        def t(a):
            x = torch.from_numpy(np.ascontiguousarray(a))
            return x.to(device) if device is not None else x

        def side(code):
            bits = np.zeros((ndim, self.M), bool)
            if code is not None:
                for line in range(ndim):
                    bit = code.dtype.type(1 << (ndim - 1 - line))
                    np.not_equal(code & bit, 0, out=bits[line])
            return t(bits), t(bits.astype(sdt) * sdt(s))

        self.query_idx = t(self.idx_np)
        self.vp, self.sp = side(code_p)
        self.vn, self.sn = (self.vp, self.sp) if code_n is code_p else side(code_n)
        self.off, self.cos = statics
        self.message_blocks = None

    def lines(self, m0, m1):
        """``(ip, in_, dp, dn, vp, vn)``, each ``(L, m1 - m0)``; invalid ends: index 0, dist 1."""
        q = self.query_idx[m0:m1].unsqueeze(0)
        vp, vn = self.vp[:, m0:m1], self.vn[:, m0:m1]
        sp, sn = self.sp[:, m0:m1].long(), self.sn[:, m0:m1].long()
        off = self.off.unsqueeze(1)
        return (
            (q + sp * off) * vp,
            (q - sn * off) * vn,
            sp.clamp(min=1).to(self.cos.dtype),
            sn.clamp(min=1).to(self.cos.dtype),
            vp,
            vn,
        )


class _MessageBlock:
    """One query tile: ``live_idx`` into flattened ``(L, M)``; ``side_idx`` one-sided lives."""

    __slots__ = (
        "valid",
        "live_idx",
        "ip",
        "in_",
        "line_cos",
        "aux",
        "logdp",
        "logdn",
        "side_idx",
        "side_positive",
        "n_live",
        "n_side",
        "L",
        "M",
    )


def _line_of(self):
    return self.live_idx // self.M


_MessageBlock.line_of = property(_line_of)


def _tile_counts(vp, vn, m_tile):
    """``(2, n_tiles)`` live and one-sided counts per tile, on device (no sync)."""
    L, M = vp.shape
    n_tiles = -(-M // m_tile)
    pad = n_tiles * m_tile - M
    valid = vp | vn
    side = vp ^ vn
    both = torch.stack([valid, side], 0)
    if pad:
        both = F.pad(both, (0, pad))
    return both.view(2, L, n_tiles, m_tile).sum(dim=(1, 3))


def _build_message_blocks(geom, m_tile):
    return _message_blocks_from_lines(
        geom.lines(0, geom.M), geom.cos, geom.M, m_tile
    )


def _message_blocks_from_lines(lines, cos, M_all, m_tile, counts=None):
    """Host ``counts`` from `_tile_counts` avoid a sync per ``nonzero``."""
    ip_all, in_all, dp_all, dn_all, vp_all, vn_all = lines
    blocks = []
    for ti, m0 in enumerate(range(0, M_all, m_tile)):
        m1 = min(m0 + m_tile, M_all)
        ip, in_ = ip_all[:, m0:m1], in_all[:, m0:m1]
        dp, dn = dp_all[:, m0:m1], dn_all[:, m0:m1]
        vp, vn = vp_all[:, m0:m1], vn_all[:, m0:m1]
        L, M = vp.shape
        valid = vp | vn
        if counts is None:
            live_idx = valid.reshape(-1).nonzero(as_tuple=True)[0]
        else:
            live_idx = torch.nonzero_static(
                valid.reshape(-1), size=int(counts[0][ti])
            ).view(-1)
        vp_f = vp.reshape(-1)[live_idx]
        vn_f = vn.reshape(-1)[live_idx]

        block = _MessageBlock()
        block.valid = valid
        block.live_idx = live_idx
        block.ip = ip.reshape(-1)[live_idx]
        block.in_ = in_.reshape(-1)[live_idx]
        block.line_cos = cos
        block.aux = {}
        block.logdp = torch.log2(dp.reshape(-1)[live_idx])
        block.logdn = torch.log2(dn.reshape(-1)[live_idx])
        if counts is None:
            block.side_idx = (vp_f ^ vn_f).nonzero(as_tuple=True)[0]
        else:
            block.side_idx = torch.nonzero_static(
                vp_f ^ vn_f, size=int(counts[1][ti])
            ).view(-1)
        block.side_positive = vp_f[block.side_idx]
        block.n_live = int(live_idx.numel())
        block.n_side = int(block.side_idx.numel())
        block.L = L
        block.M = M
        blocks.append(block)
    return blocks


_GEOM_CACHE: dict = {}


def build_stage_geoms(shape, levels, stride, max_radius, device=None):
    """Trainer: non-empty `_StageGeom`s of a whole region, steps <= ``max_radius``."""
    shape = check_plan(shape, levels, stride)
    key = (shape, levels, stride, max_radius, str(device))
    hit = _GEOM_CACHE.get(key)
    if hit is not None:
        return hit
    ndim = len(shape)
    nst = row_major_strides(shape)
    statics = _axial_line_statics(ndim, nst, device)
    limit = min(max_radius, max(shape))
    sdt = np.int16 if limit < 2**15 else np.int32
    cdt = _parity_dtype(ndim)

    def flat(ax):
        return _broadcast_sum([a * nst[j] for j, a in enumerate(ax)]).ravel()

    # (queries, + code, - code, step) per stage.
    anchors = flat([np.arange(0, n, stride, dtype=np.int64) for n in shape])
    stages = [(anchors, None, None, 0)]
    for s, ax, _, code, subs in _axial_levels(shape, levels, stride):
        F = flat(ax)
        if s > limit:
            stages += [(F[sel], None, None, 0) for sel in subs if len(sel)]
            continue
        over = _broadcast_sum(
            [(a + s >= n).astype(cdt) << cdt(j) for j, (a, n) in enumerate(zip(ax, shape))],
            cdt,
        ).ravel()
        code_p = code & ~over
        stages += [(F[sel], code_p[sel], code[sel], s) for sel in subs if len(sel)]
    geoms = []
    for idx, code_p, code_n, s in stages:
        g = _StageGeom(idx, code_p, code_n, s, ndim, statics, sdt, device)
        g.message_blocks = _build_message_blocks(g, M_TILE)
        geoms.append(g)
    _GEOM_CACHE[key] = geoms
    return geoms


class _ChunkGeoms:
    """Stage geometry of one chunk shape in a frame padded by a ``stride`` halo.

    ``geoms``: `_StageGeom` or ``None`` per stage; ``chain``: stage 0 + non-empty.
    """

    def __init__(self, chunk_shape, levels, stride, device, progress=None):
        self.chunk_shape = tuple(int(n) for n in chunk_shape)
        self.levels, self.stride = levels, stride
        self.halo = stride
        self.ndim = len(self.chunk_shape)
        self.padded_shape = tuple(n + 2 * stride for n in self.chunk_shape)
        self.n_padded = int(np.prod(self.padded_shape))
        self._offsets: dict = {}
        self._offsets_dev: dict = {}
        self._build(device, progress)

    def _finish(self, ref):
        ndim, stride = self.ndim, self.stride
        self.chain = [0] + [
            s for s in range(1, len(self.geoms)) if self.geoms[s] is not None
        ]

        # Interior cell i is compact row i + 1; row 0 is the dummy.
        pst = row_major_strides(self.padded_shape)
        self.interior_flat = _broadcast_sum(
            [(np.arange(n, dtype=np.int64) + stride) * pst[j]
             for j, n in enumerate(self.chunk_shape)]
        ).ravel()

        rc = np.stack(np.unravel_index(ref, self.padded_shape), 1) - stride
        outside = np.zeros(len(ref), bool)
        for k in range(ndim):
            outside |= (rc[:, k] < 0) | (rc[:, k] >= self.chunk_shape[k])
        self.ref_halo_flat = ref[outside].astype(np.int64)
        self.ref_halo_coords = rc[outside]

    def _build(self, device, progress):
        ndim, stride = self.ndim, self.stride
        shape = self.chunk_shape
        pst = row_major_strides(self.padded_shape)
        statics = _axial_line_statics(ndim, pst, device)
        sdt = np.int16 if min(stride, max(self.padded_shape)) < 2**15 else np.int32

        def lattice_flat(ax):
            return _broadcast_sum(
                [(a + stride) * pst[j] for j, a in enumerate(ax)]
            ).ravel()

        def tick(n):
            if progress is not None:
                progress(n)

        F = lattice_flat([np.arange(0, n, stride, dtype=np.int64) for n in shape])
        self.geoms = [
            _StageGeom(F, None, None, 0, ndim, statics, sdt, device) if len(F) else None
        ]
        tick(1)
        refs = []
        for s, ax, par, code, subs in _axial_levels(shape, self.levels, stride):
            F = lattice_flat(ax)
            for sel in subs:
                c = code[sel]
                self.geoms.append(
                    _StageGeom(F[sel], c, c, s, ndim, statics, sdt, device)
                    if len(sel)
                    else None
                )
            tick(len(subs))
            for a in range(ndim):
                hit = (par[a] == 1) & (ax[a] + s >= shape[a])
                if not hit.any():
                    continue
                sub = list(ax)
                sub[a] = ax[a][hit]
                refs.append(lattice_flat(sub) + s * pst[a])
        empty = n_stages(ndim, self.levels) - len(self.geoms)
        if empty:
            self.geoms += [None] * empty
            tick(empty)
        ref = np.unique(np.concatenate(refs)) if refs else np.zeros(0, np.int64)
        self._finish(ref)

    def stage_offsets_device(self, strides, device):
        """`stage_offsets` as int64 tensors on ``device``."""
        key = (tuple(int(s) for s in strides), str(device))
        hit = self._offsets_dev.get(key)
        if hit is None:
            hit = [
                None if o is None else torch.from_numpy(o).to(device)
                for o in self.stage_offsets(strides)
            ]
            self._offsets_dev[key] = hit
        return hit

    def stage_offsets(self, strides):
        """Per stage, int64 flat offsets from the chunk origin (``None`` if empty)."""
        key = tuple(int(s) for s in strides)
        off = self._offsets.get(key)
        if off is None:
            pst = row_major_strides(self.padded_shape)
            off = []
            for g in self.geoms:
                if g is None:
                    off.append(None)
                    continue
                rem = g.idx_np.astype(np.int64, copy=True)
                o = np.zeros(len(rem), np.int64)
                for k in range(self.ndim):
                    ck = rem // pst[k]
                    rem -= ck * pst[k]
                    o += (ck - self.halo) * key[k]
                off.append(o)
            self._offsets[key] = off
        return off


def build_chunk_geoms(chunk_shape, levels, stride, device=None, progress=None, cache=None):
    """`_ChunkGeoms` memoized in ``cache``; ``progress(n)`` gets stages done."""
    key = (tuple(int(n) for n in chunk_shape), levels, stride, str(device))
    hit = None if cache is None else cache.get(key)
    if hit is None:
        hit = _ChunkGeoms(chunk_shape, levels, stride, device, progress)
        if cache is not None:
            cache[key] = hit
    elif progress is not None:
        progress(len(hit.geoms))
    return hit


def chunk_halo_info(cg, origin, shape, edges, grid, coded):
    """``(halo_present, gflat)``: padded- and tensor-flat known halo cells."""
    ndim = len(shape)
    gc = cg.ref_halo_coords + np.asarray(origin, np.int64)
    shp = np.asarray(shape)
    inb = np.all((gc >= 0) & (gc < shp), axis=1)
    gci = gc[inb]
    chunk_ids = np.ravel_multi_index([gci[:, k] // edges[k] for k in range(ndim)], grid)
    lv = point_levels([gci[:, k] for k in range(ndim)], cg.levels, cg.stride)
    ok = np.asarray(coded)[chunk_ids] | (lv == 0)
    halo_present = cg.ref_halo_flat[inb][ok]
    gflat = np.ravel_multi_index([gci[ok][:, k] for k in range(ndim)], shape)
    return halo_present, gflat


def _build_remap(present, n_padded, device):
    """Padded-flat -> compact row: ``present[i]`` -> ``i + 1``, others -> 0."""
    if n_padded <= 1 << 24:
        table = np.zeros(n_padded, np.int64)
        table[present] = np.arange(1, len(present) + 1)
        tt = torch.from_numpy(table).to(device)
        return lambda flat: tt[flat]

    order = np.argsort(present, kind="stable")
    spres = torch.from_numpy(np.ascontiguousarray(present[order])).to(device)
    comp = torch.from_numpy((order + 1).astype(np.int64)).to(device)
    n = spres.numel()

    def remap(flat):
        if n == 0:
            return torch.zeros_like(flat)
        pos = torch.searchsorted(spres, flat).clamp_(max=n - 1)
        return torch.where(spres[pos] == flat, comp[pos], torch.zeros_like(flat))

    return remap


class _CompactGeom:
    """A `_StageGeom` remapped to compact rows."""

    __slots__ = (
        "cos",
        "query_idx",
        "idx_np",
        "M",
        "ndim",
        "message_blocks",
    )

    def __init__(self, base, query_idx, message_blocks):
        for name in ("cos", "idx_np", "M", "ndim"):
            setattr(self, name, getattr(base, name))
        self.query_idx = query_idx
        self.message_blocks = message_blocks


class CompactFrame:
    """Compact rows of one chunk: dummy row 0, interior, then usable halo.

    ``coded=None`` means no halo. Construction syncs the host once."""

    __slots__ = (
        "geoms",
        "n_interior",
        "n_compact",
        "halo_rows",
        "h_gflat",
    )

    def __init__(self, cg, origin, shape, edges, grid, coded, device, m_tile=M_TILE):
        if coded is None:
            halo_present = h_gflat = np.zeros(0, np.int64)
        else:
            halo_present, h_gflat = chunk_halo_info(
                cg, origin, shape, edges, grid, coded
            )
        self.n_interior = int(len(cg.interior_flat))
        present = np.concatenate([cg.interior_flat, halo_present])
        self.n_compact = 1 + len(present)
        remap = _build_remap(present, cg.n_padded, device)
        staged, counts = [], []
        for g in cg.geoms:
            if g is None:
                staged.append(None)
                continue
            ip, in_, dp, dn, vp, vn = g.lines(0, g.M)
            ip = remap(ip)
            in_ = remap(in_)
            vp = vp & (ip != 0)
            vn = vn & (in_ != 0)
            staged.append((ip, in_, dp, dn, vp, vn))
            counts.append(_tile_counts(vp, vn, m_tile))
        counts = torch.cat(counts, dim=1).cpu().numpy() if counts else None
        self.geoms = []
        t0 = 0
        for g, lines in zip(cg.geoms, staged):
            if g is None:
                self.geoms.append(None)
                continue
            nt = -(-g.M // m_tile)
            blocks = _message_blocks_from_lines(
                lines, g.cos, g.M, m_tile, counts[:, t0 : t0 + nt]
            )
            t0 += nt
            self.geoms.append(_CompactGeom(g, remap(g.query_idx), blocks))
        del staged
        self.halo_rows = slice(self.n_interior + 1, self.n_compact)
        self.h_gflat = h_gflat


def to_device_async(arr, device):
    """Non-blocking host-to-``device`` copy of a small array (``None``: CPU tensor)."""
    t = torch.from_numpy(np.ascontiguousarray(arr))
    if device is None:
        return t
    if torch.device(device).type != "cuda":
        return t.to(device)
    host = torch.empty(t.shape, dtype=t.dtype, pin_memory=True)
    host.copy_(t)
    return host.to(device, non_blocking=True)


_AXIAL_PLANS: dict = {}


class _AxialPlan:
    """Fused-forward schedule of one chunk shape, in `levels.stage_layouts` order.

    Blocks are product grids with one validity pattern, sorted by key
    ``sum_line (+valid + 2 * -valid) * 4**line`` (the fused embed relies on it).
    ``rows``: ``(n_blocks, 4 + 4 * ndim)`` int64; ``stages[i]``: ``(row0, n_blocks, M, s)``.
    """

    __slots__ = ("cshape", "n_points", "chain", "stages", "rows", "max_m")

    def __init__(self, cshape, levels, stride):
        self.cshape = tuple(int(n) for n in cshape)
        ndim = len(self.cshape)
        self.n_points = int(np.prod(self.cshape))
        rows, self.stages = [], []
        for si, lay in enumerate(stage_layouts(self.cshape, levels, stride)):
            if not lay.size:
                self.stages.append(None)
                continue
            s = 0 if si == 0 else int(lay.stride)
            blocks = []
            for cl in lay.classes:
                if not cl.size:
                    continue
                blocks += self._class_blocks(cl, s)
            blocks.sort(key=lambda kb: kb[0])
            row0, base = len(rows), 0
            for _, row, size in blocks:
                rows.append([base] + row)
                base += size
            if base != lay.size:
                raise AssertionError(f"stage {si}: blocks cover {base}/{lay.size}")
            self.stages.append((row0, len(rows) - row0, int(lay.size), s))
        self.rows = np.asarray(rows, np.int64).reshape(len(rows), 4 + 4 * ndim)
        self.chain = [0] + [
            si for si in range(1, len(self.stages)) if self.stages[si] is not None
        ]
        self.max_m = max((st[2] for st in self.stages if st is not None), default=0)

    def _class_blocks(self, cl, s):
        ndim = len(self.cshape)
        odd = [j for j, par in enumerate(cl.parity) if par]
        code = sum(1 << j for j in odd)
        tail = [
            j for j in odd
            if s and cl.starts[j] + cl.step * (cl.sizes[j] - 1) + s >= self.cshape[j]
        ]  # fmt: skip
        out = []
        for hits in itertools.product((False, True), repeat=len(tail)):
            lo = [0] * ndim
            cnt = [int(n) for n in cl.sizes]
            for j, hit in zip(tail, hits):
                if hit:
                    lo[j], cnt[j] = cnt[j] - 1, 1
                else:
                    cnt[j] -= 1
            if not all(cnt):
                continue
            hit_axes = {j for j, hit in zip(tail, hits) if hit}
            key = 0
            for j in odd:  # line ndim-1-j: + valid (1) and - valid (2)
                key += ((0 if j in hit_axes else 1) + 2) * 4 ** (ndim - 1 - j)
            div = [1] * ndim
            for j in range(ndim - 2, -1, -1):
                div[j] = div[j + 1] * cnt[j + 1]
            offset = int(cl.offset) + sum(lo[j] * int(cl.strides[j]) for j in range(ndim))
            row = [int(cl.step), offset, code]
            for j in range(ndim):
                row += [
                    int(cl.starts[j]) + int(cl.step) * lo[j], cnt[j], div[j],
                    int(cl.strides[j]),
                ]  # fmt: skip
            out.append((key, row, int(np.prod(cnt))))
        return out

    def descriptor(self, tensor_shape) -> np.ndarray:
        """int64 ``[chunk strides | chunk extents | tensor strides | rows]``."""
        return np.concatenate(
            [
                row_major_strides(self.cshape),
                np.asarray(self.cshape, np.int64),
                row_major_strides(tensor_shape),
                self.rows.ravel(),
            ]
        ).astype(np.int64)


def axial_plan(cshape, levels, stride) -> _AxialPlan:
    key = (tuple(int(n) for n in cshape), int(levels), int(stride))
    hit = _AXIAL_PLANS.get(key)
    if hit is None:
        if len(_AXIAL_PLANS) >= 256:
            _AXIAL_PLANS.clear()
        hit = _AXIAL_PLANS[key] = _AxialPlan(*key)
    return hit
