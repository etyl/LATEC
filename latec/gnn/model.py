"""GNN predictor model, its eager stage step and versioned checkpoints."""

from __future__ import annotations

import hashlib
import pickle
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


CKPT_VERSION = 7


def build_model(d: int = 32):
    """Axial GNN of width ``d``; predicts ``(mu, log_b)`` (log2 Laplace scale)."""
    assert d % 2 == 0, "d must be even for the paired axis embeddings"
    n_states = 3  # signed cosines {-1, 0, +1}
    h = 2 * d
    ds = max(1, d // 4)
    de = d + ds

    class InitEmbed(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = _mlp([1, d, d])

        def forward(self, v):  # v: (..., 1) normalized value
            return self.net(v)

    class DirState(nn.Module):
        """Row = sign(sign * cos(line, axis)) + 1: 0 (< 0), 1 (== 0), 2 (> 0)."""

        def __init__(self):
            super().__init__()
            self.table = nn.Parameter(torch.randn(n_states, ds) * ds**-0.5)

        def _index(self, cos, sign):
            # fp32 sign: same index under fp16.
            return (torch.sign(sign * cos.float()) + 1).long()

        def line_states(self, cos, dtype):
            """``(L, K, ds)`` rows for the ``+`` and ``-`` sides, in ``dtype``."""
            return (
                self.table[self._index(cos, 1.0)].to(dtype),
                self.table[self._index(cos, -1.0)].to(dtype),
            )

    class DirEmbed(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = _mlp([de + 2, h, d])

        def forward(self, e, sign, logd):  # one neighbour + (sign, log2 dist)
            w = self.net[0].weight  # (h, de+2)
            x = F.linear(e, w[:, :de], self.net[0].bias) + F.linear(
                torch.cat([sign, logd], -1), w[:, de:]
            )
            for layer in self.net[1:]:
                x = layer(x)
            return x

    class BiDirEmbed(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = _mlp([2 * de + 2, h, d])

        def forward(self, e_neg, e_pos, logd_neg, logd_pos):
            w = self.net[0].weight  # (h, 2de+2)
            x = (
                F.linear(e_neg, w[:, :de])
                + F.linear(e_pos, w[:, de : 2 * de], self.net[0].bias)
                + F.linear(torch.cat([logd_neg, logd_pos], -1), w[:, 2 * de :])
            )
            for layer in self.net[1:]:
                x = layer(x)
            return x

    class AttnPool(nn.Module):
        def __init__(self):
            super().__init__()
            self.wk = _mlp([d, d, 1])
            self.wv = nn.Linear(d, d)
            self.null_k = nn.Parameter(torch.randn(()) * d**-0.5)
            self.null_v = nn.Parameter(torch.zeros(d))

        def forward(self, msgs, invalid=None):
            # msgs: (L, B, N, d); invalid: (L, N) bool, None = all valid.
            L, B, N, dd = msgs.shape
            direct = (
                not torch.is_grad_enabled()
                and msgs.dtype == self.null_v.dtype
                and msgs.is_contiguous()
                and not torch.is_autocast_enabled(msgs.device.type)
            )
            if direct:
                v = msgs.new_empty(L + 1, B, N, dd)
                torch.mm(msgs.view(-1, dd), self.wv.weight.t(), out=v[:L].view(-1, dd))
                v[:L].add_(self.wv.bias)
                v[L] = self.null_v
            else:
                v = self.wv(msgs)
            scale = self.wv.in_features**-0.5
            scores = self.wk(msgs).squeeze(-1) * scale  # (L, B, N)
            if invalid is not None:
                scores = scores.masked_fill(invalid[:, None, :], float("-inf"))
            sn = self.null_k * scale
            scores = torch.cat([scores, sn.expand(1, B, N)], dim=0)
            if not direct:
                v = torch.cat([v, self.null_v.expand(1, B, N, dd)], dim=0)
            w = torch.softmax(scores.float(), dim=0).to(v.dtype)  # (L+1, B, N)
            return (w.unsqueeze(-1) * v).sum(0)  # (B, N, d)

    class PredHead(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = _mlp([d + 1, h, 2])
            with torch.no_grad():
                self.net[-1].bias[1] = 8.0

        def forward(self, e, eb):
            B, M, _ = e.shape
            if isinstance(eb, (int, float)):
                eb = torch.full((1,), float(eb), dtype=e.dtype, device=e.device)
            else:
                eb = torch.as_tensor(eb, dtype=e.dtype, device=e.device).reshape(-1)
            if eb.numel() == 1:
                eb = eb.expand(B)
            elif eb.numel() != B:
                raise ValueError(f"eb has {eb.numel()} entries for batch {B}")
            log_eb = torch.log2(eb.clamp_min(torch.finfo(e.dtype).tiny))
            cond = log_eb.view(B, 1, 1).expand(B, M, 1)
            out = self.net(torch.cat([e, cond], dim=-1))
            mu = torch.sigmoid(out[..., 0])
            delta = out[..., 1].clamp(-4.0, 12.0)
            log_b = log_eb.view(B, 1) + delta
            return mu, log_b

    class MixEmbed(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = _mlp([2 * d, h, d])

        def forward(self, ctx, value_emb):  # (B, N, d), (B, N, d) -> (B, N, d)
            dev = ctx.device.type
            if dev == "cuda" and torch.is_autocast_enabled(dev):
                dt = torch.get_autocast_dtype(dev)
                return self.net(torch.cat([ctx.to(dt), value_emb.to(dt)], dim=-1))
            return self.net(torch.cat([ctx, value_emb], dim=-1))

    class GNN(nn.Module):
        def __init__(self):
            super().__init__()
            self.d = d
            self.init = InitEmbed()
            self.dir_state = DirState()
            self.dir = DirEmbed()
            self.bidir = BiDirEmbed()
            self.line_pool = AttnPool()
            self.axis_pool = AttnPool()
            self.head = PredHead()
            self.mix = MixEmbed()

        def _line_messages(self, E, block, states=None):
            """E (B, rows, K, d) -> msgs (L, B, m, K, d) (dead pairs 0), valid (L, m)."""
            B = E.shape[0]
            K, d = E.shape[2], self.d
            L, m, Nl = block.L, block.M, block.n_live
            if not Nl:
                msg = E.new_zeros(B, L, m, K, d)
                return (msg.permute(1, 0, 2, 3, 4).contiguous(), block.valid)
            if states is None:
                states = self.dir_state.line_states(block.line_cos, E.dtype)
            aux = _block_aux(block, E.dtype)
            lp, lnn = aux["lp"], aux["lnn"]
            line_of = block.line_of
            sp_rows = states[0][line_of].unsqueeze(0)  # (1, Nl, K, ds)
            sn_rows = states[1][line_of].unsqueeze(0)
            ep = torch.cat([E[:, block.ip], sp_rows.expand(B, -1, -1, -1)], -1)
            en = torch.cat([E[:, block.in_], sn_rows.expand(B, -1, -1, -1)], -1)
            lp_e = lp.view(1, Nl, 1, 1).expand(B, Nl, K, 1)
            lnn_e = lnn.view(1, Nl, 1, 1).expand(B, Nl, K, 1)
            msg_live = self.bidir(en, ep, lnn_e, lp_e)  # (B, Nl, K, d)
            if block.n_side:
                s_idx = block.side_idx
                ns = block.n_side
                vpo = aux["vpo"]  # (1, ns, 1, 1)
                e_side = torch.where(vpo, ep[:, s_idx], en[:, s_idx])
                sign = aux["sign"].expand(B, ns, K, 1)
                logd_s = aux["logd_side"].expand(B, ns, K, 1)
                msg_live[:, s_idx] = self.dir(e_side, sign, logd_s).to(
                    msg_live.dtype
                )
            msg = E.new_zeros(B, L * m, K, d, dtype=msg_live.dtype)
            msg[:, block.live_idx] = msg_live
            msg = msg.reshape(B, L, m, K, d)
            return (msg.permute(1, 0, 2, 3, 4).contiguous(), block.valid)

        def _embed_block(self, E, block, states=None):
            msgs, valid = self._line_messages(E, block, states)  # (L,B,m,K,d),(L,m)
            L, B, m, K, _ = msgs.shape
            flat = msgs.reshape(L, B, m * K, self.d)
            invalid = _block_pool_mask(block, valid, K)  # (L, m*K)
            ctx = self.line_pool(flat, invalid)  # (B, m*K, d)
            return ctx.reshape(B, m, K, self.d)  # (B, m, ndim, d)

        def embed(self, E, geom):
            """Per-axis contexts (B, M, ndim, d) at geom's query points."""
            M = geom.M
            blocks = geom.message_blocks
            states = (
                self.dir_state.line_states(blocks[0].line_cos, E.dtype)
                if any(b.n_live for b in blocks)
                else None
            )
            if len(blocks) == 1:
                return self._embed_block(E, blocks[0], states)
            ctx = None
            m0 = 0
            for block in blocks:
                part = self._embed_block(E, block, states)
                if ctx is None:
                    ctx = part.new_empty(E.shape[0], M, geom.ndim, self.d)
                ctx[:, m0 : m0 + block.M] = part
                m0 += block.M
            return ctx

        def finalize(self, ctx, self_val):
            """Finalized embedding (B, M, ndim, d); ``self_val`` (B, M) normalized."""
            if ctx.dim() != 4:
                raise ValueError(
                    f"finalize requires axial context (B, M, ndim, d), got "
                    f"shape {tuple(ctx.shape)}"
                )
            value_emb = self.init(self_val.unsqueeze(-1)).unsqueeze(2)
            return self.mix(ctx, value_emb.expand_as(ctx))

        def head_of(self, ctx, eb):
            """``(mu, log_b)`` (B, M); always fp32."""
            with torch.autocast(device_type=ctx.device.type, enabled=False):
                ctx = ctx.float()
                msgs = ctx.permute(2, 0, 1, 3).contiguous()  # (ndim, B, M, d)
                return self.head(self.axis_pool(msgs), eb)

    return GNN()


def _mlp(sizes):
    layers = []
    for a, b in zip(sizes[:-1], sizes[1:]):
        layers += [nn.Linear(a, b), nn.GELU()]
    layers.pop()
    return nn.Sequential(*layers)


def _block_aux(block, dtype):
    aux = getattr(block, "aux", None)
    hit = None if aux is None else aux.get(dtype)
    if hit is not None:
        return hit
    lp = block.logdp.to(dtype)
    lnn = block.logdn.to(dtype)
    hit = {"lp": lp, "lnn": lnn}
    if block.n_side:
        s_idx = block.side_idx
        ns = block.n_side
        vpo = block.side_positive.view(1, ns, 1, 1)
        one = lp.new_ones(())
        hit["vpo"] = vpo
        hit["sign"] = torch.where(vpo, one, -one)
        hit["logd_side"] = torch.where(
            vpo, lp[s_idx].view(1, ns, 1, 1), lnn[s_idx].view(1, ns, 1, 1)
        )
    if aux is not None:
        aux[dtype] = hit
    return hit


def _block_pool_mask(block, valid, K):
    aux = getattr(block, "aux", None)
    key = ("pool", K)
    hit = None if aux is None else aux.get(key)
    if hit is None:
        hit = ~valid.repeat_interleave(K, dim=1)  # (L, m*K)
        if aux is not None:
            aux[key] = hit
    return hit


def stage_forward(
    model, E, geom_prev, geom_head, finalize_vals, finalize_ctx=None, eb=0.01
):
    """Finalize the previous stage into ``E`` (in place), then predict this one.

    Returns ``((mu, log_b), E, head_ctx)``; pass ``head_ctx`` as the next
    ``finalize_ctx`` without keeping a reference."""
    if geom_prev is not None and geom_prev.M:
        ctx = finalize_ctx if finalize_ctx is not None else model.embed(E, geom_prev)
        finalize_ctx = None
        finalized = model.finalize(ctx, finalize_vals).to(E.dtype)
        del ctx
        E.index_copy_(1, geom_prev.query_idx, finalized)
    head_ctx = model.embed(E, geom_head)
    return model.head_of(head_ctx, eb), E, head_ctx


def value_halo_embed(model, vals, ndim):
    """Halo embedding: ``vals`` (B, H) normalized -> (B, H, ndim, d)."""
    ve = model.init(vals.unsqueeze(-1))
    return ve.unsqueeze(2).expand(*ve.shape[:-1], ndim, ve.shape[-1])


def file_sha256(path) -> bytes:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.digest()


_PACKAGE = Path(__file__).resolve().parents[1]
MODELS_DIR = next(
    (d for d in (_PACKAGE / "checkpoints", _PACKAGE.parent / "checkpoints") if d.is_dir()),
    _PACKAGE.parent / "checkpoints",
)
MODELS = ("default", "fast")
DEFAULT_MODEL = "default"


def model_path(model: str | Path) -> Path:
    """Checkpoint file of a shipped model name (``MODELS``) or a path."""
    path = MODELS_DIR / f"{model}.pt" if model in MODELS else Path(model)
    if not path.is_file():
        raise FileNotFoundError(
            f"GNN checkpoint not found: {path} (shipped models: {', '.join(MODELS)})"
        )
    return path


_MODEL_CACHE: dict = {}


def load_model(checkpoint_path, device):
    """Cached, shared inference model on ``device``: treat it as immutable.

    Raises ValueError unless the file is a weights-only ``CKPT_VERSION`` checkpoint."""
    path = Path(checkpoint_path).resolve()
    stat = path.stat()
    key = (str(path), stat.st_mtime_ns, stat.st_size, str(device))
    hit = _MODEL_CACHE.get(key)
    if hit is not None:
        return hit
    for k in [k for k in _MODEL_CACHE if k[0] == key[0] and k[3] == key[3]]:
        del _MODEL_CACHE[k]

    try:
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
    except (pickle.UnpicklingError, RuntimeError, EOFError) as exc:
        # Never retry with weights_only=False.
        raise ValueError(
            f"{path.name} is not a LATEC checkpoint (unreadable as a weights-only "
            f"torch file: {type(exc).__name__})"
        ) from exc
    if not isinstance(ckpt, dict):
        raise ValueError(
            f"{path.name} is not a LATEC checkpoint (holds a "
            f"{type(ckpt).__name__}, not a checkpoint dict)"
        )
    version = ckpt.get("version")
    if version != CKPT_VERSION:
        raise ValueError(
            f"GNN checkpoint format v{CKPT_VERSION} is required, {path.name} "
            f"has version {version!r}. Retrain with scripts/train_gnn.py."
        )
    agg_level = ckpt.get("agg_level", 1)
    if agg_level != 1:
        raise ValueError(
            f"{path.name} was trained with agg_level={agg_level}; only "
            f"agg_level 1 (axis-aligned lines) is supported. Retrain with "
            f"scripts/train_gnn.py."
        )
    missing = [k for k in ("d", "state_dict") if k not in ckpt]
    if missing:
        raise ValueError(f"{path.name} is not a LATEC checkpoint (missing {missing})")
    model = build_model(int(ckpt["d"])).eval()
    model.load_state_dict(ckpt["state_dict"])
    del ckpt
    model.to(device)
    _MODEL_CACHE[key] = model
    return model
