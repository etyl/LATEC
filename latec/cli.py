"""``latec``: command line for the GNN codec (``latec.GNNCodec``).

    latec compress field.npy field.latec --eb 1e-3 --rel
    latec decompress field.latec field.npy
    latec eval field.npy --eb 1e-3 --rel
"""

from __future__ import annotations

import argparse
import math
import pickle
import time
from pathlib import Path

import numpy as np

from . import GNNCodec
from .gnn.model import DEFAULT_MODEL, MODELS, file_sha256, model_path
from .gnn.stream import read_header
from .quantizer import DEFAULT_RADIUS


def load_field(path: str) -> np.ndarray:
    """A field from a .npy file (memory-mapped) or a single-tensor .pt/.pth."""
    if path.endswith(".npy"):
        return np.load(path, mmap_mode="r")
    if path.endswith((".pt", ".pth")):
        import torch

        try:
            obj = torch.load(path, map_location="cpu", weights_only=True)
        except (pickle.UnpicklingError, RuntimeError, EOFError) as exc:
            raise ValueError(
                f"{path} is not a weights-only torch file ({type(exc).__name__})"
            ) from exc
        if not isinstance(obj, torch.Tensor):
            raise ValueError(
                f"{path} holds {type(obj).__name__}, expected a single tensor"
            )
        return obj.detach().numpy()
    raise ValueError(f"unsupported input {path}: use .npy, .pt or .pth")


def data_span(x: np.ndarray) -> float:
    """``max - min`` of float32-rounded extremes (1 if constant), as the codec measures it."""
    with np.errstate(over="ignore"):
        lo, hi = float(np.float32(x.min())), float(np.float32(x.max()))
    if not (math.isfinite(lo) and math.isfinite(hi)):
        raise ValueError(
            "input must be finite and within the float32 range "
            "(found NaN, Inf or |x| > 3.4e38)"
        )
    span = hi - lo
    return span if span > 0 else 1.0


def relative_bound(x: np.ndarray, args) -> tuple[float, float]:
    """``(relative bound for GNNCodec, absolute bound it guarantees)``."""
    if not (math.isfinite(args.eb) and args.eb > 0):
        raise ValueError("--eb must be a finite number > 0")
    span = data_span(x)
    if args.rel:
        return args.eb, args.eb * span
    rel = args.eb / span
    while rel * span > args.eb:
        rel = math.nextafter(rel, 0.0)
    return rel, args.eb


def codec_for(args, device: str | None = None, model: str | None = None) -> GNNCodec:
    if device is None and args.device != "auto":
        device = args.device
    return GNNCodec(model or args.model or DEFAULT_MODEL, device)


def stream_model(stream: bytes) -> str:
    """The shipped model whose checkpoint hash the stream records."""
    want = read_header(stream).get("checkpoint_hash")
    for name in MODELS:
        if file_sha256(model_path(name))[:16].hex() == want:
            return name
    raise ValueError(
        "the stream was coded with a model that is not shipped with latec: "
        "pass its checkpoint with --model"
    )


def decode_device(stream: bytes, args) -> str | None:
    """``--device``; for auto, an eager-forward stream's encoder device, else None."""
    if args.device != "auto":
        return args.device
    meta = read_header(stream)
    if meta.get("fwd") == "eager" and meta.get("dev") in ("cpu", "cuda"):
        return meta["dev"]
    return None


def compress_field(x: np.ndarray, args) -> tuple[bytes, float, float]:
    """``(stream, absolute bound, seconds)``."""
    rel, bound = relative_bound(x, args)
    codec = codec_for(args)
    t0 = time.perf_counter()
    stream = codec.compress(
        x,
        rel,
        levels=args.levels,
        radius=args.radius,
        eb_ratio=args.eb_ratio,
        chunk_size=args.chunk_size,
    )
    return stream, bound, time.perf_counter() - t0


def size_line(x: np.ndarray, stream: bytes) -> str:
    return (
        f"{x.nbytes} -> {len(stream)} bytes (ratio {x.nbytes / len(stream):.2f}, "
        f"{8 * len(stream) / x.size:.3f} bits/value)"
    )


def cmd_compress(args):
    x = load_field(args.input)
    stream, _bound, t = compress_field(x, args)
    Path(args.output).write_bytes(stream)
    print(f"{args.input} {x.shape} {x.dtype}: {size_line(x, stream)} in {t:.2f}s")


def cmd_decompress(args):
    stream = Path(args.input).read_bytes()
    model = args.model or stream_model(stream)
    codec = codec_for(args, decode_device(stream, args), model)
    t0 = time.perf_counter()
    out = codec.uncompress(stream).numpy()
    t = time.perf_counter() - t0
    np.save(args.output, out)
    print(f"{args.input} -> {args.output} {out.shape} {out.dtype} in {t:.2f}s")


def cmd_eval(args):
    x = load_field(args.input)
    stream, bound, t_comp = compress_field(x, args)
    t0 = time.perf_counter()
    rec = codec_for(args).uncompress(stream).numpy()
    t_dec = time.perf_counter() - t0
    err = np.abs(rec.astype(np.float64) - np.asarray(x, np.float64))
    max_err = float(err.max())
    mse = float(np.mean(err**2))
    span = float(x.max()) - float(x.min())
    psnr = 10 * math.log10(span**2 / mse) if mse > 0 and span > 0 else math.inf
    ok = max_err <= bound
    print(f"{args.input} {x.shape} {x.dtype}, bound {bound:.6g}")
    print(f"  size:     {size_line(x, stream)}")
    print(f"  max err:  {max_err:.6g} ({'within' if ok else 'ABOVE'} the bound)")
    print(f"  PSNR:     {psnr:.2f} dB")
    print(f"  time:     compress {t_comp:.2f}s, decompress {t_dec:.2f}s")
    if not ok:
        raise SystemExit(1)


def chunk_size_arg(text: str) -> int | tuple[int, ...]:
    """``64`` or a per-axis ``64,64,32``."""
    parts = [int(p) for p in text.split(",")]
    return parts[0] if len(parts) == 1 else tuple(parts)


def levels_arg(text: str) -> int | str:
    return text if text == "auto" else int(text)


def add_codec_args(ap, encode: bool):
    default = "the stream's model" if not encode else "the default model"
    ap.add_argument(
        "--model",
        default=None,
        help=f"shipped model ({', '.join(MODELS)}) or a checkpoint "
        f"file (default: {default})",
    )
    ap.add_argument(
        "--device",
        choices=("auto", "cuda", "cpu"),
        default="auto",
        help="auto: cuda when available (decompress: the device type that coded "
        "an eager-forward stream)",
    )
    if not encode:
        return
    ap.add_argument(
        "--eb", type=float, required=True, help="error bound, absolute unless --rel"
    )
    ap.add_argument(
        "--rel",
        action="store_true",
        help="--eb is a fraction of the data range (max - min)",
    )
    ap.add_argument(
        "--eb-ratio",
        type=float,
        default=None,
        help="coarsest-level bound factor in (0, 1]; default: from the data",
    )
    ap.add_argument(
        "--chunk-size",
        type=chunk_size_arg,
        default=None,
        help="chunk edge, or per-axis edges a,b,c (default: auto)",
    )
    ap.add_argument(
        "--levels",
        type=levels_arg,
        default="auto",
        help="dyadic levels (default: auto, from the rank)",
    )
    ap.add_argument(
        "--radius", type=int, default=DEFAULT_RADIUS, help="quantizer radius"
    )


def main(argv=None):
    ap = argparse.ArgumentParser(
        prog="latec",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("compress", help="compress a field (.npy/.pt) to a stream")
    p.add_argument("input")
    p.add_argument("output")
    add_codec_args(p, encode=True)
    p.set_defaults(fn=cmd_compress)

    p = sub.add_parser("decompress", help="decompress a stream to a .npy field")
    p.add_argument("input")
    p.add_argument("output")
    add_codec_args(p, encode=False)
    p.set_defaults(fn=cmd_decompress)

    p = sub.add_parser("eval", help="in-memory round trip: size, error and time")
    p.add_argument("input")
    add_codec_args(p, encode=True)
    p.set_defaults(fn=cmd_eval)

    args = ap.parse_args(argv)
    try:
        args.fn(args)
    except (
        OSError,
        ValueError,
        TypeError,
        RuntimeError,
        pickle.UnpicklingError,
    ) as exc:
        raise SystemExit(f"latec {args.cmd}: {exc}") from exc


if __name__ == "__main__":
    main()
