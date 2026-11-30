"""Benchmark the GNN codec: time, memory, rate and error bound, and check
bit-exactness against another version of the code.

    python scripts/bench.py                          # 3-D and 5-D 512 MiB fields, ~1 bpv at eb 1e-4
    python scripts/bench.py --input field.npy --eb 1e-4
    python scripts/bench.py --ref HEAD~1             # A/B against a git ref (temporary worktree)
    python scripts/bench.py --ref ../LATEC_main      # A/B against another checkout
    python scripts/bench.py --save run.json          # later: --compare run.json

Each measurement runs in a fresh worker process that imports ``latec`` from
the tree under test, in interleaved rounds to cancel drift.
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import hashlib
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / ".cache" / "bench"
# name: (shape, spectral slope). 2d-6d are 512 MiB float32 fields whose
# slope puts the default model near 1 bpv at eb 1e-4 (RTX 5070 sweep: 2d 1.02,
# 3d 0.99, 4d 1.00, 5d 1.03, 6d 0.98 bpv).
CASES = {
    "2d": ((16384, 8192), 4.095),
    "3d": ((512, 512, 512), 6.11),
    "4d": ((128, 128, 128, 64), 8.40),
    "5d": ((64, 64, 32, 32, 32), 10.5),
    "6d": ((32, 32, 32, 16, 16, 16), 23.0),
    "small": ((64, 64, 64), 4.5),  # quick smoke run
}
METRICS = ("t_comp", "t_dec", "vram_comp", "vram_dec", "rss_comp", "rss_dec")


# ----------------------------------------------------------------------------
# Inputs


def make_field(shape, seed=0, slope=4.5):
    """Power-law Gaussian random field (spectral slope ``slope``), unit std.
    Deterministic in ``seed``."""
    rng = np.random.default_rng(seed)
    axes = list(range(len(shape)))
    F = np.fft.rfftn(rng.standard_normal(shape, dtype=np.float32), axes=axes)
    k2 = None
    for i, n in enumerate(shape):
        k = (np.fft.rfftfreq(n) if i == len(shape) - 1 else np.fft.fftfreq(n)).astype(np.float32)
        k = k.reshape([-1 if j == i else 1 for j in axes]) ** 2
        k2 = k if k2 is None else k2 + k
    # Scale k2 so its smallest nonzero entry is ~1: a constant (removed by the
    # std normalization) that keeps k2 ** (-slope / 4) inside float32.
    k2 *= np.float32(max(shape) ** 2)
    k2.flat[0] = 1.0
    F *= k2 ** np.float32(-slope / 4)
    F.flat[0] = 0
    del k2
    f = np.fft.irfftn(F, s=shape, axes=axes).astype(np.float32)
    del F
    f /= f.std() + 1e-12
    return np.ascontiguousarray(f)


def case_file(case: str) -> Path:
    shape, slope = CASES[case]
    path = CACHE / f"{case}_{'x'.join(map(str, shape))}_s{slope:g}.npy"
    if not path.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp.npy")
        np.save(tmp, make_field(shape, slope=slope))
        os.replace(tmp, path)
    return path


# ----------------------------------------------------------------------------
# Worker: runs in a subprocess with the tree under test first on sys.path


class PeakRSS:
    """Peak process RSS over a ``with`` body (psutil, 5 ms sampling); ``growth``
    is the peak above the RSS at entry, ``None`` without psutil."""

    def __init__(self):
        try:
            import psutil
        except ImportError:
            self._proc = None
        else:
            self._proc = psutil.Process(os.getpid())
        self.growth = None

    def _loop(self):
        while not self._stop.is_set():
            self.peak = max(self.peak, self._proc.memory_info().rss)
            self._stop.wait(0.005)

    def __enter__(self):
        if self._proc is not None:
            self.peak = self.base = self._proc.memory_info().rss
            self._stop = threading.Event()
            self._thread = threading.Thread(target=self._loop, daemon=True)
            self._thread.start()
        return self

    def __exit__(self, *exc):
        if self._proc is not None:
            self._stop.set()
            self._thread.join()
            self.peak = max(self.peak, self._proc.memory_info().rss)
            self.growth = (self.peak - self.base) / 2**20


def split_stream(stream: bytes):
    """(header dict, payload) of a GNN stream: the ``<8sII`` prefix (magic,
    version, header length) and JSON header stripped."""
    magic, version, n = struct.unpack_from("<8sII", stream, 0)
    if magic != b"LATECGNN":
        return {}, stream
    start = struct.calcsize("<8sII")
    header = json.loads(stream[start:start + n])
    header["_version"] = version
    return header, stream[start + n:]


def sha(b) -> str:
    return hashlib.sha256(b).hexdigest()[:16]


def worker(spec: dict) -> None:
    """Measure every field of ``spec`` in this process: one warm-up
    round trip, then ``reps`` timed compress / decompress calls (CUDA
    synchronized), the peak VRAM above the call's starting allocation, the
    peak RSS growth (psutil, sampled every 5 ms) and the strict bound check
    ``max|x_hat - x| <= eb * (max - min)``."""
    tree = Path(spec["tree"]).resolve()
    sys.path.insert(0, str(tree))
    import torch

    import latec

    if not Path(latec.__file__).resolve().is_relative_to(tree):
        raise SystemExit(f"imported {latec.__file__}, not latec from {tree}")
    try:
        from latec import GNNCodec
    except ImportError:  # trees from before the codec rename
        from latec.gnn_codec import GNNCompressorCodec as GNNCodec

    device = spec["device"]
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    cuda = device.startswith("cuda")
    sync = torch.cuda.synchronize if cuda else (lambda: None)
    codec = GNNCodec(spec["ckpt"], device)
    eb, results = spec["eb"], {}
    for name, path in spec["fields"]:
        x = np.load(path)
        span = float(x.max()) - float(x.min())
        s = codec.compress(x, eb)  # warm-up: kernels, geometry, caches
        y = codec.uncompress(s)
        sync()
        m = {k: [] for k in METRICS}
        for _ in range(spec["reps"]):
            for op in ("comp", "dec"):
                if op == "dec":
                    y = None  # measure the decode's own output allocation
                gc.collect()
                sync()
                if cuda:
                    torch.cuda.reset_peak_memory_stats()
                    v0 = torch.cuda.memory_allocated()
                with PeakRSS() as rss:
                    t0 = time.perf_counter()
                    if op == "comp":
                        s = codec.compress(x, eb)
                    else:
                        y = codec.uncompress(s)
                    sync()
                    m["t_" + op].append(time.perf_counter() - t0)
                m["rss_" + op].append(rss.growth)
                m["vram_" + op].append(
                    (torch.cuda.max_memory_allocated() - v0) / 2**20 if cuda else None)
        y = y.detach().cpu().numpy() if torch.is_tensor(y) else np.asarray(y)
        err = float(np.abs(y.astype(np.float64) - x.astype(np.float64)).max())
        header, payload = split_stream(bytes(s))
        results[name] = dict(
            shape=list(x.shape), dtype=str(x.dtype), device=device, bytes=len(s),
            bpv=8 * len(s) / x.size, ratio=x.nbytes / len(s),
            err_eb=err / (eb * span) if span else 0.0, ok=err <= eb * span,
            sha_stream=sha(bytes(s)), sha_payload=sha(payload),
            sha_dec=sha(y.tobytes()) + f"/{y.dtype}/{'x'.join(map(str, y.shape))}",
            header=header, **m)
        del s, y, x
    Path(spec["out"]).write_text(json.dumps(results))


# ----------------------------------------------------------------------------
# Driver


@contextlib.contextmanager
def ref_tree(ref: str):
    """A directory as is, or a git ref checked out in a temporary detached
    worktree (removed on exit)."""
    if Path(ref).is_dir():
        yield Path(ref).resolve()
        return
    tmp = Path(tempfile.mkdtemp(prefix="latec-bench-"))
    tree = tmp / "tree"
    git = ["git", "-C", str(ROOT)]
    try:
        if subprocess.run(git + ["worktree", "add", "--detach", "-q", str(tree), ref]).returncode:
            raise SystemExit(f"--ref {ref}: not a directory or a git ref")
        yield tree
    finally:
        # Only this worktree: quiet, since after a failed add there is none.
        subprocess.run(git + ["worktree", "remove", "--force", str(tree)],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        shutil.rmtree(tmp, ignore_errors=True)


def describe(tree: Path) -> str:
    def git(*a):
        r = subprocess.run(["git", "-C", str(tree), *a], capture_output=True, text=True)
        return r.stdout.strip() if r.returncode == 0 else ""

    rev = git("rev-parse", "--short", "HEAD") or "?"
    return rev + ("+dirty" if git("status", "--porcelain", "--untracked-files=no") else "")


def model_file(tree: Path, model: str) -> Path:
    """The checkpoint file of ``model`` in ``tree``: a shipped model name
    (``checkpoints/<name>.pt``; older trees named them
    ``v7-d64-1agg.pt`` and ``v7-d32-1agg.pt``) or a path."""
    old = {"default": "v7-d64-1agg.pt", "fast": "v7-d32-1agg.pt"}.get(model, "")
    for path in (tree / "checkpoints" / f"{model}.pt",
                 tree / "checkpoints" / old, Path(model)):
        if path.is_file():
            return path.resolve()
    raise SystemExit(f"model {model!r} not found in {tree}")


def run_worker(tree: Path, ckpt: Path, args, fields, tmp: Path) -> dict:
    spec = dict(tree=str(tree), ckpt=str(ckpt), device=args.device, eb=args.eb,
                reps=args.reps, fields=fields, out=str(tmp / "out.json"))
    (tmp / "spec.json").write_text(json.dumps(spec))
    r = subprocess.run([sys.executable, __file__, "--worker", str(tmp / "spec.json")],
                       cwd=tree, capture_output=True, text=True)
    if r.returncode != 0:
        sys.stderr.write(r.stdout[-4000:] + r.stderr[-4000:])
        raise SystemExit(f"worker failed on {tree}")
    return json.loads((tmp / "out.json").read_text())


def aggregate(rounds: list[dict]) -> dict:
    """Pool the reps of every round: median and min times, median peaks."""
    out = {}
    for key, first in rounds[0].items():
        rec = {k: v for k, v in first.items() if k not in METRICS}
        rec["consistent"] = all(r[key]["sha_stream"] == first["sha_stream"] for r in rounds)
        for k in METRICS:
            vals = [v for r in rounds for v in r[key][k] if v is not None]
            rec[k] = float(np.median(vals)) if vals else None
            if k.startswith("t_"):
                rec[k + "_min"] = min(vals)
        out[key] = rec
    return out


def fmt(v, spec=".3f"):
    return "-" if v is None else format(v, spec)


def mibs(r: dict, k: str) -> str:
    """Input-field throughput in MiB/s for the time ``r[k]``."""
    mib = np.prod(r["shape"]) * np.dtype(r["dtype"]).itemsize / 2**20
    return fmt(mib / r[k] if r[k] else None, ".1f")


def print_results(res: dict) -> None:
    print(f"{'case':10} {'shape':16} {'bytes':>10} {'bpv':>7} {'ratio':>7} {'err/eb':>7}"
          f" {'comp s med/min':>15} {'MiB/s':>7} {'dec s med/min':>15} {'MiB/s':>7}"
          f" {'VRAM MiB c/d':>15} {'RSS MiB c/d':>13}")
    for key, r in res.items():
        print(f"{key:10} {'x'.join(map(str, r['shape'])):16} {r['bytes']:>10} {r['bpv']:7.4f}"
              f" {r['ratio']:7.2f} {r['err_eb']:7.4f}{'' if r['ok'] else '!'}"
              f" {fmt(r['t_comp']):>7}/{fmt(r['t_comp_min']):<7} {mibs(r, 't_comp'):>7}"
              f" {fmt(r['t_dec']):>7}/{fmt(r['t_dec_min']):<7} {mibs(r, 't_dec'):>7}"
              f" {fmt(r['vram_comp'], '.1f'):>7}/{fmt(r['vram_dec'], '.1f'):<7}"
              f" {fmt(r['rss_comp'], '.0f'):>6}/{fmt(r['rss_dec'], '.0f'):<6}")


def print_comparison(ref: dict, new: dict, ref_name: str) -> bool:
    """Bit-exactness and new/ref ratios per case; True when every common case
    decodes identically."""
    print(f"\nvs {ref_name}: stream / payload / decoded identical, then this/ref ratios")
    print(f"{'case':10} {'stream':7} {'payload':7} {'decoded':7} {'bytes':>7}"
          + "".join(f" {k:>9}" for k in METRICS))
    exact = True
    for key in new:
        if key not in ref:
            print(f"{key:10} (not in reference)")
            continue
        a, b = ref[key], new[key]
        same = [a[k] == b[k] for k in ("sha_stream", "sha_payload", "sha_dec")]
        exact &= same[1] and same[2]

        def ratio(k):
            return fmt(b[k] / a[k]) if a.get(k) and b.get(k) is not None else "-"

        print(f"{key:10} " + " ".join(f"{'same' if s else 'DIFF':7}" for s in same)
              + f" {ratio('bytes'):>7}" + "".join(f" {ratio(k):>9}" for k in METRICS))
        if not same[0] and same[1]:
            ha, hb = a["header"], b["header"]
            diff = {k: (ha.get(k), hb.get(k)) for k in sorted(set(ha) | set(hb))
                    if ha.get(k) != hb.get(k)}
            print(f"{'':10} header (ref, this): {json.dumps(diff)[:300]}")
    print("bit-exact (payload + decoded):", "yes" if exact else "NO")
    return exact


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog=__doc__.split("\n\n", 1)[1])
    ap.add_argument("--cases", default="3d,5d", help=f"comma-separated, from {list(CASES)}; "
                    "'' with --input to run only the files")
    ap.add_argument("--input", action="append", default=[], metavar="FILE.npy",
                    help="benchmark a .npy field too (repeatable)")
    ap.add_argument("--eb", type=float, default=1e-4, help="error bound relative to the range")
    ap.add_argument("--reps", type=int, default=3, help="timed reps per round")
    ap.add_argument("--rounds", type=int, default=None,
                    help="worker rounds per tree, interleaved with --ref (default 1, 3 with --ref)")
    ap.add_argument("--model", default="default",
                    help="shipped model name (default, fast) or a checkpoint file")
    ap.add_argument("--device", default="auto", help="auto, cuda, cuda:N or cpu")
    cmp = ap.add_mutually_exclusive_group()
    cmp.add_argument("--ref", help="git ref/commit or directory of another LATEC tree to A/B against")
    cmp.add_argument("--compare", metavar="PREV.json", help="compare with a --save'd run")
    ap.add_argument("--ref-model", help="model for the --ref tree (default: --model)")
    ap.add_argument("--save", metavar="OUT.json", help="write this tree's results")
    ap.add_argument("--worker", help=argparse.SUPPRESS)
    args = ap.parse_args(argv)
    if args.rounds is None:
        args.rounds = 3 if args.ref else 1
    return args


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.worker:
        worker(json.loads(Path(args.worker).read_text()))
        return 0
    cases = [c for c in args.cases.split(",") if c]
    unknown = [c for c in cases if c not in CASES]
    if unknown:
        raise SystemExit(f"unknown cases {unknown}; known: {list(CASES)}")
    fields = [(c, str(case_file(c))) for c in cases]
    fields += [(Path(p).stem, str(Path(p).resolve())) for p in args.input]
    ckpt = model_file(ROOT, args.model)
    print(f"tree {describe(ROOT)}  ckpt {ckpt.name}  device {args.device}  eb {args.eb:g}"
          f"  reps {args.reps} x rounds {args.rounds}")
    runs = {"this": [], "ref": []}
    with contextlib.ExitStack() as stack:
        tmp = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="latec-bench-")))
        trees = {"this": (ROOT, ckpt)}
        if args.ref:
            tree = stack.enter_context(ref_tree(args.ref))
            ref_ckpt = model_file(tree, args.ref_model or args.model)
            trees["ref"] = (tree, ref_ckpt)
            print(f"ref  {args.ref} ({describe(tree)})  ckpt {ref_ckpt.name}")
        for i in range(args.rounds):
            for tag in (list(trees) if i % 2 == 0 else list(trees)[::-1]):
                runs[tag].append(run_worker(*trees[tag], args, fields, tmp))
    res = aggregate(runs["this"])
    print_results(res)
    if not all(r["consistent"] for r in res.values()):
        print("warning: streams differ between rounds (non-deterministic encode)")
    if args.save:
        meta = dict(tree=describe(ROOT), ckpt=str(ckpt), eb=args.eb, device=args.device)
        Path(args.save).write_text(json.dumps({"meta": meta, "results": res}, indent=1))
    if args.ref:
        print_comparison(aggregate(runs["ref"]), res, args.ref)
    elif args.compare:
        prev = json.loads(Path(args.compare).read_text())
        print_comparison(prev["results"], res, f"{args.compare} ({prev['meta']['tree']})")
    return 0 if all(r["ok"] for r in res.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
