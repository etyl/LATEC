"""Size regressions for encode time and peak host RSS, stacked in one figure.

Both metrics are affine in the input size, so each codec is one straight line:
``encode_s = t0 + size / throughput`` and ``rss = rss0 + slope * size``. The
figure holds the two metrics one above the other for a single rank (4-D by
default, ``--rank`` to change), with the measured runs as markers and the
least-squares fit as a dashed line. Each marker is the mean over that size's
seeds, and the fit is taken on those means. Fitted coefficients are printed to
stdout, not drawn on the axes.

Defaults read the eb=1e-4 sweep in ``outputs/thr1e4``; see ``--gnn``,
``--baselines`` and ``--tthresh`` to point it elsewhere.

    python scripts/plot_regressions.py --out outputs/regressions
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
MIB = 2.0**20
GIB = 2.0**30
RANKS = (3, 4, 5)
DEFAULT_RANK = 4
# Sized for a single column of a two-column paper: narrow enough that the figure
# is not scaled down on the page (which would shrink the fonts with it), and tall
# enough that two stacked panels each keep a readable aspect ratio.
FIGSIZE = (8.0, 6.8)
# Set for a figure that is placed at roughly its natural size; everything scales
# off font.size so a single bump keeps the panels consistent.
FONT_SIZES = {
    "font.size": 13,
    "axes.labelsize": 14,
    "legend.fontsize": 13,
    "xtick.labelsize": 12,
    "ytick.labelsize": 12,
}
# A run whose point-wise error exceeds this multiple of the rank's typical error
# never honoured the bound, so its timing is not comparable. See drop_violations.
ERR_FACTOR = 10.0
# Fewer distinct sizes than this is not a regression, so the codec is left out of
# the panel rather than drawn as a line through two points.
MIN_SIZES = 3

# matplotlib's default cycle, assigned in a fixed order so a codec keeps its
# colour across both panels; one marker each so identity is never colour alone.
STYLE = {
    "gnn": ("LATEC", "C0", "o"),
    "sz3": ("SZ3", "C1", "^"),
    "sperr": ("SPERR", "C2", "D"),
    "tthresh": ("TTHRESH", "C3", "s"),
}
ORDER = ("gnn", "sz3", "sperr", "tthresh")

# key, unit divisor, y label, coefficient name, coefficient unit. Sizes are
# reported in GiB throughout, so the RSS slope is GiB/GiB -- numerically the same
# dimensionless ratio the MiB/MiB fits gave. Throughput is still printed in MiB/s
# to match the runtime table, even though the fit itself is per GiB.
METRICS = {
    "encode": ("encode_s", 1.0, "encode time (s)", "throughput", "MiB/s"),
    "rss": ("rss_peak", GIB, "peak host RSS (GiB)", "slope", "GiB/GiB"),
}


def load(paths: list[Path], keep: set[str]) -> list[dict]:
    out = []
    for p in paths:
        if not p.exists():
            continue
        data = json.loads(p.read_text())
        for rec in data["records"]:
            rec.setdefault("codec", data.get("codec", "gnn"))
            if rec["codec"] in keep:
                out.append(rec)
    return out


def drop_violations(recs: list[dict], factor: float = ERR_FACTOR) -> list[dict]:
    """Discard runs that never met the error bound they were timed against.

    A codec that silently overshoots the bound does less work and so looks
    faster, which would put a flattering line on the plot for a result that was
    never valid. SPERR is the live case: it caps at 3-D, so a 5-D field is folded
    onto one long axis, and the moment that axis reaches 65536 = 2**16 it returns
    a reconstruction off by ~5000x the requested bound -- no exception, no
    warning, just a stream 2.3x smaller. See ``fold_shape`` in plot_scaling.py.

    The bound itself is range-relative and the range is not stored per run, so
    the reference is the median error at that rank across every codec: the honest
    codecs all sit at the bound, which pins the median there even when one arm is
    wildly off.
    """
    by_ndim: dict[int, list[float]] = {}
    for r in recs:
        by_ndim.setdefault(r["ndim"], []).append(r["max_abs_err"])
    ref = {n: float(np.median(v)) for n, v in by_ndim.items()}
    kept = []
    for r in recs:
        if r["max_abs_err"] > factor * ref[r["ndim"]]:
            shape = "x".join(map(str, r["shape"]))
            print(f"  dropped {r['codec']} {r['ndim']}-D {shape}: "
                  f"err {r['max_abs_err']:.3e} vs bound ~{ref[r['ndim']]:.3e}")
        else:
            kept.append(r)
    return kept


def seed_means(rows: list[dict], key: str, scale: float) -> tuple[np.ndarray, np.ndarray]:
    """One point per input size: the mean over that size's seeds."""
    by_size: dict[float, list[float]] = {}
    for r in rows:
        by_size.setdefault(r["in_bytes"] / GIB, []).append(r[key] / scale)
    sizes = sorted(by_size)
    return np.array(sizes), np.array([float(np.mean(by_size[s])) for s in sizes])


def fit(x: np.ndarray, y: np.ndarray) -> tuple[float, float, float]:
    """(intercept, slope, r2) of the least-squares line."""
    slope, icept = np.polyfit(x, y, 1)
    resid = y - (icept + slope * x)
    ss = float(((y - y.mean()) ** 2).sum())
    return float(icept), float(slope), (1.0 - float((resid**2).sum()) / ss if ss else 1.0)


def figure(recs: list[dict], ndim: int, out: Path, note: str | None,
           figsize: tuple[float, float]) -> None:
    """Encode time above, peak RSS below, sharing one size axis."""
    rows = [r for r in recs if r["ndim"] == ndim]
    plt.rcParams.update(FONT_SIZES)
    fig, axes = plt.subplots(2, 1, figsize=figsize, sharex=True)
    for ax, metric in zip(axes, METRICS):
        key, scale, ylabel, coeff_name, coeff_unit = METRICS[metric]
        for codec in ORDER:
            sel = [r for r in rows if r["codec"] == codec]
            if not sel:
                continue
            label, colour, marker = STYLE[codec]
            x, y = seed_means(sel, key, scale)
            if len(x) < MIN_SIZES:
                print(f"  {metric} {ndim}-D {label:<8} skipped: only {len(x)} "
                      f"valid size(s), need {MIN_SIZES}")
                continue
            icept, slope, r2 = fit(x, y)
            xs = np.linspace(0.0, x.max() * 1.05, 64)
            ax.plot(xs, icept + slope * xs, ls="--", color=colour, lw=1.2)
            ax.plot(x, y, ls="none", marker=marker, ms=5, color=colour, label=label)
            # x is in GiB, so an encode slope is s/GiB; report MiB/s.
            coeff = (GIB / MIB) / slope if metric == "encode" else slope
            print(f"  {metric} {ndim}-D {label:<8} {coeff_name} {coeff:8.2f} {coeff_unit}"
                  f"   intercept {icept:9.2f}   R2 {r2:.4f}"
                  f"   {len(x)} sizes / {len(sel)} runs")
        ax.set_ylabel(ylabel)
        ax.set_xlim(left=0)
        ax.set_ylim(bottom=0)
        ax.grid(True, alpha=0.3)
    axes[0].legend(frameon=False)
    axes[-1].set_xlabel("input size (GiB)")
    if note:
        fig.text(0.5, 0.005, note, ha="center", fontsize=8)
    fig.tight_layout(rect=(0, 0.03 if note else 0, 1, 1))
    fig.savefig(out, format="pdf", bbox_inches="tight")
    fig.savefig(out.with_suffix(".png"), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out}\nwrote {out.with_suffix('.png')}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rank", type=int, default=DEFAULT_RANK, choices=RANKS,
                    help="tensor rank to plot (default: %(default)s)")
    ap.add_argument("--gnn", nargs="+",
                    default=[str(ROOT / f"outputs/thr1e4/gnn_rank{r}.json")
                             for r in RANKS],
                    help="json datasets holding the LATEC runs")
    ap.add_argument("--baselines", nargs="+",
                    default=[str(ROOT / f"outputs/thr1e4/{c}_rank{r}.json")
                             for c in ("sz3", "sperr") for r in RANKS],
                    help="json datasets holding the SZ3/SPERR runs")
    ap.add_argument("--tthresh", nargs="+",
                    default=[str(ROOT / f"outputs/thr1e4/tthresh_rank{r}.json")
                             for r in RANKS])
    ap.add_argument("--err-factor", type=float, default=ERR_FACTOR,
                    help="drop runs whose error exceeds this multiple of the "
                         "rank's typical error (0 disables the check)")
    ap.add_argument("--figsize", type=float, nargs=2, default=list(FIGSIZE),
                    metavar=("W", "H"), help="figure size in inches")
    ap.add_argument("--out", default=str(ROOT / "outputs/regressions"),
                    help="output stem: <stem>.pdf and <stem>.png")
    ap.add_argument("--note", default=None, help="caption under the figure")
    args = ap.parse_args()

    recs = (load([Path(p) for p in args.gnn], {"gnn"})
            + load([Path(p) for p in args.baselines], {"sz3", "sperr"})
            + load([Path(p) for p in args.tthresh], {"tthresh"}))
    if args.err_factor > 0:
        recs = drop_violations(recs, args.err_factor)

    stem = Path(args.out)
    stem.parent.mkdir(parents=True, exist_ok=True)
    print("LATEC from:", ", ".join(Path(p).name for p in args.gnn))
    figure(recs, args.rank, stem.with_suffix(".pdf"), args.note, tuple(args.figsize))


if __name__ == "__main__":
    main()
