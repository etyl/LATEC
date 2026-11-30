# LATEC

LATEC is an error-bounded lossy compressor for scientific fields of any rank.
It codes a field progressively: anchors on a coarse lattice, then dyadic
refinement stages, each predicted by a trained graph neural network from what
is already decoded. Residuals are quantized and entropy coded with
[lcrans](https://github.com/etyl/lcrans).

## Install

```bash
pip install "latec @ git+https://github.com/etyl/LATEC.git"
```

The GPU path needs CUDA torch and Triton (installed with the package); without
them LATEC runs on the CPU.

To use the scripts, training, and benchmarks, clone the repo and install the requirements:

```bash
git clone https://github.com/etyl/LATEC.git
cd LATEC
pip install -e ".[dev]"
```


## Python API

```python
from latec import GNNCodec

codec = GNNCodec()                                  # "default" model, CUDA if available
stream = codec.compress(x, error_bound=1e-3)        # numpy array or torch tensor, any rank
x_hat = codec.uncompress(stream)                    # torch tensor, same shape and dtype
```

`GNNCodec(model="default", device=None)`: `model` is a shipped model name
(`"default"`, `"fast"`) or a checkpoint path; `device=None` uses CUDA when
available. Everything `uncompress` needs is in the stream.

`compress(x, error_bound=1e-2, **options)`:

| Argument | Default | |
| --- | --- | --- |
| `error_bound` | `1e-2` | maximum error relative to the value range: `max\|x - x_hat\| <= error_bound * (max(x) - min(x))` |
| `levels` | `"auto"` | depth of the dyadic schedule (anchor stride `2**levels`); `"auto"` picks it from the rank and size |
| `chunk_size` | `None` | chunk edge, an int or per-axis tuple, multiples of `2**levels`; `None` picks ~2M-point chunks |
| `eb_ratio` | `None` | coarsest-level bound factor in (0, 1]; `None` picks it from the data |
| `radius` | `2**15` | quantizer radius; larger residuals are stored as exact outliers |
| `gate` | `True` | let each stage fall back to classical interpolation when it codes smaller |
| `fp16` | `True` | fp16 message passing (CUDA only) |
| `fused` | `"auto"` | fused Triton forward when available (CUDA, Triton, `fp16`); `True` requires it |
| `zstd_level` | `9` | level of the outer zstd frame, used only when it saves space |

## Command line

```bash
latec compress field.npy field.latec --eb 1e-3 --rel
latec decompress field.latec field_hat.npy
latec eval field.npy --eb 1e-3 --rel       # round trip: size, ratio, max error, PSNR, timings
```

`--eb` is absolute; `--rel` makes it relative to the value range. Inputs are
`.npy` or single-tensor `.pt` files. `latec <command> --help` lists the options.

## Models

Two models ship with the package: `default` (width 64) and `fast` (width 32,
lighter and faster on the GPU at a similar ratio). `GNNCodec("fast")` or
`--model fast` selects one; a path loads any other checkpoint, e.g. one from
`scripts/train_gnn.py`.

## Training

The trainer generates its own data (Gaussian random fields, turbulence and
shocks, 2-D and 4-D; see `configs/synthetic_dist.yaml`):

```bash
python scripts/train_gnn.py --out data/gnn_predictor.pt
```

## Benchmark

```bash
python scripts/bench.py                     # 3-D and 5-D 512 MiB fields: time, memory, rate, bound
python scripts/bench.py --input field.npy --eb 1e-4 --cases ""
python scripts/bench.py --ref HEAD~1        # also checks bit-exactness against another commit
```

## Development

```bash
python -m ruff check .
pytest -q                     # slow tests deselected
pytest -m slow                # real-checkpoint end-to-end tests
```