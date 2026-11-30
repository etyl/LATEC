"""LATEC: error-bounded lossy compression of tensors of any rank with a GNN predictor.
``MODELS`` lists the shipped models; ``GNNCodec()`` uses ``"default"``."""

from .gnn.codec import GNNCodec
from .gnn.model import MODELS

__all__ = ["GNNCodec", "MODELS"]
__version__ = "0.1.0"
