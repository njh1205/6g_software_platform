"""Dataset generation for complexity-aware SVD/CBD/UCD selection."""

from .generator import DatasetConfig, generate_dataset
from .labels import TorchBicmLabelEngine, build_cbd_pair_block
from .model import HierarchicalAttentionSelector, ModeSelector

__all__ = [
    "DatasetConfig",
    "HierarchicalAttentionSelector",
    "ModeSelector",
    "TorchBicmLabelEngine",
    "build_cbd_pair_block",
    "generate_dataset",
]
