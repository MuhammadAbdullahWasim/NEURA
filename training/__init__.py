"""
training: Dataset, Trainer, and CLI entry point for the baseline 3D U-Net.
"""

from training.dataset import BraTSDataset
from training.trainer import Trainer

__all__ = ["BraTSDataset", "Trainer"]
