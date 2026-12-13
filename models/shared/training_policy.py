"""Explicit imbalance policy shared by base and fine-tuning trainers."""

import math

from loguru import logger
from torch.utils.data import WeightedRandomSampler

MODES = ("sampler", "pos_weight", "both")


def uses_sampler(mode: str) -> bool:
    if mode not in MODES:
        raise ValueError(f"Unknown imbalance mode: {mode}")
    return mode in {"sampler", "both"}


def loss_pos_weight(loader, mode: str) -> float:
    expected_sampler = uses_sampler(mode)
    actual_sampler = isinstance(loader.sampler, WeightedRandomSampler)
    if expected_sampler != actual_sampler:
        raise ValueError("Imbalance mode does not match the training loader sampler")
    # Sampling takes precedence, even for the 'both' compatibility setting:
    # never apply class weighting on top of balanced resampling.
    weight = (
        1.0 if actual_sampler else float(getattr(loader.dataset, "pos_weight", 1.0))
    )
    logger.info(
        f"Imbalance mode={mode}; weighted_sampler={actual_sampler}; pos_weight={weight}"
    )
    if mode == "both":
        logger.warning(
            "Both requested: sampler takes precedence; pos_weight forced to 1.0"
        )
    return weight


class CheckpointMonitor:
    """Use the same metric for checkpoint selection and early stopping."""

    def __init__(self, name: str = "val_auc"):
        if name not in {"val_auc", "val_loss"}:
            raise ValueError(f"Unknown checkpoint monitor: {name}")
        self.name = name
        self.mode = "max" if name == "val_auc" else "min"
        self.best = -math.inf if self.mode == "max" else math.inf
        logger.info(f"Checkpoint monitor={name}, mode={self.mode}")

    def improved(self, metrics: dict[str, float]) -> bool:
        value = float(metrics[self.name.removeprefix("val_")])
        if not math.isfinite(value):
            logger.warning(f"Ignoring non-finite {self.name}: {value}")
            return False
        better = value > self.best if self.mode == "max" else value < self.best
        if better:
            self.best = value
        return better

    def metadata(self) -> dict:
        return {
            "monitor": self.name,
            "monitor_mode": self.mode,
            "monitored_value": self.best,
        }
