"""Explicit imbalance policy shared by base and fine-tuning trainers.

Modes (configs/training.yaml ``cough_detector.imbalance``):

* ``sampler`` (default): WeightedRandomSampler balances batches; loss pos_weight 1.0.
* ``pos_weight``: natural class frequencies; BCE pos_weight = n_neg / n_pos.
* ``both``: sampler AND pos_weight = n_neg / n_pos. This is the original training
  setup that corrected the imbalance twice (with more coughs than non-coughs,
  n_neg / n_pos < 1 down-weights coughs on top of balanced batches). It is kept
  only to reproduce or ablate the old checkpoints, and logs a warning.
"""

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
    dataset_weight = float(getattr(loader.dataset, "pos_weight", 1.0))
    # 'sampler' never adds loss weighting on top of balanced batches.
    weight = 1.0 if mode == "sampler" else dataset_weight
    logger.info(
        f"Imbalance mode={mode}; weighted_sampler={actual_sampler}; pos_weight={weight}"
    )
    if mode == "both":
        logger.warning(
            "Imbalance mode 'both' applies the sampler AND pos_weight="
            f"{weight:.3f}: the original double correction, for reproducing or "
            "ablating old checkpoints only."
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
