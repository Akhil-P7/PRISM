"""Explicit imbalance policy shared by base and fine-tuning trainers."""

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
