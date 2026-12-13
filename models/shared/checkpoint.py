"""
PRISM Models — Checkpoint Save/Load Utilities

Saves and loads model checkpoints with optimizer state, epoch,
and config metadata in a single .pt file.

Loading uses ``torch.load(weights_only=True)`` first. That mode only unpickles
tensors, plain containers and primitive types, so a file that holds only those
loads without running any pickled code.

If ``weights_only=True`` rejects the file (for example because its metadata
holds a numpy scalar), the loader by default falls back to
``weights_only=False`` and logs a warning naming the file and the reason. A
malicious file is always rejected by the safe mode, so with the fallback on it
is still unpickled in full, and its code runs, after that warning. The fallback
therefore reduces the risk and makes it visible; it does not remove it. Pass
``allow_unsafe_fallback=False`` to ``load_checkpoint`` or
``torch_load_checkpoint`` to refuse such files instead.
"""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any

import torch
from loguru import logger


def save_checkpoint(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    metrics: dict[str, float],
    path: str | Path,
    *,
    extra: dict[str, Any] | None = None,
) -> Path:
    """
    Save a training checkpoint.

    Args:
        model: the model to save
        optimizer: optimizer with current state
        epoch: current epoch number
        metrics: dict of metrics (e.g. loss, auc) for reference
        path: file path for the checkpoint
        extra: optional additional metadata to include

    Returns:
        The path the checkpoint was written to.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    checkpoint = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "metrics": metrics,
    }
    if extra:
        checkpoint["extra"] = extra

    torch.save(checkpoint, path)
    logger.info(f"Checkpoint saved: {path} (epoch {epoch})")
    return path


def weights_only_failure_reason(exc: BaseException) -> str:
    """Return the informative line of a ``weights_only`` load error.

    torch's message is several lines of advice; the line starting with
    ``WeightsUnpickler error:`` names the rejected global, e.g.
    ``numpy.core.multiarray.scalar``.
    """
    lines = [line.strip() for line in str(exc).splitlines() if line.strip()]
    for line in lines:
        if line.startswith("WeightsUnpickler error:"):
            return line.removeprefix("WeightsUnpickler error:").strip()
    return lines[0] if lines else repr(exc)


def torch_load_checkpoint(
    path: str | Path,
    map_location: torch.device | str = "cpu",
    *,
    allow_unsafe_fallback: bool = True,
) -> tuple[Any, bool]:
    """
    Read a checkpoint file, preferring the safe ``weights_only=True`` mode.

    Args:
        path: checkpoint file
        map_location: device to map tensors to
        allow_unsafe_fallback: if True (default), a file that
            ``weights_only=True`` rejects is unpickled again with
            ``weights_only=False`` after a logged warning. That second load can
            run code from a malicious file. If False, the
            ``pickle.UnpicklingError`` is raised instead.

    Returns:
        ``(checkpoint, used_weights_only)``. ``used_weights_only`` is False
        when the fallback to ``weights_only=False`` was needed.
    """
    path = Path(path)
    try:
        return torch.load(path, map_location=map_location, weights_only=True), True
    except pickle.UnpicklingError as exc:
        # torch raises UnpicklingError when weights_only rejects a global, and
        # also for some damaged files in the old (non-zip) format, so those
        # reach the fallback too. Other errors (a missing file, a damaged zip
        # archive) propagate unchanged.
        if not allow_unsafe_fallback:
            raise
        reason = weights_only_failure_reason(exc)
        logger.warning(
            f"weights_only=True could not load {path} ({reason}); "
            "falling back to weights_only=False. Only do this for trusted files."
        )
    return torch.load(path, map_location=map_location, weights_only=False), False


def load_checkpoint(
    path: str | Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
    device: torch.device | None = None,
    *,
    allow_unsafe_fallback: bool = True,
) -> dict[str, Any]:
    """
    Load a training checkpoint.

    Args:
        path: path to the checkpoint file
        model: model to load state into
        optimizer: optional optimizer to restore state
        device: device to map tensors to
        allow_unsafe_fallback: passed to ``torch_load_checkpoint``. The default
            True keeps files that ``weights_only=True`` rejects loadable (with
            a warning) but leaves the code-execution risk for a malicious file.
            Pass False to raise ``pickle.UnpicklingError`` for such files.

    Returns:
        Dict with 'epoch', 'metrics', and optional 'extra'.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}")

    map_location = device or torch.device("cpu")
    checkpoint, _ = torch_load_checkpoint(
        path, map_location=map_location, allow_unsafe_fallback=allow_unsafe_fallback
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    logger.info(f"Model loaded from: {path} (epoch {checkpoint['epoch']})")

    if optimizer and "optimizer_state_dict" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

    return {
        "epoch": checkpoint["epoch"],
        "metrics": checkpoint.get("metrics", {}),
        "extra": checkpoint.get("extra", {}),
    }
