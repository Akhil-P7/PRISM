"""Check class correction without running training."""

import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler

from models.shared.training_policy import CheckpointMonitor, loss_pos_weight


@pytest.mark.parametrize(
    "mode,weighted,expected",
    # 'both' reproduces the original double correction (sampler + pos_weight).
    [("sampler", True, 1.0), ("pos_weight", False, 0.5), ("both", True, 0.5)],
)
def test_imbalance_policy(mode, weighted, expected):
    dataset = TensorDataset(torch.zeros(3, 1), torch.tensor([0, 1, 1]))
    dataset.pos_weight = 0.5  # type: ignore[attr-defined]  # real datasets expose it
    sampler = WeightedRandomSampler([1.0, 0.5, 0.5], 3) if weighted else None
    loader = DataLoader(dataset, sampler=sampler)
    assert loss_pos_weight(loader, mode) == expected


def test_mismatched_loader_is_rejected():
    loader = DataLoader(TensorDataset(torch.zeros(3, 1)))
    with pytest.raises(ValueError, match="does not match"):
        loss_pos_weight(loader, "sampler")


def test_auc_monitor_ignores_improving_loss_when_auc_worsens():
    monitor = CheckpointMonitor()
    assert monitor.improved({"auc": 0.8, "loss": 0.5})
    assert not monitor.improved({"auc": 0.7, "loss": 0.4})
    assert monitor.improved({"auc": 0.9, "loss": 0.6})
    assert monitor.metadata() == {
        "monitor": "val_auc",
        "monitor_mode": "max",
        "monitored_value": 0.9,
    }


def test_loss_monitor_and_nonfinite_values():
    monitor = CheckpointMonitor("val_loss")
    assert monitor.improved({"loss": 0.5})
    assert not monitor.improved({"loss": float("nan")})
    assert not monitor.improved({"loss": 0.6})
    assert monitor.improved({"loss": 0.4})
