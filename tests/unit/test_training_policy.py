"""Check class correction without running training."""

import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler

from models.shared.training_policy import loss_pos_weight


@pytest.mark.parametrize(
    "mode,weighted,expected",
    [("sampler", True, 1.0), ("pos_weight", False, 0.5), ("both", True, 1.0)],
)
def test_imbalance_policy(mode, weighted, expected):
    dataset = TensorDataset(torch.zeros(3, 1), torch.tensor([0, 1, 1]))
    dataset.pos_weight = 0.5
    sampler = WeightedRandomSampler([1.0, 0.5, 0.5], 3) if weighted else None
    loader = DataLoader(dataset, sampler=sampler)
    assert loss_pos_weight(loader, mode) == expected


def test_mismatched_loader_is_rejected():
    loader = DataLoader(TensorDataset(torch.zeros(3, 1)))
    with pytest.raises(ValueError, match="does not match"):
        loss_pos_weight(loader, "sampler")
