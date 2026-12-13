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


AUC = [0.80, 0.70, 0.90, 0.85, 0.84, 0.95]
LOSS = [0.50, 0.40, 0.60, 0.30, 0.20, 0.10]


def _scripted_trainer(kind, monitor, tmp_path, monkeypatch):
    """Real Trainer/FineTuneTrainer with training stubbed and scripted validation."""
    from models.cough_detector.finetune import FineTuneTrainer
    from models.cough_detector.model import CoughDetector
    from models.cough_detector.train import Trainer

    dataset = TensorDataset(torch.zeros(4, 1, 128, 94), torch.tensor([0, 1, 1, 1]))
    dataset.pos_weight = 1 / 3  # type: ignore[attr-defined]
    loader = DataLoader(dataset, sampler=WeightedRandomSampler([1.0] * 4, 4))
    model = CoughDetector(pretrained=False)
    checkpoint = tmp_path / "best.pt"
    trainer: Trainer | FineTuneTrainer
    if kind == "base":
        trainer = Trainer(
            model,
            loader,
            loader,
            {
                "epochs": 6,
                "early_stopping_patience": 2,
                "monitor": monitor,
                "checkpoint_dir": str(tmp_path),
            },
            torch.device("cpu"),
        )
        trainer.checkpoint_path = checkpoint
    else:
        trainer = FineTuneTrainer(
            model,
            loader,
            loader,
            torch.device("cpu"),
            epochs=6,
            freeze_epochs=1,
            patience=2,
            checkpoint_path=checkpoint,
            monitor=monitor,
        )
    calls = iter(range(len(AUC)))
    validated = []

    def scripted_validate():
        i = next(calls)
        validated.append(i)
        return {"loss": LOSS[i], "auc": AUC[i], "f1": 0.5}

    monkeypatch.setattr(
        trainer, "_train_one_epoch", lambda *args: {"loss": 0.0, "auc": 0.5, "f1": 0.5}
    )
    monkeypatch.setattr(trainer, "_validate", scripted_validate)
    return trainer, checkpoint, validated


@pytest.mark.parametrize("kind", ["base", "finetune"])
@pytest.mark.parametrize(
    "monitor,best_epoch,best_value,epochs_run",
    # val_auc: best at epoch 3 (0.90), then 2 epochs without improvement -> stop
    # after epoch 5, so the better epoch 6 is never reached. val_loss: keeps
    # improving and picks epoch 6.
    [("val_auc", 3, 0.90, 5), ("val_loss", 6, 0.10, 6)],
)
def test_trainers_select_and_stop_on_monitor(
    kind, monitor, best_epoch, best_value, epochs_run, tmp_path, monkeypatch
):
    trainer, checkpoint, validated = _scripted_trainer(
        kind, monitor, tmp_path, monkeypatch
    )
    trainer.train()
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    assert saved["epoch"] == best_epoch
    assert saved["extra"]["monitor"] == monitor
    assert saved["extra"]["monitored_value"] == pytest.approx(best_value)
    assert saved["extra"]["imbalance"] == "sampler"
    assert len(validated) == epochs_run
