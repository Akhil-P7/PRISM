"""Tests for safe checkpoint loading and the inference-weights export script."""

from __future__ import annotations

import importlib.util
import pickle
from pathlib import Path

import numpy as np
import pytest
import torch
from loguru import logger

from models.shared.checkpoint import (
    load_checkpoint,
    save_checkpoint,
    torch_load_checkpoint,
)

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture()
def warnings_log():
    messages: list[str] = []
    sink_id = logger.add(
        lambda m: messages.append(m.record["message"]), level="WARNING"
    )
    yield messages
    logger.remove(sink_id)


def _small_model() -> torch.nn.Module:
    torch.manual_seed(0)
    return torch.nn.Sequential(torch.nn.Linear(4, 3), torch.nn.BatchNorm1d(3))


def _assert_same_weights(a: torch.nn.Module, b: torch.nn.Module) -> None:
    for key, value in a.state_dict().items():
        assert torch.equal(value, b.state_dict()[key]), key


def test_plain_checkpoint_loads_with_weights_only(tmp_path, warnings_log):
    model = _small_model()
    optimizer = torch.optim.Adam(model.parameters())
    path = save_checkpoint(
        model,
        optimizer,
        epoch=2,
        metrics={"auc": 0.8},
        path=tmp_path / "plain.pt",
        extra={"monitor": "val_auc", "monitored_value": 0.8},
    )

    _, used_weights_only = torch_load_checkpoint(path, allow_unsafe_fallback=False)
    assert used_weights_only is True

    restored = torch.nn.Sequential(torch.nn.Linear(4, 3), torch.nn.BatchNorm1d(3))
    info = load_checkpoint(path, restored)

    assert info["epoch"] == 2
    assert info["metrics"] == {"auc": 0.8}
    assert info["extra"]["monitor"] == "val_auc"
    _assert_same_weights(model, restored)
    assert warnings_log == []


def test_rejected_object_falls_back_with_warning(tmp_path, warnings_log):
    model = _small_model()
    optimizer = torch.optim.Adam(model.parameters())
    # A numpy scalar in the metadata is a global weights_only=True rejects.
    path = save_checkpoint(
        model,
        optimizer,
        epoch=1,
        metrics={"auc": np.float64(0.75)},  # type: ignore[dict-item]
        path=tmp_path / "numpy_metric.pt",
    )

    with pytest.raises(pickle.UnpicklingError):
        torch_load_checkpoint(path, allow_unsafe_fallback=False)

    restored = torch.nn.Sequential(torch.nn.Linear(4, 3), torch.nn.BatchNorm1d(3))
    info = load_checkpoint(path, restored)

    assert info["epoch"] == 1
    assert float(info["metrics"]["auc"]) == pytest.approx(0.75)
    _assert_same_weights(model, restored)
    assert len(warnings_log) == 1
    assert "numpy_metric.pt" in warnings_log[0]
    # The reason names the rejected global (numpy.core.multiarray.scalar in
    # numpy 1.x, numpy._core.multiarray.scalar in 2.x); the file name does not
    # contain this text, so only the extracted reason can satisfy it.
    assert "multiarray.scalar" in warnings_log[0]
    assert "weights_only=False" in warnings_log[0]


def test_load_checkpoint_strict_mode_refuses_rejected_file(tmp_path, warnings_log):
    model = _small_model()
    optimizer = torch.optim.Adam(model.parameters())
    path = save_checkpoint(
        model,
        optimizer,
        epoch=1,
        metrics={"auc": np.float64(0.75)},  # type: ignore[dict-item]
        path=tmp_path / "numpy_metric.pt",
    )

    with pytest.raises(pickle.UnpicklingError):
        load_checkpoint(path, _small_model(), allow_unsafe_fallback=False)
    assert warnings_log == []


class _TouchOnLoad:
    """Pickles to a call of Path.touch: a harmless stand-in for a payload."""

    def __init__(self, marker: Path) -> None:
        self.marker = marker

    def __reduce__(self):
        return (Path.touch, (self.marker,))


def _malicious_checkpoint(tmp_path: Path) -> tuple[Path, Path]:
    marker = tmp_path / "payload_ran"
    path = tmp_path / "evil.pt"
    model = _small_model()
    torch.save(
        {
            "epoch": 0,
            "model_state_dict": model.state_dict(),
            "metrics": {"payload": _TouchOnLoad(marker)},
        },
        path,
    )
    assert not marker.exists()
    return path, marker


def test_strict_mode_does_not_run_pickled_code(tmp_path):
    path, marker = _malicious_checkpoint(tmp_path)

    with pytest.raises(pickle.UnpicklingError):
        load_checkpoint(path, _small_model(), allow_unsafe_fallback=False)
    assert not marker.exists()


def test_default_fallback_still_runs_pickled_code(tmp_path, warnings_log):
    # Documents the remaining risk: with the default fallback a malicious file
    # is rejected by weights_only=True, then unpickled in full after a warning.
    path, marker = _malicious_checkpoint(tmp_path)

    load_checkpoint(path, _small_model())

    assert marker.exists()
    assert len(warnings_log) == 1
    assert "evil.pt" in warnings_log[0]


def test_missing_checkpoint_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_checkpoint(tmp_path / "absent.pt", _small_model())


def _export_module():
    spec = importlib.util.spec_from_file_location(
        "export_inference_weights", ROOT / "scripts/export_inference_weights.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def cough_checkpoint(tmp_path_factory) -> Path:
    from models.cough_detector.model import CoughDetector

    torch.manual_seed(0)
    model = CoughDetector(pretrained=False)
    optimizer = torch.optim.Adam(model.parameters())
    return save_checkpoint(
        model,
        optimizer,
        epoch=3,
        metrics={"auc": 0.9},
        path=tmp_path_factory.mktemp("ckpt") / "cough.pt",
    )


def test_export_matches_original(cough_checkpoint, tmp_path):
    export = _export_module()
    report = tmp_path / "report.json"

    code = export.main(
        [str(cough_checkpoint), "--output-dir", str(tmp_path), "--report", str(report)]
    )

    assert code == 0
    exported = tmp_path / "cough_inference.pt"
    payload = torch.load(exported, map_location="cpu", weights_only=True)
    assert set(payload) == {
        "model_state_dict",
        "epoch",
        "metrics",
        "source_checkpoint",
        "format",
    }
    assert payload["epoch"] == 3
    assert report.exists()


def test_export_exits_nonzero_on_mismatch(cough_checkpoint, tmp_path, monkeypatch):
    export = _export_module()
    real_export = export.export_inference_weights

    def corrupted_export(source: Path, output_dir: Path) -> Path:
        target = real_export(source, output_dir)
        payload = torch.load(target, map_location="cpu", weights_only=True)
        payload["model_state_dict"]["fc_cough.weight"] += 1.0
        torch.save(payload, target)
        return target

    monkeypatch.setattr(export, "export_inference_weights", corrupted_export)

    assert export.main([str(cough_checkpoint), "--output-dir", str(tmp_path)]) == 1


def test_verify_export_reports_output_mismatch(cough_checkpoint, tmp_path):
    export = _export_module()
    exported = export.export_inference_weights(cough_checkpoint, tmp_path)
    payload = torch.load(exported, map_location="cpu", weights_only=True)
    payload["model_state_dict"]["fc_cough.weight"] += 1.0
    torch.save(payload, exported)

    result = export.verify_export(cough_checkpoint, exported, n_inputs=4)

    assert result["exported_loads_with_weights_only_true"] is True
    assert result["state_dict_tensors_identical"] is False
    assert result["outputs"]["logits"]["allclose"] is False
    assert result["outputs"]["logits"]["max_abs_diff"] > 0.0
    assert result["all_outputs_allclose"] is False
    assert result["passed"] is False


def test_verify_export_fails_when_export_needs_unsafe_load(cough_checkpoint, tmp_path):
    export = _export_module()
    exported = export.export_inference_weights(cough_checkpoint, tmp_path)
    payload = torch.load(exported, map_location="cpu", weights_only=True)
    payload["metrics"] = {"auc": np.float64(0.9)}  # rejected by weights_only=True
    torch.save(payload, exported)

    result = export.verify_export(cough_checkpoint, exported, n_inputs=4)

    # Weights and outputs still match, so only the safe-load gate fails.
    assert result["state_dict_tensors_identical"] is True
    assert result["all_outputs_allclose"] is True
    assert result["exported_loads_with_weights_only_true"] is False
    assert "multiarray.scalar" in result["weights_only_error"]
    assert result["passed"] is False
