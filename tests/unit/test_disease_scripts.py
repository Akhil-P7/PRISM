"""Tests for the held-out disease classifier scripts (viva review T14).

Everything runs on a tiny fake manifest in ``tmp_path``: small random mels, a
fake encoder instead of the ResNet, and a head trained for a few epochs. A fake
TurboVec index metadata file leaves out a few rows, like the 315 Coswara rows
the real index does not contain, so the reconstruction is exercised too.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn as nn

from models.cough_detector.dataset import split_by_subject
from models.disease_classifier.classifier import DISEASE_CLASSES, DiseaseClassifierHead
from scripts import evaluate_disease_classifier as evaluator
from scripts import train_disease_classifier as trainer

SUBJECTS_PER_CLASS = 8
SEGMENTS_PER_SUBJECT = 2


class FakeEncoder(nn.Module):
    """Stands in for CoughDetector: ``encode`` maps a mel to 512 numbers."""

    def __init__(self, n_inputs: int):
        super().__init__()
        torch.manual_seed(0)
        self.proj = nn.Linear(n_inputs, trainer.EMBEDDING_DIM)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x.flatten(1))


UNINDEXED_SUBJECT = "subj-unindexed"  # only rows missing from the index
PARTLY_INDEXED_SUBJECT = "subj-0-0"  # one of its rows is missing from the index


@pytest.fixture
def fake_data(tmp_path: Path) -> dict[str, Path]:
    """Manifest with every disease class plus non-disease ('Unknown') subjects."""
    rng = np.random.default_rng(0)
    (tmp_path / "mel").mkdir()
    rows = []
    labels = list(DISEASE_CLASSES) + ["Unknown"]
    subjects = [
        (f"subj-{i}-{s}", i, label)
        for i, label in enumerate(labels)
        for s in range(SUBJECTS_PER_CLASS)
    ] + [(UNINDEXED_SUBJECT, 0, DISEASE_CLASSES[0])]
    for subject, label_idx, label in subjects:
        for seg in range(SEGMENTS_PER_SUBJECT):
            mel_rel = f"mel/{subject}_seg{seg:03d}.npy"
            mel = rng.normal(loc=label_idx, size=(4, 6)).astype(np.float32)
            np.save(tmp_path / mel_rel, mel)
            rows.append(
                {
                    "recording_id": f"{subject}-rec",
                    "subject_id": subject,
                    "dataset": "ICBHI" if label_idx % 2 else "COUGHVID",
                    "segment_idx": seg,
                    "label": label,
                    "is_cough": label_idx % 2 == 0,
                    "mel_path": mel_rel,
                    "is_silent": False,  # like the rewritten real manifest
                }
            )
    manifest_df = pd.DataFrame(rows)
    manifest = tmp_path / "manifest.csv"
    manifest_df.to_csv(manifest, index=False)
    unindexed = (manifest_df["subject_id"] == UNINDEXED_SUBJECT) | (
        manifest_df["mel_path"] == f"mel/{PARTLY_INDEXED_SUBJECT}_seg001.npy"
    )
    index_metadata = tmp_path / "index_metadata.csv"
    manifest_df.loc[~unindexed, ["subject_id", "mel_path"]].to_csv(
        index_metadata, index=False
    )
    backbone = tmp_path / "fake_backbone.pt"
    backbone.write_bytes(b"stand-in for cough_detector_finetuned.pt")
    return {
        "dir": tmp_path,
        "manifest": manifest,
        "index_metadata": index_metadata,
        "backbone": backbone,
        "split_file": tmp_path / "disease_split.json",
    }


def _ensure(data: dict[str, Path]):
    return trainer.ensure_split(
        data["manifest"], data["split_file"], index_metadata_path=data["index_metadata"]
    )


def _train_checkpoint(data: dict[str, Path], name: str = "head.pt") -> Path:
    splits, split_doc = _ensure(data)
    encoder = FakeEncoder(4 * 6)
    x, y, d = trainer.extract_features(
        encoder, splits["train"], data["dir"], torch.device("cpu")
    )
    model, history = trainer.train_head(
        x, y, d, torch.device("cpu"), epochs=2, batch_size=16
    )
    meta = trainer.checkpoint_metadata(
        split_doc,
        data["split_file"],
        data["backbone"],
        trainer.sha256_file(data["backbone"]),
        len(splits["train"]),
        history,
    )
    return trainer.save_head_checkpoint(model, data["dir"] / name, meta)


def test_split_uses_reconstructed_manifest_and_follows_cnn_split(fake_data):
    splits = trainer.build_disease_split(
        fake_data["manifest"], fake_data["index_metadata"]
    )
    subjects = trainer.subject_lists(splits)
    for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
        assert not set(subjects[a]) & set(subjects[b])

    # Expected: rows missing from the index marked silent, then the CNN split.
    manifest = pd.read_csv(fake_data["manifest"])
    indexed = set(pd.read_csv(fake_data["index_metadata"])["mel_path"])
    manifest.loc[~manifest["mel_path"].isin(indexed), "is_silent"] = True
    reconstructed = fake_data["dir"] / "expected_reconstructed.csv"
    manifest.to_csv(reconstructed, index=False)
    cnn = split_by_subject(reconstructed, seed=trainer.SPLIT_SEED)
    for name in trainer.SPLIT_NAMES:
        assert set(splits[name]["label"]) <= set(DISEASE_CLASSES)
        assert set(subjects[name]) <= set(cnn[name]["subject_id"])
        assert set(splits[name]["mel_path"]) <= indexed
    all_rows = pd.concat(splits.values())
    assert UNINDEXED_SUBJECT not in set(all_rows["subject_id"])
    partly = all_rows[all_rows["subject_id"] == PARTLY_INDEXED_SUBJECT]
    assert partly["segment_idx"].tolist() == [0]


def test_split_file_records_reconstruction(fake_data):
    _, doc = _ensure(fake_data)
    dropped = doc["left_out_by_reconstruction"]
    assert dropped["segments"] == SEGMENTS_PER_SUBJECT + 1
    assert dropped["subject_ids_left_out"] == [UNINDEXED_SUBJECT]
    assert doc["reconstruction"]["rows_remarked_silent"] == SEGMENTS_PER_SUBJECT + 1
    assert doc["disease_test_subjects_by_cnn_split"] == {
        "train": 0,
        "val": 0,
        "test": doc["n_subjects"]["test"],
    }


def test_ensure_split_rejects_different_manifest(fake_data):
    _ensure(fake_data)  # writes the split file
    # Same data minus one subject (as if Colab had another manifest): the
    # subject permutation changes, so the fingerprint must not match.
    manifest = pd.read_csv(fake_data["manifest"])
    manifest[manifest["subject_id"] != "subj-1-3"].to_csv(
        fake_data["manifest"], index=False
    )
    with pytest.raises(ValueError, match="differs"):
        _ensure(fake_data)


def test_ensure_split_rejects_different_index_metadata(fake_data):
    _ensure(fake_data)
    # An index containing every row (no reconstruction) gives another split.
    manifest = pd.read_csv(fake_data["manifest"])
    manifest[["subject_id", "mel_path"]].to_csv(
        fake_data["index_metadata"], index=False
    )
    with pytest.raises(ValueError, match="differs"):
        _ensure(fake_data)


def test_lfs_pointer_index_metadata_is_rejected(fake_data):
    fake_data["index_metadata"].write_text(
        "version https://git-lfs.github.com/spec/v1\noid sha256:abc\nsize 1\n"
    )
    with pytest.raises(ValueError, match="LFS pointer"):
        trainer.build_disease_split(fake_data["manifest"], fake_data["index_metadata"])


def test_main_trains_only_on_train_split_rows(fake_data, monkeypatch, tmp_path):
    import models.cough_detector.model as model_module
    import models.shared.checkpoint as checkpoint_module

    monkeypatch.setattr(
        model_module, "CoughDetector", lambda **_: FakeEncoder(4 * 6), raising=True
    )
    monkeypatch.setattr(
        checkpoint_module, "load_checkpoint", lambda *a, **k: {}, raising=True
    )
    extracted: list[list[str]] = []
    real_extract = trainer.extract_features

    def spy_extract(encoder, df, *args, **kwargs):
        extracted.append(df["mel_path"].tolist())
        return real_extract(encoder, df, *args, **kwargs)

    fed: dict[str, int] = {}
    real_train_head = trainer.train_head

    def spy_train_head(features, labels, domains, device, **kwargs):
        fed["n"] = len(features)
        return real_train_head(features, labels, domains, device, **kwargs, epochs=2)

    monkeypatch.setattr(trainer, "extract_features", spy_extract)
    monkeypatch.setattr(trainer, "train_head", spy_train_head)
    output = tmp_path / "h.pt"
    assert (
        trainer.main(
            [
                "--manifest",
                str(fake_data["manifest"]),
                "--features-dir",
                str(fake_data["dir"]),
                "--backbone",
                str(fake_data["backbone"]),
                "--split-file",
                str(fake_data["split_file"]),
                "--index-metadata",
                str(fake_data["index_metadata"]),
                "--output",
                str(output),
                "--device",
                "cpu",
            ]
        )
        == 0
    )
    splits, doc = _ensure(fake_data)  # re-check against the file main() wrote
    assert extracted[0] == splits["train"]["mel_path"].tolist()
    test_paths = set(splits["test"]["mel_path"]) | set(splits["val"]["mel_path"])
    assert not set(extracted[0]) & test_paths
    assert fed["n"] == doc["segments"]["train"]
    meta = torch.load(output, weights_only=True)["metadata"]
    assert meta["n_train_segments"] == doc["segments"]["train"]
    assert meta["trained_on_splits"] == ["train"]
    assert meta["split_sha256"] == doc["split_sha256"]


def test_split_file_records_counts_and_detects_edits(fake_data):
    _, doc = _ensure(fake_data)
    loaded = trainer.load_split_file(fake_data["split_file"])
    assert loaded["split_sha256"] == doc["split_sha256"]
    for name in trainer.SPLIT_NAMES:
        counts = loaded["per_class"][name]
        assert list(counts) == list(DISEASE_CLASSES)  # zero classes kept
        assert sum(c["segments"] for c in counts.values()) == loaded["segments"][name]
    zero = [
        c for c in DISEASE_CLASSES if loaded["per_class"]["test"][c]["subjects"] == 0
    ]
    assert loaded["classes_with_zero_test_support"] == zero
    assert "stratified_group_kfold" in loaded["alternatives_not_used"]

    # Moving a test subject into train must be caught by the fingerprint.
    edited = json.loads(fake_data["split_file"].read_text(encoding="utf-8"))
    edited["subjects"]["train"].append(edited["subjects"]["test"].pop())
    fake_data["split_file"].write_text(json.dumps(edited), encoding="utf-8")
    with pytest.raises(ValueError, match="split_sha256"):
        trainer.load_split_file(fake_data["split_file"])


def test_evaluator_refuses_plain_state_dict(fake_data):
    _, doc = _ensure(fake_data)
    plain = fake_data["dir"] / "disease_classifier_v1_like.pt"
    torch.save(
        DiseaseClassifierHead(num_classes=len(DISEASE_CLASSES)).state_dict(), plain
    )
    with pytest.raises(evaluator.CheckpointProvenanceError, match="no split metadata"):
        evaluator.load_head_for_evaluation(
            plain, doc, trainer.sha256_file(fake_data["backbone"])
        )


def test_evaluator_refuses_other_split_or_backbone(fake_data):
    checkpoint = _train_checkpoint(fake_data)
    doc = trainer.load_split_file(fake_data["split_file"])
    sha = trainer.sha256_file(fake_data["backbone"])
    evaluator.load_head_for_evaluation(checkpoint, doc, sha)  # accepted

    with pytest.raises(evaluator.CheckpointProvenanceError, match="split"):
        evaluator.load_head_for_evaluation(
            checkpoint, {**doc, "split_sha256": "0" * 64}, sha
        )
    with pytest.raises(evaluator.CheckpointProvenanceError, match="backbone"):
        evaluator.load_head_for_evaluation(checkpoint, doc, "f" * 64)


def test_never_overwrites_a_checkpoint(fake_data):
    checkpoint = _train_checkpoint(fake_data)
    with pytest.raises(FileExistsError):
        trainer.save_head_checkpoint(
            nn.Module(), checkpoint, {}  # type: ignore[arg-type]
        )


def test_evaluate_reports_per_class_metrics_on_test_subjects(fake_data):
    checkpoint = _train_checkpoint(fake_data)
    doc = trainer.load_split_file(fake_data["split_file"])
    result = evaluator.evaluate(
        checkpoint,
        fake_data["split_file"],
        fake_data["manifest"],
        fake_data["dir"],
        FakeEncoder(4 * 6),
        trainer.sha256_file(fake_data["backbone"]),
        torch.device("cpu"),
        index_metadata_path=fake_data["index_metadata"],
    )
    assert result["split_sha256"] == doc["split_sha256"]
    assert result["n_segments"] == doc["segments"]["test"]
    assert result["n_test_subjects"] == doc["n_subjects"]["test"]
    assert list(result["per_class"]) == list(DISEASE_CLASSES)
    for cls, row in result["per_class"].items():
        assert set(row) == {"precision", "recall", "f1", "support", "predicted"}
        assert row["support"] == doc["per_class"]["test"][cls]["segments"]
        if row["support"] == 0:
            assert row["recall"] is None and row["f1"] is None
        else:
            assert 0.0 <= row["recall"] <= 1.0
    matrix = np.array(result["confusion_matrix"]["matrix"])
    assert matrix.shape == (len(DISEASE_CLASSES), len(DISEASE_CLASSES))
    assert matrix.sum() == result["n_segments"]
    assert matrix.sum(axis=1).tolist() == [
        result["per_class"][c]["support"] for c in DISEASE_CLASSES
    ]
    json.dumps(result)  # serialisable as written by main()


def test_compute_metrics_marks_undefined_values():
    # 3 classes; class 2 has no true samples and is never predicted.
    metrics = evaluator.compute_metrics([0, 0, 1, 1], [0, 1, 1, 1], ["a", "b", "c"])
    assert metrics["per_class"]["a"] == {
        "precision": 1.0,
        "recall": 0.5,
        "f1": pytest.approx(2 / 3),
        "support": 2,
        "predicted": 1,
    }
    assert metrics["per_class"]["c"]["support"] == 0
    assert metrics["per_class"]["c"]["recall"] is None
    assert metrics["per_class"]["c"]["precision"] is None
    assert metrics["zero_support_classes"] == ["c"]
    assert metrics["confusion_matrix"]["matrix"] == [[1, 1, 0], [0, 2, 0], [0, 0, 0]]
