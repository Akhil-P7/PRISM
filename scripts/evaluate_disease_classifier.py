"""
PRISM - Held-out evaluation of the disease classifier (viva review T14).

The old version of this script sampled 200 segments per class from the same
manifest the head was trained on, so it measured training accuracy. This
version:

* evaluates only the **test subjects** listed in ``evaluation/disease_split.json``
  (written by ``scripts/train_disease_classifier.py``). The test rows are
  recomputed with the same reconstruction as training (manifest rows absent
  from ``retrieval/vector_store/index_metadata.csv`` count as silent) and must
  give the split file's fingerprint and per-class counts;
* refuses a checkpoint unless its metadata names that split (same
  ``split_sha256``), says it was trained on the train split only, and names the
  backbone file actually used for features (same SHA-256). The existing
  ``models/checkpoints/disease_classifier_v1.pt`` is a plain state_dict trained
  on every labelled segment, so it is refused;
* reports per-class precision, recall, F1 and support plus the confusion matrix
  (rows = true class, columns = predicted class, order = ``DISEASE_CLASSES``).
  Classes with no test subjects are listed with support 0 and ``null`` recall /
  F1 rather than being dropped.

Usage (from the repo root)::

    python -m scripts.evaluate_disease_classifier \\
        --checkpoint OUT/disease_classifier_split.pt \\
        --output evaluation/disease_classifier_eval.json
"""

from __future__ import annotations

import argparse
import datetime
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from loguru import logger

from models.disease_classifier.classifier import DISEASE_CLASSES, DiseaseClassifierHead
from scripts.train_disease_classifier import (
    CHECKPOINT_FORMAT,
    DEFAULT_BACKBONE,
    DEFAULT_FEATURES_DIR,
    DEFAULT_INDEX_METADATA,
    DEFAULT_MANIFEST,
    DEFAULT_SPLIT_FILE,
    EMBEDDING_DIM,
    build_disease_split,
    check_split_matches,
    class_counts,
    extract_features,
    load_split_file,
    sha256_file,
)

DEFAULT_OUTPUT = Path("evaluation/disease_classifier_eval.json")


class CheckpointProvenanceError(RuntimeError):
    """The checkpoint cannot be shown to exclude the test subjects."""


def load_head_for_evaluation(
    checkpoint_path: str | Path,
    split_doc: dict[str, Any],
    backbone_sha256: str,
    device: torch.device | str = "cpu",
) -> tuple[DiseaseClassifierHead, dict[str, Any]]:
    """Load a head only if its metadata proves it was trained without test data."""
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    if not isinstance(checkpoint, dict) or "metadata" not in checkpoint:
        raise CheckpointProvenanceError(
            f"{checkpoint_path} has no split metadata. It is probably a plain "
            "state_dict like disease_classifier_v1.pt, which was trained on all "
            "labelled segments, so any score on the test subjects would be "
            "training accuracy. Retrain with scripts/train_disease_classifier.py."
        )
    if checkpoint.get("format") != CHECKPOINT_FORMAT:
        raise CheckpointProvenanceError(
            f"{checkpoint_path}: format {checkpoint.get('format')!r}, "
            f"expected {CHECKPOINT_FORMAT!r}"
        )
    meta = checkpoint["metadata"]
    if meta.get("split_sha256") != split_doc["split_sha256"]:
        raise CheckpointProvenanceError(
            f"{checkpoint_path} was trained on split {meta.get('split_sha256')}, "
            f"but the split file has {split_doc['split_sha256']}"
        )
    if list(meta.get("trained_on_splits", [])) != ["train"]:
        raise CheckpointProvenanceError(
            f"{checkpoint_path} metadata says trained_on_splits="
            f"{meta.get('trained_on_splits')}; only ['train'] can be evaluated"
        )
    if meta.get("backbone_sha256") != backbone_sha256:
        raise CheckpointProvenanceError(
            f"{checkpoint_path} was trained on features of backbone "
            f"{meta.get('backbone')} ({str(meta.get('backbone_sha256'))[:12]}), "
            f"not the backbone given here ({backbone_sha256[:12]})"
        )
    if list(meta.get("disease_classes", [])) != list(DISEASE_CLASSES):
        raise CheckpointProvenanceError(
            f"{checkpoint_path} class list differs from DISEASE_CLASSES"
        )
    head = DiseaseClassifierHead(
        input_dim=EMBEDDING_DIM, num_classes=len(DISEASE_CLASSES)
    )
    head.load_state_dict(checkpoint["model_state_dict"])
    head.to(device).eval()
    return head, meta


def select_test_rows(
    manifest_path: str | Path,
    split_doc: dict[str, Any],
    index_metadata_path: str | Path = DEFAULT_INDEX_METADATA,
) -> pd.DataFrame:
    """Disease rows of the test subjects, recomputed exactly as for training.

    The split is rebuilt from the manifest and index metadata (the T15
    reconstruction) and must match the split file's fingerprint and per-class
    counts. Filtering the raw manifest by subject ID instead would also pick up
    the unindexed rows that the reconstruction treats as silent.
    """
    splits = build_disease_split(manifest_path, index_metadata_path)
    check_split_matches(splits, split_doc, f"{manifest_path} + {index_metadata_path}")
    test = splits["test"].copy()
    leaked = set(test["subject_id"].astype(str)) & (
        set(split_doc["subjects"]["train"]) | set(split_doc["subjects"]["val"])
    )
    if leaked:  # cannot happen with a valid split file; checked anyway
        raise ValueError(f"{len(leaked)} test subjects are also train/val subjects")
    if class_counts(test) != split_doc["per_class"]["test"]:
        raise ValueError(
            "Per-class test counts in this manifest differ from the split file; "
            "is this the manifest the split was made from?"
        )
    return test


def compute_metrics(
    y_true: Sequence[int] | np.ndarray,
    y_pred: Sequence[int] | np.ndarray,
    class_names: Sequence[str] = DISEASE_CLASSES,
) -> dict[str, Any]:
    """Per-class precision/recall/F1/support and the confusion matrix.

    Undefined values are ``None`` instead of 0: recall and F1 of a class with
    no test segments, precision of a class that was never predicted.
    """
    from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

    labels = list(range(len(class_names)))
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    per_class: dict[str, dict[str, Any]] = {}
    for i, name in enumerate(class_names):
        n_true = int(support[i])
        n_pred = int(cm[:, i].sum())
        per_class[name] = {
            "precision": float(precision[i]) if n_pred > 0 else None,
            "recall": float(recall[i]) if n_true > 0 else None,
            "f1": float(f1[i]) if n_true > 0 else None,
            "support": n_true,
            "predicted": n_pred,
        }
    supported = [name for name in class_names if per_class[name]["support"] > 0]
    macro_f1 = (
        float(np.mean([per_class[n]["f1"] for n in supported])) if supported else None
    )
    return {
        "n_segments": len(y_true),
        "accuracy": float((y_true == y_pred).mean()) if len(y_true) else None,
        "macro_f1_supported_classes": macro_f1,
        "supported_classes": supported,
        "zero_support_classes": [n for n in class_names if n not in supported],
        "per_class": per_class,
        "confusion_matrix": {
            "rows": "true class",
            "columns": "predicted class",
            "labels": list(class_names),
            "matrix": cm.astype(int).tolist(),
        },
    }


@torch.no_grad()
def predict(
    encoder: nn.Module,
    head: nn.Module,
    df: pd.DataFrame,
    features_dir: str | Path,
    device: torch.device,
    batch_size: int = 128,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (true, predicted) class indices for every row of ``df``."""
    feats, labels, _ = extract_features(encoder, df, features_dir, device, batch_size)
    head.eval()
    preds = head(feats.to(device)).argmax(dim=1).cpu().numpy()
    return labels.numpy(), preds


def evaluate(
    checkpoint_path: str | Path,
    split_file: str | Path,
    manifest_path: str | Path,
    features_dir: str | Path,
    encoder: nn.Module,
    backbone_sha256: str,
    device: torch.device,
    batch_size: int = 128,
    index_metadata_path: str | Path = DEFAULT_INDEX_METADATA,
) -> dict[str, Any]:
    """Evaluate a split-trained head on the test subjects only."""
    split_doc = load_split_file(split_file)
    head, meta = load_head_for_evaluation(
        checkpoint_path, split_doc, backbone_sha256, device
    )
    test = select_test_rows(manifest_path, split_doc, index_metadata_path)
    y_true, y_pred = predict(encoder, head, test, features_dir, device, batch_size)
    metrics = compute_metrics(y_true, y_pred)
    return {
        "checkpoint": Path(checkpoint_path).as_posix(),
        "checkpoint_created_utc": meta.get("created_utc"),
        "backbone": meta.get("backbone"),
        "backbone_sha256": backbone_sha256,
        "split_file": Path(split_file).as_posix(),
        "split_sha256": split_doc["split_sha256"],
        "evaluated_on": "test subjects only (segment level)",
        "n_test_subjects": int(test["subject_id"].nunique()),
        "test_per_class": split_doc["per_class"]["test"],
        "evaluated_utc": datetime.datetime.now(datetime.UTC).isoformat(),
        **metrics,
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--backbone", type=Path, default=DEFAULT_BACKBONE)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--features-dir", type=Path, default=DEFAULT_FEATURES_DIR)
    parser.add_argument("--split-file", type=Path, default=DEFAULT_SPLIT_FILE)
    parser.add_argument("--index-metadata", type=Path, default=DEFAULT_INDEX_METADATA)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--device", default=None)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    device = torch.device(
        args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    )
    from models.cough_detector.model import CoughDetector
    from models.shared.checkpoint import load_checkpoint

    # Check provenance before the slow part (loading the CNN, reading mels).
    split_doc = load_split_file(args.split_file)
    backbone_sha256 = sha256_file(args.backbone)
    load_head_for_evaluation(args.checkpoint, split_doc, backbone_sha256, device)

    cnn = CoughDetector(pretrained=False)
    load_checkpoint(args.backbone, cnn, device=device)
    cnn = cnn.to(device)
    result = evaluate(
        args.checkpoint,
        args.split_file,
        args.manifest,
        args.features_dir,
        cnn,
        backbone_sha256,
        device,
        args.batch_size,
        args.index_metadata,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    logger.info(f"Wrote {args.output}")
    for name, row in result["per_class"].items():
        logger.info(f"{name:15s} {row}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
