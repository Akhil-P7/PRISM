"""
PRISM - Disease classifier training on a subject-level split (viva review T14).

What this replaces
------------------
``notebooks/PRISM_Disease_Classification.ipynb`` trained the disease head on
*every* labelled segment, so ``models/checkpoints/disease_classifier_v1.pt`` has
no held-out data. The old version of this script trained on random numbers; it
now lives in ``scripts/examples/domain_adversarial_mock_demo.py``.

What this script does (same method as the notebook, cells 3-4)
--------------------------------------------------------------
* Labels: manifest rows that are not silent and whose ``label`` is one of the 9
  ``DISEASE_CLASSES``.
* Features: ``F.normalize(cnn.encode(mel), dim=1)`` from
  ``cough_detector_finetuned.pt`` in eval mode, mel z-scored per sample.
* Domain label: 0.0 for ICBHI (stethoscope), 1.0 otherwise (smartphone).
* Model: ``UnifiedUniversalClassifier`` (disease head + domain discriminator with
  gradient reversal), Adam lr 1e-3, batch 64, 25 epochs, alpha schedule
  ``2 / (1 + exp(-10 p)) - 1``, class-weighted cross-entropy ('balanced') +
  BCE domain loss. The final-epoch head is saved (the notebook had no model
  selection, so none is added here).

The data is the change: the head is trained on **train subjects only**.

Which subjects are "train"? The cough CNN split its data with
``split_by_subject(seed=42)`` (70/15/15 by subject, silent rows dropped). That
split depends on which manifest rows are non-silent, and
``datasets/features/manifest.csv`` was rewritten after the CNN was trained: it
now marks every row non-silent, adding 315 Coswara rows (and 15 subjects) that
the TurboVec index, built from the training-era non-silent rows, does not
contain. Splitting the current file would reshuffle the subjects. So this script
uses the same reconstruction as T15 (``evaluation/per_dataset_eval.py``,
``reconstruct_training_manifest``): manifest rows whose ``mel_path`` is not in
``retrieval/vector_store/index_metadata.csv`` are treated as silent, then
``models.cough_detector.dataset.split_by_subject(seed=42)`` is run on the whole
reconstructed manifest and filtered to disease labels afterwards. Disease test
subjects are therefore test subjects of the reconstructed CNN split. T15 found
that this reconstruction reproduces every metric in
``models/checkpoints/finetune_eval.json`` -> ``clean_test`` exactly
(``evaluation/per_dataset_eval.json``), which is strong evidence that it is the
fine-tune's split; the base CNN used the same function and seed, but no saved
number confirms its split separately. Disease subjects that occur only in the
315 unindexed rows are dropped and counted in the split file.

The subject IDs, per-class counts and a fingerprint are written to
``evaluation/disease_split.json``; the checkpoint records that fingerprint, and
``scripts/evaluate_disease_classifier.py`` refuses any checkpoint that does not
carry it.

Implementation differences from the notebook that do not change the method:
features are computed once instead of per batch (the CNN is frozen in eval
mode, so the vectors are the same), shuffling is seeded, alpha uses
``math.exp`` instead of ``torch.exp``, and a final batch of exactly one sample is
dropped (BatchNorm1d cannot train on it; with the committed split it does not
occur).

Usage (from the repo root)::

    # write / check the split file only (no training, CPU is fine)
    python -m scripts.train_disease_classifier --write-split-only

    # train (GPU recommended; see notebooks/RETRAIN_NOTES.md)
    python -m scripts.train_disease_classifier --output OUT/disease_classifier_split.pt
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import inspect
import json
import math
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from loguru import logger
from torch.nn.functional import cross_entropy, normalize, pad
from torch.utils.data import DataLoader, Dataset, TensorDataset

from evaluation.per_dataset_eval import reconstruct_training_manifest
from models.cough_detector.dataset import split_by_subject
from models.disease_classifier.classifier import (
    DISEASE_CLASSES,
    UnifiedUniversalClassifier,
)

# ── Fixed settings ───────────────────────────────────────────────────────────
SPLIT_SEED = 42
SPLIT_NAMES = ("train", "val", "test")
SPLIT_SCHEMA = "prism-disease-split-v2"
CHECKPOINT_FORMAT = "prism-disease-head-v1"
SPLIT_FUNCTION = "models.cough_detector.dataset.split_by_subject"

DEFAULT_MANIFEST = Path("datasets/features/manifest.csv")
DEFAULT_FEATURES_DIR = Path("datasets/features")
DEFAULT_BACKBONE = Path("models/checkpoints/cough_detector_finetuned.pt")
DEFAULT_SPLIT_FILE = Path("evaluation/disease_split.json")
DEFAULT_INDEX_METADATA = Path("retrieval/vector_store/index_metadata.csv")

# Hyperparameters copied from notebooks/PRISM_Disease_Classification.ipynb.
# Do not tune them here: the point of T14 is to measure the same method on
# held-out subjects.
EMBEDDING_DIM = 512
EPOCHS = 25
LEARNING_RATE = 1e-3
BATCH_SIZE = 64

# The stratified-group alternative recorded in the split file (not used for
# training): 7 folds -> one fold is ~1/7 = 14% of subjects, close to the 15%
# test share of split_by_subject.
ALTERNATIVE_N_SPLITS = 7


# ── Split ────────────────────────────────────────────────────────────────────
def sha256_file(path: str | Path) -> str:
    """Return the hex SHA-256 of a file (streamed)."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def disease_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Rows the notebook trained on: not silent, label in DISEASE_CLASSES."""
    return df[(~df["is_silent"].astype(bool)) & (df["label"].isin(DISEASE_CLASSES))]


@dataclass
class SplitResult:
    """Everything derived from one reconstruction + split of the manifest."""

    disease: dict[str, pd.DataFrame]  # disease rows per split
    cnn: dict[str, pd.DataFrame]  # all non-silent rows per split (CNN split)
    reconstructed: pd.DataFrame  # manifest with unindexed rows marked silent
    reconstruction: dict[str, Any]  # summary from reconstruct_training_manifest
    dropped: dict[str, Any]  # disease rows/subjects lost to the reconstruction


def read_index_metadata(path: str | Path) -> pd.DataFrame:
    """Read the ``mel_path`` column of the TurboVec index metadata."""
    with open(path, "rb") as handle:
        head = handle.read(200)
    if head.startswith(b"version https://git-lfs"):
        raise ValueError(
            f"{path} is a Git LFS pointer, not the CSV. Run `git lfs pull` or copy "
            "the real file (about 19 MB)."
        )
    return pd.read_csv(path, usecols=["mel_path"])


def _dropped_disease_rows(
    manifest: pd.DataFrame, reconstructed: pd.DataFrame
) -> dict[str, Any]:
    """Disease rows that are non-silent in the manifest but not in the index."""
    before = disease_rows(manifest)
    after = disease_rows(reconstructed)
    lost = before[~before.index.isin(after.index)]
    kept_subjects = set(after["subject_id"])
    gone = lost[~lost["subject_id"].isin(kept_subjects)]
    return {
        "rule": (
            "disease rows absent from the TurboVec index are treated as silent; "
            "subjects with no remaining rows are left out of every split"
        ),
        "segments": len(lost),
        "segments_per_class": {
            str(k): int(v) for k, v in lost["label"].value_counts().items()
        },
        "subjects_left_out": int(gone["subject_id"].nunique()),
        "subjects_left_out_per_class": {
            str(k): int(v)
            for k, v in gone.groupby("label")["subject_id"].nunique().items()
        },
        "subject_ids_left_out": sorted(str(s) for s in gone["subject_id"].unique()),
    }


def compute_split(
    manifest_path: str | Path,
    index_metadata_path: str | Path = DEFAULT_INDEX_METADATA,
    seed: int = SPLIT_SEED,
) -> SplitResult:
    """Reconstruct the training manifest, split it by subject, keep disease rows.

    Uses ``reconstruct_training_manifest`` from ``evaluation/per_dataset_eval.py``
    (the T15 reconstruction) so the cough evaluation and the disease split agree.
    ``split_by_subject`` reads a CSV, so the reconstructed manifest is written to
    a temporary file first, as T15 does.
    """
    manifest = pd.read_csv(manifest_path)
    reconstructed, info = reconstruct_training_manifest(
        manifest, read_index_metadata(index_metadata_path)
    )
    with tempfile.TemporaryDirectory() as tmp:
        rec_path = Path(tmp) / "manifest_reconstructed.csv"
        reconstructed.to_csv(rec_path, index=False)
        cnn = split_by_subject(rec_path, seed=seed)
    disease = {name: disease_rows(cnn[name]).copy() for name in SPLIT_NAMES}
    return SplitResult(
        disease=disease,
        cnn=cnn,
        reconstructed=reconstructed,
        reconstruction=info,
        dropped=_dropped_disease_rows(manifest, reconstructed),
    )


def build_disease_split(
    manifest_path: str | Path,
    index_metadata_path: str | Path = DEFAULT_INDEX_METADATA,
    seed: int = SPLIT_SEED,
) -> dict[str, pd.DataFrame]:
    """Disease rows per split of the reconstructed CNN split."""
    return compute_split(manifest_path, index_metadata_path, seed).disease


def subject_lists(splits: dict[str, pd.DataFrame]) -> dict[str, list[str]]:
    """Sorted unique subject IDs per split, as strings."""
    return {
        name: sorted(str(s) for s in splits[name]["subject_id"].unique())
        for name in SPLIT_NAMES
    }


def split_fingerprint(subjects: dict[str, list[str]]) -> str:
    """SHA-256 of the canonical JSON of the per-split subject lists."""
    canonical = {name: sorted(subjects[name]) for name in SPLIT_NAMES}
    payload = json.dumps(canonical, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def class_counts(df: pd.DataFrame) -> dict[str, dict[str, int]]:
    """Subjects and segments per class; zero entries are kept explicitly."""
    counts: dict[str, dict[str, int]] = {}
    for cls in DISEASE_CLASSES:
        rows = df[df["label"] == cls]
        counts[cls] = {
            "subjects": int(rows["subject_id"].nunique()),
            "segments": len(rows),
        }
    return counts


def assert_no_subject_overlap(subjects: dict[str, list[str]]) -> None:
    """Raise if any subject appears in more than one split."""
    for i, first in enumerate(SPLIT_NAMES):
        for second in SPLIT_NAMES[i + 1 :]:
            shared = set(subjects[first]) & set(subjects[second])
            if shared:
                raise ValueError(
                    f"{len(shared)} subjects are in both {first} and {second}, "
                    f"e.g. {sorted(shared)[:3]}"
                )


def stratified_group_alternative(
    disease_df: pd.DataFrame,
    cnn_subject_split: dict[str, str],
    seed: int = SPLIT_SEED,
    n_splits: int = ALTERNATIVE_N_SPLITS,
) -> dict[str, Any]:
    """Per-class test support a StratifiedGroupKFold split WOULD give.

    Not used for training. Recorded so the student can compare it with the
    CNN-consistent split. The cost is reported too: how many of its test
    subjects were in the cough CNN's train or val split (the backbone was
    trained / selected on them).
    """
    import warnings

    from sklearn.model_selection import StratifiedGroupKFold

    df = disease_df.reset_index(drop=True)
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    with warnings.catch_warnings():
        # sklearn warns that the rarest class has fewer members than n_splits.
        warnings.simplefilter("ignore", UserWarning)
        _, test_idx = next(splitter.split(df, df["label"], df["subject_id"]))
    test = df.iloc[test_idx]
    test_subjects = [str(s) for s in test["subject_id"].unique()]
    origin = {name: 0 for name in SPLIT_NAMES}
    for sid in test_subjects:
        origin[cnn_subject_split[sid]] += 1
    return {
        "method": (
            f"sklearn StratifiedGroupKFold(n_splits={n_splits}, shuffle=True, "
            f"random_state={seed}) on the reconstructed disease rows, y=label, "
            "groups=subject_id; fold 0 as test"
        ),
        "used_for_training": False,
        "test_per_class": class_counts(test),
        "test_subjects_by_cnn_split": origin,
    }


def merged_val_test_alternative(splits: dict[str, pd.DataFrame]) -> dict[str, Any]:
    """Per-class support if the disease test set were CNN val + CNN test.

    The disease head has no model selection, so its val split is only used for
    monitoring. Folding it into test keeps the backbone's training subjects out
    of the test set (CNN val subjects were only used for CNN checkpoint
    selection, not gradient updates).
    """
    merged = pd.concat([splits["val"], splits["test"]])
    return {
        "method": "disease test = CNN val subjects + CNN test subjects",
        "used_for_training": False,
        "test_per_class": class_counts(merged),
    }


def describe_split(
    result: SplitResult,
    manifest_path: str | Path,
    index_metadata_path: str | Path,
    seed: int = SPLIT_SEED,
    *,
    include_alternatives: bool = True,
) -> dict[str, Any]:
    """Build the JSON document saved as evaluation/disease_split.json."""
    splits = result.disease
    subjects = subject_lists(splits)
    assert_no_subject_overlap(subjects)
    params = inspect.signature(split_by_subject).parameters
    per_split = {name: class_counts(splits[name]) for name in SPLIT_NAMES}
    total = pd.concat([splits[name] for name in SPLIT_NAMES])
    zero_test = [c for c in DISEASE_CLASSES if per_split["test"][c]["subjects"] == 0]
    cnn_subject_split = {
        str(sid): name
        for name in SPLIT_NAMES
        for sid in result.cnn[name]["subject_id"].unique()
    }
    # By construction every disease test subject is a CNN test subject; the
    # count is recomputed here so the file shows it rather than asserting it.
    test_by_cnn = {name: 0 for name in SPLIT_NAMES}
    for sid in subjects["test"]:
        test_by_cnn[cnn_subject_split[sid]] += 1
    doc: dict[str, Any] = {
        "schema": SPLIT_SCHEMA,
        "split_function": SPLIT_FUNCTION,
        "manifest_reconstruction": (
            "evaluation.per_dataset_eval.reconstruct_training_manifest: manifest "
            "rows whose mel_path is not in the TurboVec index metadata are "
            "treated as silent"
        ),
        "seed": seed,
        "train_ratio": params["train_ratio"].default,
        "val_ratio": params["val_ratio"].default,
        "how": (
            "The current manifest marks every row non-silent, including 315 "
            "Coswara rows missing from the TurboVec index, which was built from "
            "the training-era non-silent rows. Those rows are treated as silent "
            "(the T15 reconstruction), then split_by_subject() is run on the "
            "whole reconstructed manifest and restricted to rows whose label is "
            "in DISEASE_CLASSES. Disease test subjects are therefore test "
            "subjects of the reconstructed CNN split. evaluation/"
            "per_dataset_eval.json shows that this reconstruction reproduces "
            "models/checkpoints/finetune_eval.json clean_test exactly, which "
            "supports that it is the fine-tune's split; it is not proof, and no "
            "saved number confirms the base CNN's split separately (same "
            "function and seed)."
        ),
        "manifest": {
            "file": Path(manifest_path).name,
            "sha256": sha256_file(manifest_path),
        },
        "index_metadata": {
            "file": Path(index_metadata_path).as_posix(),
            "sha256": sha256_file(index_metadata_path),
        },
        "reconstruction": result.reconstruction,
        "cnn_split_all_labels": {
            "segments": {name: len(result.cnn[name]) for name in SPLIT_NAMES},
            "n_subjects": {
                name: int(result.cnn[name]["subject_id"].nunique())
                for name in SPLIT_NAMES
            },
        },
        "disease_test_subjects_by_cnn_split": test_by_cnn,
        "left_out_by_reconstruction": result.dropped,
        "disease_classes": list(DISEASE_CLASSES),
        "split_sha256": split_fingerprint(subjects),
        "segments": {name: len(splits[name]) for name in SPLIT_NAMES},
        "n_subjects": {name: len(subjects[name]) for name in SPLIT_NAMES},
        "per_class": per_split,
        "per_class_total": class_counts(total),
        "classes_with_zero_test_support": zero_test,
    }
    if include_alternatives:
        doc["alternatives_not_used"] = {
            "stratified_group_kfold": stratified_group_alternative(
                disease_rows(result.reconstructed), cnn_subject_split, seed=seed
            ),
            "cnn_val_plus_test": merged_val_test_alternative(splits),
        }
    doc["subjects"] = subjects
    return doc


def write_split_file(doc: dict[str, Any], path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8", newline="\n")
    return path


def load_split_file(path: str | Path) -> dict[str, Any]:
    """Load a split file and check its subject lists still match its hash."""
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    if doc.get("schema") != SPLIT_SCHEMA:
        raise ValueError(f"{path} is not a {SPLIT_SCHEMA} file")
    recomputed = split_fingerprint(doc["subjects"])
    if recomputed != doc["split_sha256"]:
        raise ValueError(
            f"{path}: subject lists do not match split_sha256 "
            f"({recomputed} != {doc['split_sha256']}); the file was edited"
        )
    assert_no_subject_overlap(doc["subjects"])
    return doc


def check_split_matches(
    splits: dict[str, pd.DataFrame], doc: dict[str, Any], source: str
) -> None:
    """Raise unless ``splits`` has the subject fingerprint recorded in ``doc``."""
    fingerprint = split_fingerprint(subject_lists(splits))
    if fingerprint != doc["split_sha256"]:
        raise ValueError(
            f"The split recomputed from {source} ({fingerprint}) differs from the "
            f"split file ({doc['split_sha256']}). Check that the manifest and "
            "index metadata are the ones the split file was made from."
        )


def ensure_split(
    manifest_path: str | Path,
    split_file: str | Path,
    seed: int = SPLIT_SEED,
    *,
    index_metadata_path: str | Path = DEFAULT_INDEX_METADATA,
    overwrite: bool = False,
) -> tuple[dict[str, pd.DataFrame], dict[str, Any]]:
    """Recompute the split; write it, or check it against the existing file.

    An existing file whose fingerprint differs (e.g. a different manifest) is an
    error unless ``overwrite`` is set, so training can never silently use a
    split other than the committed one.
    """
    result = compute_split(manifest_path, index_metadata_path, seed=seed)
    split_file = Path(split_file)
    if split_file.exists() and not overwrite:
        doc = load_split_file(split_file)
        check_split_matches(
            result.disease, doc, f"{manifest_path} + {index_metadata_path}"
        )
        if sha256_file(manifest_path) != doc["manifest"]["sha256"]:
            logger.warning(
                "Manifest bytes differ from the split file's manifest, but the "
                "subject split is identical; continuing."
            )
        logger.info(f"Using existing split {split_file} ({doc['split_sha256'][:12]})")
        return result.disease, doc
    doc = describe_split(result, manifest_path, index_metadata_path, seed=seed)
    write_split_file(doc, split_file)
    logger.info(f"Wrote {split_file} ({doc['split_sha256'][:12]})")
    return result.disease, doc


# ── Features ─────────────────────────────────────────────────────────────────
class MelDataset(Dataset):
    """Manifest rows -> (z-scored mel, label index, domain), as in the notebook."""

    def __init__(self, df: pd.DataFrame, features_dir: str | Path):
        self.data = df.to_dict("records")
        self.features_dir = Path(features_dir)
        self.label_map = {name: i for i, name in enumerate(DISEASE_CLASSES)}

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int, float]:
        row = self.data[idx]
        mel = np.load(self.features_dir / row["mel_path"])
        mel_tensor = torch.from_numpy(mel).float().unsqueeze(0)
        mean = mel_tensor.mean()
        std = mel_tensor.std().clamp(min=1e-6)
        mel_tensor = (mel_tensor - mean) / std
        # Domain: 1.0 for smartphone (COUGHVID/Coswara), 0.0 for stethoscope (ICBHI)
        domain = 0.0 if row["dataset"] == "ICBHI" else 1.0
        return mel_tensor, self.label_map[row["label"]], domain


def collate_fn(
    batch: Sequence[tuple[torch.Tensor, int, float]],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Right-pad mels to the longest in the batch (all are 128x94 in practice)."""
    mels, labels, domains = zip(*batch, strict=True)
    max_len = max(m.shape[2] for m in mels)
    padded = [pad(m, (0, max_len - m.shape[2])) for m in mels]
    return (
        torch.stack(padded),
        torch.tensor(labels, dtype=torch.long),
        torch.tensor(domains, dtype=torch.float32),
    )


@torch.no_grad()
def extract_features(
    encoder: nn.Module,
    df: pd.DataFrame,
    features_dir: str | Path,
    device: torch.device,
    batch_size: int = 128,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """L2-normalised ``encoder.encode()`` features for every row of ``df``.

    The notebook computed these inside the training loop with the CNN in eval
    mode and no gradients, which is deterministic, so computing them once gives
    the same vectors.
    """
    encoder.eval()
    loader = DataLoader(
        MelDataset(df, features_dir),
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_fn,
    )
    feats, labels, domains = [], [], []
    for mels, y, d in loader:
        emb = encoder.encode(mels.to(device))  # type: ignore[operator]
        feats.append(normalize(emb, p=2, dim=1).cpu())
        labels.append(y)
        domains.append(d)
    if not feats:
        raise ValueError("No rows to extract features from")
    return torch.cat(feats), torch.cat(labels), torch.cat(domains)


# ── Training ─────────────────────────────────────────────────────────────────
def balanced_class_weights(labels: torch.Tensor) -> torch.Tensor:
    """sklearn 'balanced' weights over all 9 classes, as in the notebook."""
    from sklearn.utils.class_weight import compute_class_weight

    y = labels.numpy()
    missing = [DISEASE_CLASSES[i] for i in range(len(DISEASE_CLASSES)) if i not in y]
    if missing:
        raise ValueError(f"Classes with no training segments: {missing}")
    weights = compute_class_weight(
        "balanced", classes=np.arange(len(DISEASE_CLASSES)), y=y
    )
    return torch.tensor(weights, dtype=torch.float32)


def grl_alpha(epoch: int, epochs: int) -> float:
    """Gradient-reversal weight schedule from the notebook."""
    p = float(epoch) / epochs
    return 2.0 / (1.0 + math.exp(-10.0 * p)) - 1.0


def train_head(
    features: torch.Tensor,
    labels: torch.Tensor,
    domains: torch.Tensor,
    device: torch.device,
    *,
    epochs: int = EPOCHS,
    lr: float = LEARNING_RATE,
    batch_size: int = BATCH_SIZE,
    seed: int = SPLIT_SEED,
    val: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> tuple[UnifiedUniversalClassifier, list[dict[str, float]]]:
    """Domain-adversarial training loop of the notebook on precomputed features.

    ``val`` (features, labels) is only logged each epoch; it does not choose the
    saved weights, because the notebook kept the final epoch.
    """
    torch.manual_seed(seed)
    model = UnifiedUniversalClassifier(
        input_dim=EMBEDDING_DIM, num_classes=len(DISEASE_CLASSES)
    ).to(device)
    criterion_disease = nn.CrossEntropyLoss(
        weight=balanced_class_weights(labels).to(device)
    )
    criterion_domain = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(
        TensorDataset(features, labels, domains),
        batch_size=batch_size,
        shuffle=True,
        generator=generator,
        # BatchNorm1d cannot train on a batch of one; drop such a last batch.
        drop_last=len(features) % batch_size == 1,
    )

    history: list[dict[str, float]] = []
    for epoch in range(1, epochs + 1):
        model.train()
        alpha = grl_alpha(epoch, epochs)
        total = 0.0
        for x, y, d in loader:
            x, y, d = x.to(device), y.to(device), d.to(device)
            optimizer.zero_grad()
            disease_logits, domain_logits = model(x, alpha=alpha)
            loss = criterion_disease(disease_logits, y) + criterion_domain(
                domain_logits.squeeze(-1), d
            )
            loss.backward()
            optimizer.step()
            total += loss.item()
        record = {"epoch": float(epoch), "train_loss": total / len(loader)}
        if val is not None:
            record.update(_val_summary(model, val, device))
        history.append(record)
        logger.info(
            f"Epoch {epoch}/{epochs} | "
            + " | ".join(f"{k}={v:.4f}" for k, v in record.items() if k != "epoch")
        )
    return model, history


@torch.no_grad()
def _val_summary(
    model: UnifiedUniversalClassifier,
    val: tuple[torch.Tensor, torch.Tensor],
    device: torch.device,
) -> dict[str, float]:
    from sklearn.metrics import f1_score

    model.eval()
    logits = model.classifier(val[0].to(device)).cpu()
    preds = logits.argmax(dim=1).numpy()
    y = val[1].numpy()
    present = sorted(set(y.tolist()))
    return {
        "val_loss": float(cross_entropy(logits, val[1])),
        "val_accuracy": float((preds == y).mean()),
        "val_macro_f1_present_classes": float(
            f1_score(y, preds, labels=present, average="macro", zero_division=0)
        ),
    }


def save_head_checkpoint(
    model: UnifiedUniversalClassifier, path: str | Path, metadata: dict[str, Any]
) -> Path:
    """Save the disease head with the metadata the evaluator requires.

    Only plain types are stored so ``torch.load(weights_only=True)`` reads it.
    The domain discriminator is dropped, as in the notebook.
    """
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"{path} exists; checkpoints are never overwritten")
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "format": CHECKPOINT_FORMAT,
            "model_state_dict": model.classifier.state_dict(),
            "metadata": metadata,
        },
        path,
    )
    logger.info(f"Saved {path}")
    return path


def checkpoint_metadata(
    split_doc: dict[str, Any],
    split_file: str | Path,
    backbone_path: str | Path,
    backbone_sha256: str,
    n_train_segments: int,
    history: list[dict[str, float]],
) -> dict[str, Any]:
    return {
        "trained_on_splits": ["train"],
        "split_file": Path(split_file).as_posix(),
        "split_sha256": split_doc["split_sha256"],
        "split_seed": split_doc["seed"],
        "backbone": Path(backbone_path).name,
        "backbone_sha256": backbone_sha256,
        "features": "F.normalize(CoughDetector.encode(z-scored mel), dim=1)",
        "disease_classes": list(DISEASE_CLASSES),
        "hyperparameters": {
            "epochs": EPOCHS,
            "learning_rate": LEARNING_RATE,
            "batch_size": BATCH_SIZE,
            "optimizer": "Adam",
            "class_weights": "balanced (train split)",
            "selection": "final epoch (no model selection)",
        },
        "n_train_segments": n_train_segments,
        "history": history,
        "created_utc": datetime.datetime.now(datetime.UTC).isoformat(),
        "script": "scripts/train_disease_classifier.py",
    }


# ── CLI ──────────────────────────────────────────────────────────────────────
def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--features-dir", type=Path, default=DEFAULT_FEATURES_DIR)
    parser.add_argument("--backbone", type=Path, default=DEFAULT_BACKBONE)
    parser.add_argument("--split-file", type=Path, default=DEFAULT_SPLIT_FILE)
    parser.add_argument(
        "--index-metadata",
        type=Path,
        default=DEFAULT_INDEX_METADATA,
        help="TurboVec index metadata; manifest rows not in it are treated as silent",
    )
    parser.add_argument("--output", type=Path, help="new .pt path for the head")
    parser.add_argument(
        "--write-split-only",
        action="store_true",
        help="(re)write the split file and exit; no training",
    )
    parser.add_argument("--feature-batch-size", type=int, default=128)
    parser.add_argument("--device", default=None)
    args = parser.parse_args(argv)
    if not args.write_split_only and args.output is None:
        parser.error("--output is required unless --write-split-only is given")
    return args


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.write_split_only:
        result = compute_split(args.manifest, args.index_metadata, seed=SPLIT_SEED)
        doc = describe_split(result, args.manifest, args.index_metadata)
        write_split_file(doc, args.split_file)
        logger.info(f"Wrote {args.split_file} ({doc['split_sha256'][:12]})")
        logger.info(f"Zero test support: {doc['classes_with_zero_test_support']}")
        return 0

    if args.output.exists():
        raise FileExistsError(f"{args.output} exists; choose a new path")
    device = torch.device(
        args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    )
    splits, split_doc = ensure_split(
        args.manifest, args.split_file, index_metadata_path=args.index_metadata
    )

    from models.cough_detector.model import CoughDetector
    from models.shared.checkpoint import load_checkpoint

    cnn = CoughDetector(pretrained=False)
    load_checkpoint(args.backbone, cnn, device=device)
    cnn = cnn.to(device)

    logger.info(f"Extracting train features ({len(splits['train'])} segments)")
    x_train, y_train, d_train = extract_features(
        cnn, splits["train"], args.features_dir, device, args.feature_batch_size
    )
    logger.info(f"Extracting val features ({len(splits['val'])} segments)")
    x_val, y_val, _ = extract_features(
        cnn, splits["val"], args.features_dir, device, args.feature_batch_size
    )
    model, history = train_head(x_train, y_train, d_train, device, val=(x_val, y_val))
    metadata = checkpoint_metadata(
        split_doc,
        args.split_file,
        args.backbone,
        sha256_file(args.backbone),
        len(x_train),  # rows actually fed to train_head
        history,
    )
    save_head_checkpoint(model, args.output, metadata)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
