"""Per-dataset evaluation of the fine-tuned cough detector (T15, shortcut check).

Why: every ICBHI (stethoscope) segment is labelled non-cough and every Coswara
segment cough, so a model can score well overall by recognising the *source
dataset* instead of the cough. This script reports the clean-test metrics of
``cough_detector_finetuned.pt`` separately for each source dataset.

How the test split is recreated
-------------------------------
Training (notebooks/PRISM_CNN_Finetune.ipynb) called
``create_finetune_loaders()`` with its defaults: seed 42, silent rows dropped,
then ``split_by_subject()`` (70/15/15 by subject). This script calls the same
function; it does not re-implement the split.

The split depends on the manifest. ``datasets/features/manifest.csv`` was
rewritten on 2026-06-25, after the checkpoint (2026-06-23): the rewrite path in
``pipelines/preprocessing/run_feature_extraction.py`` sets ``is_silent=False``
for every reconstructed row, so 315 Coswara rows that are excluded from the
TurboVec index (built 2026-06-19 from the non-silent rows) now count as
non-silent. Most of them are near-silent (their median mel std is in
``split.reconstruction.mel_std_db`` of the output JSON). They add subjects that
occur nowhere else (``subjects_only_in_remarked_rows``), which changes the
subject permutation. The
default ``--split-manifest reconstructed`` therefore marks every manifest row
whose ``mel_path`` is not in ``retrieval/vector_store/index_metadata.csv`` as
silent, writes that copy to a temporary file and passes it to
``create_finetune_loaders()``. This is the best available reconstruction; it is
only exact if the manifest inside the Colab features zip had the same non-silent
rows, in the same order, as the manifest the index was built from.

Data: clean test mels (``augment_splits=()``, no SpecAugment), with the
dataset's per-sample z-score (``Normalize``), batch 128, ``num_workers=0``.

Outputs: aggregate metrics in ``evaluation/per_dataset_eval.json`` and one row
per evaluated test segment (``mel_path, subject_id, dataset, label, logit,
prob``) in ``evaluation/per_dataset_predictions.csv``, so every metric can be
recomputed with ``per_dataset_metrics`` without re-running inference.

Run (CPU is fine; the measured runtime is saved under ``runtime`` in the JSON):
    python -m evaluation.per_dataset_eval
"""

from __future__ import annotations

import argparse
import json
import tempfile
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, Dataset, Subset

from models.cough_detector.finetune_dataset import (
    create_finetune_loaders,
    split_by_subject,
)
from models.cough_detector.model import CoughDetector
from models.shared.checkpoint import load_checkpoint

SEED = 42
BATCH_SIZE = 128
THRESHOLD = 0.5
SAMPLE_SIZE = 5000
BUDGET_MINUTES = 60.0
TIMING_BATCHES = 10
UNSEEN_DATASET_SCORE = 0.5
PREDICTION_COLUMNS = ("mel_path", "subject_id", "dataset", "label", "logit", "prob")


# --------------------------------------------------------------------------
# Metrics (pure functions, unit-tested on synthetic tables)
# --------------------------------------------------------------------------


def _ratio(num: int, den: int) -> float | None:
    return None if den == 0 else round(num / den, 4)


def binary_metrics(
    labels: np.ndarray, probs: np.ndarray, threshold: float = THRESHOLD
) -> dict[str, Any]:
    """Accuracy, precision, recall, specificity and AUC at ``threshold``.

    A metric that is undefined for the given rows is ``None`` and its reason is
    listed under ``undefined``: AUC needs both classes, recall needs positives,
    specificity needs negatives, precision needs at least one predicted
    positive.
    """
    labels = np.asarray(labels).astype(int)
    probs = np.asarray(probs, dtype=float)
    preds = (probs >= threshold).astype(int)
    tp = int(((preds == 1) & (labels == 1)).sum())
    tn = int(((preds == 0) & (labels == 0)).sum())
    fp = int(((preds == 1) & (labels == 0)).sum())
    fn = int(((preds == 0) & (labels == 1)).sum())
    n = len(labels)
    n_pos = tp + fn
    n_neg = tn + fp
    undefined: dict[str, str] = {}

    precision = _ratio(tp, tp + fp)
    if precision is None:
        undefined["precision"] = "no segment predicted as cough"
    recall = _ratio(tp, n_pos)
    if recall is None:
        undefined["recall"] = "no cough segments (all labels are non-cough)"
    specificity = _ratio(tn, n_neg)
    if specificity is None:
        undefined["specificity"] = "no non-cough segments (all labels are cough)"
    auc: float | None = None
    if n_pos and n_neg:
        auc = round(float(roc_auc_score(labels, probs)), 4)
    else:
        only = "non-cough" if n_pos == 0 else "cough"
        undefined["auc"] = f"only one class present (all {only})"
    f1: float | None = None
    if precision is not None and recall is not None and (precision + recall) > 0:
        f1 = round(2 * tp / (2 * tp + fp + fn), 4)

    return {
        "n": n,
        "n_cough": n_pos,
        "n_non_cough": n_neg,
        "share_cough": _ratio(n_pos, n),
        "share_non_cough": _ratio(n_neg, n),
        "accuracy": _ratio(tp + tn, n),
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "f1": f1,
        "auc": auc,
        "predicted_cough_share": _ratio(tp + fp, n),
        "mean_prob": round(float(probs.mean()), 4) if n else None,
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "undefined": undefined,
    }


def per_dataset_metrics(
    table: pd.DataFrame, threshold: float = THRESHOLD
) -> dict[str, dict[str, Any]]:
    """Metrics per value of ``table['dataset']`` plus ``'overall'``.

    ``table`` needs columns ``dataset``, ``label`` (0/1) and ``prob``.
    """
    out: dict[str, dict[str, Any]] = {}
    for name, group in table.groupby("dataset", sort=True):
        out[str(name)] = binary_metrics(
            group["label"].to_numpy(), group["prob"].to_numpy(), threshold
        )
    out["overall"] = binary_metrics(
        table["label"].to_numpy(), table["prob"].to_numpy(), threshold
    )
    return out


def stratified_sample(
    df: pd.DataFrame, n: int, seed: int, strata: tuple[str, ...]
) -> pd.DataFrame:
    """Proportional stratified sample of ``n`` rows (largest-remainder rounding).

    Keeps the original row order, so the result can be fed to a sequential
    loader. Returns ``df`` unchanged when ``n >= len(df)``.
    """
    if n >= len(df):
        return df
    sizes = df.groupby(list(strata), sort=True).size()
    exact = sizes / sizes.sum() * n
    alloc = np.floor(exact).astype(int)
    remainder = int(n - alloc.sum())
    order = (exact - alloc).sort_values(ascending=False, kind="stable").index
    for key in order[:remainder]:
        alloc[key] += 1
    picked = []
    for key, group in df.groupby(list(strata), sort=True):
        k = int(alloc[key])
        if k:
            picked.append(group.sample(n=k, random_state=seed))
    return df.loc[pd.concat(picked).index.sort_values()]


def dataset_prior_baseline(train: pd.DataFrame, test: pd.DataFrame) -> dict[str, Any]:
    """Score each test row by P(cough | source dataset) from the train split.

    This classifier sees only the dataset name, never the audio. Its AUC shows
    how much of the overall test AUC is reachable by recognising the source.
    """
    prior = train.groupby("dataset")["is_cough"].mean()
    unseen = sorted(str(d) for d in set(test["dataset"]) - set(prior.index))
    scores = (
        test["dataset"].map(prior).fillna(UNSEEN_DATASET_SCORE).to_numpy(dtype=float)
    )
    labels = test["is_cough"].astype(int).to_numpy()
    result = binary_metrics(labels, scores)
    return {
        "train_cough_share_per_dataset": {
            str(k): round(float(v), 4) for k, v in prior.items()
        },
        "test_datasets_missing_from_train": unseen,
        "score_for_missing_dataset": UNSEEN_DATASET_SCORE,
        "auc": result["auc"],
        "accuracy_at_0.5": result["accuracy"],
    }


# --------------------------------------------------------------------------
# Split reconstruction
# --------------------------------------------------------------------------


def reconstruct_training_manifest(
    manifest: pd.DataFrame, index_metadata: pd.DataFrame
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Mark manifest rows that are not in the TurboVec index as silent."""
    indexed = manifest["mel_path"].isin(set(index_metadata["mel_path"]))
    out = manifest.copy()
    out.loc[~indexed, "is_silent"] = True
    nonsilent = out[~out["is_silent"]]
    same_order = len(nonsilent) == len(index_metadata) and bool(
        (
            nonsilent["mel_path"].to_numpy() == index_metadata["mel_path"].to_numpy()
        ).all()
    )
    remarked = manifest[~indexed & ~manifest["is_silent"]]
    info: dict[str, Any] = {
        "manifest_rows": len(manifest),
        "manifest_nonsilent_rows": int((~manifest["is_silent"]).sum()),
        "index_rows": len(index_metadata),
        "rows_remarked_silent": len(remarked),
        "remarked_rows_per_dataset": {
            str(k): int(v) for k, v in remarked["dataset"].value_counts().items()
        },
        "nonsilent_rows_after_reconstruction": len(nonsilent),
        "nonsilent_order_matches_index": same_order,
    }
    if "subject_id" in manifest.columns:
        kept = set(nonsilent["subject_id"])
        info["subjects_in_manifest_nonsilent_rows"] = int(
            manifest.loc[~manifest["is_silent"], "subject_id"].nunique()
        )
        info["subjects_after_reconstruction"] = len(kept)
        info["subjects_only_in_remarked_rows"] = len(set(remarked["subject_id"]) - kept)
    return out, info


def _std_summary(values: list[float]) -> dict[str, Any]:
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        return {"n": 0}
    return {
        "n": int(arr.size),
        "median": round(float(np.median(arr)), 3),
        "mean": round(float(arr.mean()), 3),
        "min": round(float(arr.min()), 3),
        "max": round(float(arr.max()), 3),
    }


def mel_std_comparison(
    manifest: pd.DataFrame, index_metadata: pd.DataFrame, features_dir: str | Path
) -> dict[str, Any]:
    """Per-segment std (dB) of the log-mel arrays: re-flagged rows vs indexed rows.

    "Re-flagged" rows are marked non-silent in ``manifest`` but absent from the
    index. They are compared with the indexed rows of the same dataset(s), so
    the figure shows whether the re-flagged rows look like near-silence.
    """
    features_dir = Path(features_dir)
    indexed = manifest["mel_path"].isin(set(index_metadata["mel_path"]))
    remarked = manifest[~indexed & ~manifest["is_silent"]]
    datasets = sorted(str(d) for d in remarked["dataset"].unique())
    reference = manifest[indexed & manifest["dataset"].isin(datasets)]

    def stds(rows: pd.DataFrame) -> list[float]:
        return [float(np.load(features_dir / p).std()) for p in rows["mel_path"]]

    return {
        "statistic": "std over all values of each segment's log-mel array (dB), "
        "summarised over segments",
        "compared_datasets": datasets,
        "remarked_rows": _std_summary(stds(remarked)),
        "indexed_rows_same_datasets": _std_summary(stds(reference)),
    }


def split_drift(
    reconstructed: dict[str, pd.DataFrame], current: dict[str, pd.DataFrame]
) -> dict[str, Any]:
    """Compare the reconstructed split with the split of the current manifest."""
    rec_test = set(reconstructed["test"]["subject_id"])
    rec_train = set(reconstructed["train"]["subject_id"])
    cur_test = current["test"]
    leaked = cur_test[cur_test["subject_id"].isin(rec_train)]
    return {
        "test_segments_reconstructed": len(reconstructed["test"]),
        "test_segments_current_manifest": len(cur_test),
        "test_subjects_reconstructed": len(rec_test),
        "test_subjects_current_manifest": int(cur_test["subject_id"].nunique()),
        "test_subjects_in_common": len(rec_test & set(cur_test["subject_id"])),
        "current_manifest_test_segments_from_training_subjects": len(leaked),
    }


# --------------------------------------------------------------------------
# Inference
# --------------------------------------------------------------------------


@torch.no_grad()
def iter_predictions(
    model: CoughDetector, loader: DataLoader, device: torch.device
) -> Iterator[tuple[np.ndarray, np.ndarray, float]]:
    """Yield ``(logits, labels, seconds)`` per batch."""
    model.eval()
    start = time.perf_counter()
    for mel, labels in loader:
        logits, _ = model(mel.to(device))
        now = time.perf_counter()
        yield logits.squeeze(-1).cpu().numpy(), labels.numpy(), now - start
        start = now


def _loader(dataset: Dataset) -> DataLoader:
    return DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)


def _bce(logits: np.ndarray, labels: np.ndarray) -> float:
    t_logits = torch.from_numpy(logits).float()
    t_labels = torch.from_numpy(labels).float()
    return round(
        float(torch.nn.functional.binary_cross_entropy_with_logits(t_logits, t_labels)),
        5,
    )


def _interpretation(
    per_dataset: dict[str, dict[str, Any]],
    prior_auc: float | None,
    consistency_diff: dict[str, float],
) -> list[str]:
    """Statements that follow directly from the numbers passed in."""
    notes = []
    max_diff = max(consistency_diff.values()) if consistency_diff else None
    if max_diff is not None and max_diff <= 0.001:
        notes.append(
            "Overall metrics match finetune_eval.json clean_test to within "
            f"{max_diff} on every metric, which supports that the reconstructed "
            "split is the split the reported clean-test numbers were measured on."
        )
    else:
        notes.append(
            "Overall metrics differ from finetune_eval.json clean_test (max abs "
            f"diff {max_diff}); the recreated split may not be the training split."
        )
    mixed = [
        name
        for name, m in per_dataset.items()
        if name != "overall" and m["n_cough"] and m["n_non_cough"]
    ]
    for name, m in per_dataset.items():
        if name == "overall":
            continue
        if m["n_cough"] == 0:
            notes.append(
                f"{name}: all {m['n']} test segments are non-cough, so accuracy "
                f"({m['accuracy']}) equals specificity; recall and AUC are undefined. "
                "It says nothing about detecting coughs."
            )
        elif m["n_non_cough"] == 0:
            notes.append(
                f"{name}: all {m['n']} test segments are cough, so accuracy "
                f"({m['accuracy']}) equals recall; specificity and AUC are undefined. "
                "It says nothing about rejecting non-coughs."
            )
        else:
            only = "the only source" if len(mixed) == 1 else "a source"
            notes.append(
                f"{name} is {only} with both classes in the test split "
                f"({m['n_cough']} cough / {m['n_non_cough']} non-cough); its AUC "
                f"({m['auc']}) measures cough vs non-cough discrimination without "
                f"a change of source. Overall AUC is {per_dataset['overall']['auc']}."
            )
    single = [
        n
        for n, m in per_dataset.items()
        if n != "overall" and not (m["n_cough"] and m["n_non_cough"])
    ]
    if single:
        notes.append(
            f"{', '.join(single)} contain(s) a single label, so source dataset and "
            "label are confounded there: their accuracy cannot separate detecting "
            "coughs from recognising the recording source (e.g. stethoscope vs "
            "phone audio). The pooled overall metrics include these rows."
        )
    notes.append(
        f"A score that uses only the source-dataset name (cough share per dataset "
        f"in the train split) reaches test AUC {prior_auc}, so dataset identity "
        "alone does not reproduce the model's overall AUC; it does not rule out "
        "the model using source cues within its score."
    )
    notes.append(
        "COUGHVID labels come from COUGHVID's own cough_detected > 0.5 score, "
        "so COUGHVID metrics measure agreement with that automatic score, not "
        "with human-annotated coughs."
    )
    return notes


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--checkpoint", default="models/checkpoints/cough_detector_finetuned.pt"
    )
    parser.add_argument("--manifest", default="datasets/features/manifest.csv")
    parser.add_argument(
        "--index-metadata", default="retrieval/vector_store/index_metadata.csv"
    )
    parser.add_argument("--features-dir", default="datasets/features")
    parser.add_argument(
        "--split-manifest",
        choices=("reconstructed", "current"),
        default="reconstructed",
        help="reconstructed: rows absent from the index are treated as silent "
        "(see module docstring); current: the manifest as it is on disk.",
    )
    parser.add_argument(
        "--sample",
        default="auto",
        help="'auto' (full test set unless projected > budget, then 5000), "
        "'full', or an integer sample size",
    )
    parser.add_argument("--budget-minutes", type=float, default=BUDGET_MINUTES)
    parser.add_argument("--output", default="evaluation/per_dataset_eval.json")
    parser.add_argument(
        "--predictions-output", default="evaluation/per_dataset_predictions.csv"
    )
    args = parser.parse_args()

    if not Path(args.manifest).exists():
        raise SystemExit(f"{args.manifest} not found; T15 needs the local features.")
    torch.manual_seed(SEED)
    device = torch.device("cpu")
    t_start = time.perf_counter()

    manifest = pd.read_csv(args.manifest)
    index_meta = pd.read_csv(args.index_metadata)
    reconstructed, recon_info = reconstruct_training_manifest(manifest, index_meta)
    t_mel = time.perf_counter()
    recon_info["mel_std_db"] = mel_std_comparison(
        manifest, index_meta, args.features_dir
    )
    mel_std_seconds = round(time.perf_counter() - t_mel, 1)

    with tempfile.TemporaryDirectory() as tmp:
        rec_path = Path(tmp) / "manifest_reconstructed.csv"
        reconstructed.to_csv(rec_path, index=False)
        split_path = (
            rec_path if args.split_manifest == "reconstructed" else args.manifest
        )
        # Same function, defaults and seed as training; clean test data.
        loaders = create_finetune_loaders(
            manifest_path=split_path,
            features_dir=args.features_dir,
            batch_size=BATCH_SIZE,
            num_workers=0,
            seed=SEED,
            pin_memory=False,
            augment_splits=(),
        )
        drift = split_drift(
            split_by_subject(rec_path, seed=SEED),
            split_by_subject(args.manifest, seed=SEED),
        )
        train_df = loaders["train"].dataset.df  # type: ignore[attr-defined]

    test_ds = loaders["test"].dataset
    test_df: pd.DataFrame = test_ds.df  # type: ignore[attr-defined]
    assert test_ds.mic_augment is None and test_ds.spec_augment is None  # type: ignore[attr-defined]

    model = CoughDetector(pretrained=False).to(device)
    ckpt_info = load_checkpoint(args.checkpoint, model, device=device)

    # Decide full vs sample from the first batches of the full test set.
    n_full = len(test_df)
    n_batches_full = int(np.ceil(n_full / BATCH_SIZE))
    sample_n: int | None = None
    if args.sample not in ("auto", "full"):
        sample_n = int(args.sample)

    t_infer = time.perf_counter()
    logits_parts: list[np.ndarray] = []
    label_parts: list[np.ndarray] = []
    batch_secs: list[float] = []
    projected_min: float | None = None
    if sample_n is None:
        for logits, labels, secs in iter_predictions(model, _loader(test_ds), device):
            logits_parts.append(logits)
            label_parts.append(labels)
            batch_secs.append(secs)
            if len(batch_secs) == TIMING_BATCHES:
                projected_min = float(np.mean(batch_secs)) * n_batches_full / 60
                print(
                    f"first {TIMING_BATCHES} batches: {np.mean(batch_secs):.2f} s/batch,"
                    f" projected {projected_min:.1f} min for {n_full} segments",
                    flush=True,
                )
                if args.sample == "auto" and projected_min > args.budget_minutes:
                    sample_n = SAMPLE_SIZE
                    break
            if len(batch_secs) % 20 == 0:
                print(f"  {len(batch_secs)}/{n_batches_full} batches", flush=True)

    if sample_n is not None:
        eval_df = stratified_sample(
            test_df, sample_n, SEED, strata=("dataset", "is_cough")
        )
        positions = test_df.index.get_indexer(eval_df.index)
        logits_parts, label_parts, batch_secs = [], [], []
        for logits, labels, secs in iter_predictions(
            model, _loader(Subset(test_ds, positions.tolist())), device
        ):
            logits_parts.append(logits)
            label_parts.append(labels)
            batch_secs.append(secs)
        sampling: dict[str, Any] = {
            "mode": "stratified_sample",
            "n": len(eval_df),
            "of_test_segments": n_full,
            "strata": ["dataset", "is_cough"],
            "seed": SEED,
            "reason": (
                f"projected full run {projected_min} min > budget "
                f"{args.budget_minutes} min"
                if projected_min is not None
                else "sample size requested on the command line"
            ),
        }
    else:
        eval_df = test_df
        sampling = {"mode": "full_test_split", "n": n_full}

    inference_seconds = round(time.perf_counter() - t_infer, 1)
    all_logits = np.concatenate(logits_parts)
    all_labels = np.concatenate(label_parts).astype(int)
    if not np.array_equal(all_labels, eval_df["is_cough"].astype(int).to_numpy()):
        raise RuntimeError("loader labels are out of order with the test table")
    probs = 1.0 / (1.0 + np.exp(-all_logits))
    table = pd.DataFrame(
        {"dataset": eval_df["dataset"].to_numpy(), "label": all_labels, "prob": probs}
    )
    per_dataset = per_dataset_metrics(table)
    predictions = pd.DataFrame(
        {
            "mel_path": eval_df["mel_path"].to_numpy(),
            "subject_id": eval_df["subject_id"].to_numpy(),
            "dataset": table["dataset"],
            "label": all_labels,
            "logit": all_logits.astype(float),
            "prob": probs.astype(float),
        },
        columns=list(PREDICTION_COLUMNS),
    )
    pred_path = Path(args.predictions_output)
    pred_path.parent.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(pred_path, index=False)
    overall = per_dataset["overall"]

    reference_path = Path("models/checkpoints/finetune_eval.json")
    reference = json.loads(reference_path.read_text())["clean_test"]
    consistency = {
        "reference_file": f"{reference_path.as_posix()} -> clean_test",
        "reference": reference,
        "this_run": {
            "loss": _bce(all_logits, all_labels),
            "accuracy": overall["accuracy"],
            "auc": overall["auc"],
            "f1": overall["f1"],
            "precision": overall["precision"],
            "recall": overall["recall"],
        },
    }
    consistency["abs_diff"] = {
        k: round(abs(consistency["this_run"][k] - v), 4)
        for k, v in reference.items()
        if consistency["this_run"].get(k) is not None
    }

    prior = dataset_prior_baseline(train_df, eval_df)
    results: dict[str, Any] = {
        "task": "T15 per-dataset shortcut evaluation",
        "checkpoint": args.checkpoint,
        "checkpoint_epoch": ckpt_info.get("epoch"),
        "seed": SEED,
        "threshold": THRESHOLD,
        "device": str(device),
        "batch_size": BATCH_SIZE,
        "num_workers": 0,
        "data": "clean test mels: create_finetune_loaders(augment_splits=()), "
        "per-sample z-score (Normalize), no FastMicAugment, no SpecAugment",
        "split": {
            "code": "models.cough_detector.finetune_dataset.create_finetune_loaders"
            " -> split_by_subject (train 0.7 / val 0.15 / test 0.15 by subject_id,"
            " silent rows dropped, seed 42)",
            "manifest_variant": args.split_manifest,
            "test_segments": n_full,
            "test_subjects": int(test_df["subject_id"].nunique()),
            "test_segments_per_dataset": {
                str(k): int(v) for k, v in test_df["dataset"].value_counts().items()
            },
            "reconstruction": recon_info,
            "drift_vs_current_manifest": drift,
            "caveat": "datasets/features/manifest.csv (modified 2026-06-25) is newer "
            "than cough_detector_finetuned.pt (2026-06-23) and marks every row "
            "non-silent. The reconstructed split drops the rows missing from the "
            "TurboVec index (built 2026-06-19); it equals the training split only "
            "if the Colab features zip held that same non-silent row set and order. "
            "The consistency check below is the evidence for or against that.",
        },
        "sampling": sampling,
        "predictions_file": {
            "path": pred_path.as_posix(),
            "rows": len(predictions),
            "columns": list(PREDICTION_COLUMNS),
            "recompute": "per_dataset_metrics(pd.read_csv(path, "
            "float_precision='round_trip')) reproduces "
            "per_dataset; prob = sigmoid(logit); threshold 0.5 (prob >= 0.5 is "
            "cough)",
        },
        "per_dataset": per_dataset,
        "dataset_prior_baseline": prior,
        "consistency_with_finetune_eval": consistency,
        "runtime": {
            "total_seconds": round(time.perf_counter() - t_start, 1),
            "inference_seconds": inference_seconds,
            "mel_std_seconds": mel_std_seconds,
            "inference_batches": len(batch_secs),
            "mean_seconds_per_batch": round(float(np.mean(batch_secs)), 3),
            "projected_full_minutes_from_first_batches": (
                None if projected_min is None else round(projected_min, 1)
            ),
        },
        "interpretation": _interpretation(
            per_dataset, prior["auc"], consistency["abs_diff"]
        ),
    }
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"per_dataset": per_dataset, **consistency}, indent=2))


if __name__ == "__main__":
    main()
