"""T15: per-dataset metrics on a tiny synthetic prediction table."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from evaluation.per_dataset_eval import (
    PREDICTION_COLUMNS,
    _interpretation,
    binary_metrics,
    dataset_prior_baseline,
    mel_std_comparison,
    per_dataset_metrics,
    reconstruct_training_manifest,
    split_drift,
    stratified_sample,
)

REPO = Path(__file__).resolve().parents[2]


def _table() -> pd.DataFrame:
    return pd.DataFrame(
        {
            # MIX has both classes; NEG is all non-cough; POS is all cough.
            "dataset": ["MIX"] * 4 + ["NEG"] * 3 + ["POS"] * 2,
            "label": [1, 1, 0, 0, 0, 0, 0, 1, 1],
            "prob": [0.9, 0.4, 0.6, 0.1, 0.2, 0.7, 0.3, 0.8, 0.3],
        }
    )


def test_mixed_dataset_metrics():
    mix = per_dataset_metrics(_table())["MIX"]
    assert mix["confusion_matrix"] == {"tn": 1, "fp": 1, "fn": 1, "tp": 1}
    assert mix["accuracy"] == 0.5
    assert mix["precision"] == 0.5
    assert mix["recall"] == 0.5
    assert mix["specificity"] == 0.5
    # positives 0.9, 0.4 vs negatives 0.6, 0.1 -> 3 of 4 pairs ranked correctly
    assert mix["auc"] == 0.75
    assert mix["share_cough"] == 0.5
    assert mix["f1"] == 0.5
    assert mix["predicted_cough_share"] == 0.5
    assert mix["undefined"] == {}


def test_single_class_datasets_report_null_with_reason():
    result = per_dataset_metrics(_table())
    neg, pos = result["NEG"], result["POS"]
    assert neg["share_non_cough"] == 1.0
    assert neg["auc"] is None and "only one class" in neg["undefined"]["auc"]
    assert neg["recall"] is None and "recall" in neg["undefined"]
    assert neg["accuracy"] == neg["specificity"] == round(2 / 3, 4)
    assert pos["auc"] is None and pos["specificity"] is None
    assert pos["accuracy"] == pos["recall"] == 0.5
    assert pos["share_cough"] == 1.0 and pos["share_non_cough"] == 0.0
    assert neg["share_cough"] == 0.0
    assert neg["predicted_cough_share"] == round(1 / 3, 4)


def test_overall_pools_all_rows():
    overall = per_dataset_metrics(_table())["overall"]
    assert overall["n"] == 9
    assert overall["n_cough"] == 4
    assert overall["confusion_matrix"] == {"tn": 3, "fp": 2, "fn": 2, "tp": 2}
    assert overall["f1"] == 0.5
    assert overall["share_cough"] == round(4 / 9, 4)
    assert overall["auc"] is not None


def test_precision_undefined_without_predicted_positives():
    m = binary_metrics(np.array([0, 1]), np.array([0.1, 0.2]))
    assert m["precision"] is None and m["f1"] is None
    assert m["recall"] == 0.0


def test_prob_exactly_at_threshold_counts_as_cough():
    m = binary_metrics(np.array([1, 0]), np.array([0.5, 0.4999]))
    assert m["confusion_matrix"] == {"tn": 1, "fp": 0, "fn": 0, "tp": 1}
    assert m["recall"] == 1.0 and m["precision"] == 1.0


def test_stratified_sample_is_proportional_and_reproducible():
    df = pd.DataFrame(
        {
            "dataset": ["A"] * 60 + ["B"] * 30 + ["C"] * 10,
            "is_cough": [True, False] * 30 + [False] * 30 + [True] * 10,
        }
    )
    a = stratified_sample(df, 20, seed=42, strata=("dataset", "is_cough"))
    b = stratified_sample(df, 20, seed=42, strata=("dataset", "is_cough"))
    assert len(a) == 20
    assert a.index.equals(b.index)
    assert a.index.is_monotonic_increasing
    assert a.groupby(["dataset", "is_cough"]).size().to_dict() == {
        ("A", False): 6,
        ("A", True): 6,
        ("B", False): 6,
        ("C", True): 2,
    }
    assert stratified_sample(df, 500, seed=42, strata=("dataset",)) is df


def test_dataset_prior_baseline_uses_only_the_dataset_name():
    train = pd.DataFrame({"dataset": ["A", "A", "B"], "is_cough": [1, 0, 0]})
    test = pd.DataFrame({"dataset": ["A", "B", "A"], "is_cough": [1, 0, 0]})
    out = dataset_prior_baseline(train, test)
    assert out["train_cough_share_per_dataset"] == {"A": 0.5, "B": 0.0}
    assert out["auc"] == pytest.approx(0.75)
    assert out["test_datasets_missing_from_train"] == []


def test_dataset_prior_baseline_scores_unseen_dataset_at_half():
    train = pd.DataFrame({"dataset": ["A"] * 4 + ["B"], "is_cough": [1, 1, 1, 0, 0]})
    # C never occurs in train: it gets score 0.5, which the 0.5 threshold
    # calls cough, so its non-cough row is a false positive.
    test = pd.DataFrame({"dataset": ["A", "B", "C"], "is_cough": [1, 0, 0]})
    out = dataset_prior_baseline(train, test)
    assert out["test_datasets_missing_from_train"] == ["C"]
    assert out["score_for_missing_dataset"] == 0.5
    assert out["accuracy_at_0.5"] == round(2 / 3, 4)
    assert out["auc"] == 1.0


def test_reconstruction_marks_unindexed_rows_silent():
    manifest = pd.DataFrame(
        {
            "mel_path": ["a", "b", "c"],
            "dataset": ["X", "Y", "Y"],
            "is_silent": [False, False, False],
        }
    )
    index = pd.DataFrame({"mel_path": ["a", "c"]})
    out, info = reconstruct_training_manifest(manifest, index)
    assert out["is_silent"].tolist() == [False, True, False]
    assert info["rows_remarked_silent"] == 1
    assert info["remarked_rows_per_dataset"] == {"Y": 1}
    assert info["nonsilent_order_matches_index"] is True
    assert "subjects_only_in_remarked_rows" not in info  # no subject_id column
    assert manifest["is_silent"].sum() == 0  # input not mutated


def test_reconstruction_counts_subjects_only_in_remarked_rows():
    manifest = pd.DataFrame(
        {
            "mel_path": ["a", "b", "c", "d", "e"],
            "subject_id": ["s1", "s2", "s3", "s3", "s4"],
            "dataset": ["X", "Y", "Y", "Y", "Y"],
            "is_silent": [False, False, False, False, True],
        }
    )
    # b (s2) and d (s3) are not indexed; s3 still has indexed row c, s2 has none.
    index = pd.DataFrame({"mel_path": ["a", "c"]})
    _, info = reconstruct_training_manifest(manifest, index)
    assert info["rows_remarked_silent"] == 2
    assert info["subjects_in_manifest_nonsilent_rows"] == 3
    assert info["subjects_after_reconstruction"] == 2
    assert info["subjects_only_in_remarked_rows"] == 1


def test_mel_std_comparison_reflagged_vs_indexed(tmp_path):
    flat = np.full((4, 5), -80.0, dtype=np.float32)
    loud = np.array([[-80.0, 0.0]] * 4, dtype=np.float32)  # std 40 dB
    for name, arr in {"q.npy": flat, "l1.npy": loud, "l2.npy": loud}.items():
        np.save(tmp_path / name, arr)
    np.save(tmp_path / "other.npy", flat)
    manifest = pd.DataFrame(
        {
            "mel_path": ["q.npy", "l1.npy", "l2.npy", "other.npy"],
            "dataset": ["Y", "Y", "Y", "Z"],
            "is_silent": [False, False, False, False],
        }
    )
    index = pd.DataFrame({"mel_path": ["l1.npy", "l2.npy", "other.npy"]})
    out = mel_std_comparison(manifest, index, tmp_path)
    assert out["compared_datasets"] == ["Y"]  # Z is not re-flagged, not compared
    assert out["remarked_rows"]["n"] == 1
    assert out["remarked_rows"]["median"] == 0.0
    assert out["indexed_rows_same_datasets"]["n"] == 2
    assert out["indexed_rows_same_datasets"]["median"] == 40.0


def test_split_drift_counts_test_segments_from_training_subjects():
    def frame(subjects: list[str]) -> pd.DataFrame:
        return pd.DataFrame({"subject_id": subjects})

    reconstructed = {"train": frame(["s1", "s2"]), "test": frame(["s3", "s4", "s4"])}
    # s1 and s2 were training subjects in the reconstructed split: 3 leaked rows.
    current = {
        "train": frame(["s4"]),
        "test": frame(["s1", "s1", "s2", "s3", "s5"]),
    }
    drift = split_drift(reconstructed, current)
    assert drift == {
        "test_segments_reconstructed": 3,
        "test_segments_current_manifest": 5,
        "test_subjects_reconstructed": 2,
        "test_subjects_current_manifest": 4,
        "test_subjects_in_common": 1,
        "current_manifest_test_segments_from_training_subjects": 3,
    }


def test_interpretation_flags_single_label_sources_and_consistency():
    notes = _interpretation(per_dataset_metrics(_table()), 0.6, {"auc": 0.0})
    text = " ".join(notes)
    assert "match finetune_eval.json" in text
    assert "NEG, POS contain(s) a single label" in text
    assert "MIX is the only source with both classes" in text
    drifted = " ".join(
        _interpretation(per_dataset_metrics(_table()), 0.6, {"auc": 0.05})
    )
    assert "may not be the training split" in drifted


def test_saved_predictions_reproduce_saved_metrics():
    """The committed CSV must give exactly the per-dataset metrics in the JSON."""
    csv_path = REPO / "evaluation" / "per_dataset_predictions.csv"
    json_path = REPO / "evaluation" / "per_dataset_eval.json"
    if not (csv_path.exists() and json_path.exists()):
        pytest.skip("per-dataset evaluation outputs not present")
    saved = json.loads(json_path.read_text())
    preds = pd.read_csv(csv_path, float_precision="round_trip")
    assert tuple(preds.columns) == PREDICTION_COLUMNS
    assert len(preds) == saved["predictions_file"]["rows"]
    np.testing.assert_allclose(
        preds["prob"], 1 / (1 + np.exp(-preds["logit"])), rtol=1e-6
    )
    assert per_dataset_metrics(preds) == saved["per_dataset"]
