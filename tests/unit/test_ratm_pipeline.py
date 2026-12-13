"""Evidence provenance must survive generation and API serialization."""

import numpy as np
import pytest

from backend.api.insights import _insight_to_response
from retrieval.memory_builder.memory_builder import SimilarCaseRef, TrajectoryResult
from retrieval.ratm_pipeline import RATMPipeline, generate_simulated_stats


@pytest.fixture
def pipeline(monkeypatch):
    pipeline = RATMPipeline(use_retrieval=True)
    monkeypatch.setattr(
        pipeline,
        "predict_trajectory",
        lambda stats: TrajectoryResult(0, "Stable", 0.8, [0.8, 0.1, 0.05, 0.05]),
    )
    return pipeline


@pytest.mark.parametrize("trajectory_class", range(4))
def test_demo_is_illustrative(pipeline, trajectory_class):
    result = pipeline.generate_demo_insight(trajectory_class, "demo")
    assert result.overall_severity in {"low", "moderate", "high"}
    assert result.evidence_source == "illustrative"
    evidence = [o for o in result.observations if o.category == "similar_cases"]
    assert evidence and "Illustrative" in evidence[0].text
    assert all("identified" not in o.text for o in evidence)
    # Simulated-context summary must not carry audio/retrieval evidence (T09).
    assert "Illustrative" not in result.summary
    assert not evidence[0].text.startswith("Simulated context")


def test_absent_index_uses_illustrative_examples(pipeline):
    pipeline._use_retrieval = False
    result = pipeline.generate_insight(generate_simulated_stats(0, "a"), np.ones(512))
    assert result.evidence_source == "illustrative"
    assert "Index unavailable" in result.evidence_note


def test_real_cases_and_provenance_reach_api(pipeline, monkeypatch):
    cases = [SimilarCaseRef("real_subject", 0.91, 0.8, 2)]
    monkeypatch.setattr(pipeline, "retrieve_cases", lambda *args: cases)
    result = pipeline.generate_insight(generate_simulated_stats(0, "a"), np.ones(512))
    response = _insight_to_response(result)
    assert response.evidence_source == "turbovec"
    assert response.similar_cases[0].subject_id == "real_subject"
    assert response.similar_cases[0].similarity_score == 0.91


def test_empty_successful_search_is_not_illustrative(pipeline, monkeypatch):
    monkeypatch.setattr(pipeline, "retrieve_cases", lambda *args: [])
    result = pipeline.generate_insight(generate_simulated_stats(0, "a"), np.ones(512))
    assert result.evidence_source == "turbovec"
    assert not result.similar_cases


def test_failed_search_is_explicit(pipeline, monkeypatch):
    def fail(*args):
        raise RuntimeError("unreadable index")

    monkeypatch.setattr(pipeline, "retrieve_cases", fail)
    result = pipeline.generate_insight(generate_simulated_stats(0, "a"), np.ones(512))
    assert result.evidence_source == "illustrative"
    assert "failed" in result.evidence_note


def test_no_embedding_has_no_acoustic_evidence(pipeline):
    result = pipeline.generate_insight(generate_simulated_stats(0, "a"))
    assert result.evidence_source == "none"
    assert not result.similar_cases


def test_synthetic_history_is_patient_specific_and_repeatable():
    first = generate_simulated_stats(2, "patient_a")
    repeated = generate_simulated_stats(2, "patient_a")
    other = generate_simulated_stats(2, "patient_b")
    np.testing.assert_array_equal(first.values, repeated.values)
    assert not np.array_equal(first.values, other.values)


def test_demo_labels_context_and_training_source(pipeline):
    insight = pipeline.generate_demo_insight(0, "demo")
    assert insight.trajectory_source == "simulated"
    assert insight.temporal_training_source == "synthetic"
    assert insight.summary.startswith("Simulated context:")
