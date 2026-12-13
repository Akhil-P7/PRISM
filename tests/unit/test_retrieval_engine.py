"""RetrievalEngine: threshold filter, similarity-only ranking, honest scores."""

import numpy as np
import pytest

from retrieval.retrieval_engine.retrieval_engine import RetrievalEngine
from retrieval.vector_store.search import PatientMatch


class FakeSearchEngine:
    """Returns fixed subject matches in an order a cough-ratio boost would change."""

    def __init__(self, matches):
        self.matches = matches

    def search_by_subject(self, query, k):
        return self.matches[:k]


MATCHES = [
    # A high cough ratio first: the removed heuristic boosted these for
    # "Increasing"/"Abnormal" trajectories, which would reorder the list.
    PatientMatch("high_cough_ratio", 0.80, 0.80, 3, cough_ratio=0.95),
    PatientMatch("most_similar", 1.0013, 0.99, 2, cough_ratio=0.10),
    PatientMatch("below_threshold", 0.55, 0.55, 1, cough_ratio=0.90),
    PatientMatch("middle", 0.90, 0.90, 4, cough_ratio=0.20),
]


@pytest.fixture
def engine(tmp_path):
    return RetrievalEngine(
        search_engine=FakeSearchEngine(MATCHES),  # type: ignore[arg-type]
        config_path=tmp_path / "absent.yaml",  # defaults: min_similarity 0.7
    )


@pytest.mark.parametrize("trajectory", [None, 0, 1, 2, 3])
def test_ranking_ignores_trajectory_and_filters_threshold(engine, trajectory):
    cases = engine.retrieve_similar_cases(
        np.ones(512) / np.sqrt(512), predicted_trajectory=trajectory, k=5
    )
    assert [c.subject_id for c in cases] == [
        "most_similar",
        "middle",
        "high_cough_ratio",
    ]
    assert all(c.trajectory_match is False for c in cases)


def test_case_refs_keep_raw_similarity_but_cap_at_one(engine):
    refs = engine.to_similar_case_refs(
        engine.retrieve_similar_cases(np.ones(512) / np.sqrt(512), k=5)
    )
    scores = {r.subject_id: r.similarity_score for r in refs}
    assert scores["most_similar"] == 1.0  # quantised 1.0013 is capped
    assert scores["middle"] == pytest.approx(0.90)
    assert scores["high_cough_ratio"] == pytest.approx(0.80)
