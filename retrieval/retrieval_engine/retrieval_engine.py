"""
PRISM Retrieval — Multi-Signal Retrieval Engine

Queries the TurboVec index (4-bit TurboQuant compression of the encode()
features of cough_detector_best.pt), groups segment matches by subject, drops
subjects below ``min_similarity`` and ranks the rest by acoustic similarity only.

There is no trajectory-aware boosting: the index has no longitudinal labels, so
an earlier cough-ratio "trajectory" heuristic was removed. ``predicted_trajectory``
is accepted for API compatibility and ignored, and ``trajectory_match`` is always
False. Similarities are approximate (quantised) cosines.

Usage::

    from retrieval.retrieval_engine import RetrievalEngine

    engine = RetrievalEngine()
    cases = engine.retrieve_similar_cases(
        query_embedding=embedding_512d,
        predicted_trajectory=2,  # Increasing
        k=5,
    )
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml  # type: ignore
from loguru import logger

from retrieval.memory_builder.memory_builder import SimilarCaseRef
from retrieval.vector_store.search import PatientMatch, TurboVecSearchEngine

# Resolved from this file, not the working directory.
DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[2] / "configs/retrieval.yaml"

# ──────────────────────────────────────────────────────────────────
# Data classes
# ──────────────────────────────────────────────────────────────────


@dataclass
class RetrievedCase:
    """A fully enriched similar-case result from multi-signal retrieval."""

    subject_id: str
    embedding_similarity: float  # approximate TurboVec cosine similarity
    relevance_score: float  # ranking score: similarity capped at 1.0 (no boosting)
    num_matching_segments: int
    cough_ratio: float
    trajectory_match: bool  # always False: no longitudinal labels in the index


# ──────────────────────────────────────────────────────────────────
# Retrieval Engine
# ──────────────────────────────────────────────────────────────────


class RetrievalEngine:
    """
    Subject-level retrieval over the TurboVec index, ranked by similarity only.
    """

    def __init__(
        self,
        search_engine: TurboVecSearchEngine | None = None,
        config_path: str | Path = DEFAULT_CONFIG_PATH,
    ) -> None:
        """
        Args:
            search_engine: pre-initialised TurboVecSearchEngine (optional).
                           If None, will lazy-load from config paths.
            config_path: path to retrieval.yaml for thresholds and settings.
        """
        self._search_engine = search_engine
        self._config = self._load_config(config_path)

        # Retrieval settings
        retrieval_cfg = self._config.get("retrieval", {})
        self.default_k = retrieval_cfg.get("top_k", 5)
        self.min_similarity = retrieval_cfg.get("min_similarity_score", 0.7)
        self.max_results = retrieval_cfg.get("max_results", 10)

    @staticmethod
    def _load_config(config_path: str | Path) -> dict:
        """Load retrieval configuration."""
        config_path = Path(config_path)
        if config_path.exists():
            with open(config_path, encoding="utf-8") as f:
                return yaml.safe_load(f) or {}
        return {}

    def _get_engine(self) -> TurboVecSearchEngine:
        """Lazy-load the TurboVec search engine."""
        if self._search_engine is not None:
            return self._search_engine

        # Import here to avoid circular deps and allow graceful degradation
        from backend.services.retrieval_service import get_engine

        self._search_engine = get_engine()
        return self._search_engine

    def retrieve_similar_cases(
        self,
        query_embedding: np.ndarray,
        predicted_trajectory: int | None = None,
        k: int | None = None,
        min_similarity: float | None = None,
    ) -> list[RetrievedCase]:
        """
        Find the most relevant historical cases for a patient.

        Steps:
            1. Query TurboVec for top-N similar subjects (by embedding)
            2. Drop subjects below the minimum similarity threshold
            3. Sort by similarity and return top-k

        Args:
            query_embedding: 512-dim L2-normalised encode() vector from the
                checkpoint that built the index (cough_detector_best.pt).
            predicted_trajectory: ignored; kept for API compatibility.
            k: number of final results (default from config).
            min_similarity: minimum similarity threshold (default from config).

        Returns:
            List of RetrievedCase, sorted by relevance_score descending.
        """
        k = k or self.default_k
        min_sim = min_similarity if min_similarity is not None else self.min_similarity

        engine = self._get_engine()

        # Step 1: Get patient-level matches from TurboVec
        # Fetch more than needed to allow for filtering
        fetch_k = min(k * 3, self.max_results)
        raw_patients: list[PatientMatch] = engine.search_by_subject(
            query=query_embedding,
            k=fetch_k,
        )

        # Step 2: filter and convert
        results: list[RetrievedCase] = []
        for pm in raw_patients:
            if pm.best_similarity < min_sim:
                continue

            # Base relevance = best similarity score
            relevance = pm.best_similarity

            # No trajectory inference from cough_ratio: the index has no
            # longitudinal labels. Rank only by measured acoustic similarity.
            trajectory_match = False

            results.append(
                RetrievedCase(
                    subject_id=pm.subject_id,
                    embedding_similarity=round(pm.best_similarity, 4),
                    relevance_score=round(min(relevance, 1.0), 4),
                    num_matching_segments=pm.num_matching_segments,
                    cough_ratio=round(pm.cough_ratio, 4),
                    trajectory_match=trajectory_match,
                )
            )

        # Step 3: sort by similarity and take top-k
        results.sort(key=lambda r: r.relevance_score, reverse=True)
        final = results[:k]

        logger.info(
            f"Retrieval: {len(raw_patients)} raw matches -> "
            f"{len(results)} after filter (min_sim={min_sim}) -> "
            f"{len(final)} returned"
        )

        return final

    def to_similar_case_refs(self, cases: list[RetrievedCase]) -> list[SimilarCaseRef]:
        """Convert RetrievedCase list to SimilarCaseRef list for the Memory Builder."""
        return [
            SimilarCaseRef(
                subject_id=c.subject_id,
                # Quantisation can push scores slightly above 1.0.
                similarity_score=float(np.clip(c.embedding_similarity, -1.0, 1.0)),
                cough_ratio=c.cough_ratio,
                num_segments=c.num_matching_segments,
            )
            for c in cases
        ]
