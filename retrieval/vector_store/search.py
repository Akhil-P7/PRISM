"""
PRISM Retrieval — TurboVec Search Engine

Provides the `TurboVecSearchEngine` class for querying the pre-built
embedding index.  Supports both segment-level and patient-level
(subject-aggregated) similarity search.

Usage::

    from retrieval.vector_store.search import TurboVecSearchEngine

    engine = TurboVecSearchEngine(
        index_path="retrieval/vector_store/cough_embeddings.tq",
        metadata_path="retrieval/vector_store/index_metadata.csv",
    )
    results = engine.search(query_vector, k=10)
    patients = engine.search_by_subject(query_vector, k=5)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from loguru import logger

try:
    from turbovec import TurboQuantIndex

    TURBOVEC_AVAILABLE = True
except ImportError:
    TURBOVEC_AVAILABLE = False


# ---------------------------------------------------------------------------
# Data classes for structured results
# ---------------------------------------------------------------------------


@dataclass
class SearchResult:
    """A single segment-level search result."""

    embedding_idx: int
    segment_id: int | str
    subject_id: str
    recording_id: str
    is_cough: bool
    similarity_score: float


@dataclass
class PatientMatch:
    """An aggregated patient-level match."""

    subject_id: str
    best_similarity: float
    avg_similarity: float
    num_matching_segments: int
    cough_ratio: float  # fraction of matched segments that are coughs
    top_segments: list[SearchResult] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Search engine
# ---------------------------------------------------------------------------


class TurboVecSearchEngine:
    """
    Wraps a TurboVec index + metadata for similarity search.

    Thread-safe for read-only queries after initialization.
    """

    def __init__(
        self,
        index_path: str | Path,
        metadata_path: str | Path,
    ) -> None:
        if not TURBOVEC_AVAILABLE:
            raise ImportError(
                "turbovec is not installed. Install with: pip install turbovec"
            )

        index_path = Path(index_path)
        metadata_path = Path(metadata_path)

        if not index_path.exists():
            raise FileNotFoundError(f"Index not found: {index_path}")
        if not metadata_path.exists():
            raise FileNotFoundError(f"Metadata not found: {metadata_path}")

        logger.info(f"Loading TurboVec index from {index_path}...")
        try:
            self._index = TurboQuantIndex.load(str(index_path))
        except Exception as e:
            raise RuntimeError(
                f"Failed to load TurboVec index from {index_path}: {e}"
            ) from e

        logger.info(f"Loading metadata from {metadata_path}...")
        self._metadata = pd.read_csv(str(metadata_path))

        self._num_vectors = len(self._metadata)
        logger.success(f"Search engine ready: {self._num_vectors} vectors indexed")

    @property
    def num_vectors(self) -> int:
        """Number of vectors in the index."""
        return self._num_vectors

    @property
    def is_loaded(self) -> bool:
        """Whether the index is loaded and ready for queries."""
        return self._index is not None and self._num_vectors > 0

    def search(
        self,
        query: np.ndarray,
        k: int = 10,
    ) -> list[SearchResult]:
        """
        Find the k most similar segments to the query embedding.

        Args:
            query: query vector, shape (512,) or (1, 512), float32.
                   Will be L2-normalised internally.
            k: number of results to return.

        Returns:
            List of SearchResult, sorted by similarity (descending).
        """
        query = self._prepare_query(query)
        k = min(k, self._num_vectors)

        scores, indices = self._index.search(query, k=k)

        # scores and indices have shape (1, k)
        scores = scores[0]
        indices = indices[0]

        results: list[SearchResult] = []
        for score, idx in zip(scores, indices, strict=True):
            if idx < 0 or idx >= self._num_vectors:
                continue  # skip invalid indices (padding from TurboVec)
            row = self._metadata.iloc[idx]
            results.append(
                SearchResult(
                    embedding_idx=int(idx),
                    segment_id=row.get("segment_id", idx),
                    subject_id=str(row["subject_id"]),
                    recording_id=str(row["recording_id"]),
                    is_cough=bool(row["is_cough"]),
                    similarity_score=float(score),
                )
            )

        return results

    def search_by_subject(
        self,
        query: np.ndarray,
        k: int = 5,
        segments_per_query: int = 50,
    ) -> list[PatientMatch]:
        """
        Find the k most similar *patients* (subjects) to the query.

        Works by retrieving more segment-level results, then grouping
        and ranking by subject_id.

        Args:
            query: query vector, shape (512,) or (1, 512), float32.
            k: number of unique patients to return.
            segments_per_query: how many raw segment results to fetch
                                before aggregation (should be > k).

        Returns:
            List of PatientMatch, sorted by best_similarity (descending).
        """
        # Fetch more raw results to ensure we have enough unique subjects
        fetch_k = max(segments_per_query, k * 10)
        raw_results = self.search(query, k=fetch_k)

        # Group by subject_id
        subject_groups: dict[str, list[SearchResult]] = {}
        for r in raw_results:
            subject_groups.setdefault(r.subject_id, []).append(r)

        # Aggregate
        patients: list[PatientMatch] = []
        for subject_id, segments in subject_groups.items():
            scores = [s.similarity_score for s in segments]
            cough_count = sum(1 for s in segments if s.is_cough)
            patients.append(
                PatientMatch(
                    subject_id=subject_id,
                    best_similarity=max(scores),
                    avg_similarity=float(np.mean(scores)),
                    num_matching_segments=len(segments),
                    cough_ratio=cough_count / len(segments) if segments else 0.0,
                    top_segments=sorted(
                        segments, key=lambda s: s.similarity_score, reverse=True
                    )[:3],
                )
            )

        # Sort by best similarity, take top k
        patients.sort(key=lambda p: p.best_similarity, reverse=True)
        return patients[:k]

    # -------------------------------------------------------------------
    # Internal helpers
    # -------------------------------------------------------------------

    @staticmethod
    def _prepare_query(query: np.ndarray) -> np.ndarray:
        """Ensure query is (1, D) float32 and L2-normalised."""
        query = np.asarray(query, dtype=np.float32)
        if query.ndim == 1:
            query = query.reshape(1, -1)
        # L2 normalise
        norm = np.linalg.norm(query, axis=1, keepdims=True)
        if norm > 0:
            query = query / norm
        return query
