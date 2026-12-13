"""PRISM Retrieval — FAISS Vector Store Management

Provides TurboVec-based vector indexing and similarity search
for cough embedding retrieval.
"""

from retrieval.vector_store.index_builder import build_index
from retrieval.vector_store.search import (
    PatientMatch,
    SearchResult,
    TurboVecSearchEngine,
)

__all__ = [
    "build_index",
    "TurboVecSearchEngine",
    "SearchResult",
    "PatientMatch",
]
