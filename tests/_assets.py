"""Skip tests that need real model/index files when only Git LFS pointers exist.

A clone without `git lfs pull` (or with LFS bandwidth exhausted) has ~130-byte
pointer files instead of checkpoints. Tests that need the real files skip with
a reason instead of failing.
"""

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
LFS_HEADER = b"version https://git-lfs.github.com/spec/"


def is_real_file(relative_path: str, min_bytes: int = 1024) -> bool:
    path = ROOT / relative_path
    if not path.is_file() or path.stat().st_size < min_bytes:
        return False
    with path.open("rb") as handle:
        return not handle.read(len(LFS_HEADER)).startswith(LFS_HEADER)


def requires_files(*relative_paths: str):
    missing = [p for p in relative_paths if not is_real_file(p)]
    return pytest.mark.skipif(
        bool(missing),
        reason=f"needs real file(s), missing or Git LFS pointer: {', '.join(missing)}",
    )


FINETUNED = "models/checkpoints/cough_detector_finetuned.pt"
INDEX_ENCODER = "models/checkpoints/cough_detector_best.pt"
DISEASE_HEAD = "models/checkpoints/disease_classifier_v1.pt"
TRANSFORMER = "models/checkpoints/temporal_transformer_best.pt"
INDEX = "retrieval/vector_store/cough_embeddings.tq"
INDEX_METADATA = "retrieval/vector_store/index_metadata.csv"
