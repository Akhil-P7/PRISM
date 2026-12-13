"""
PRISM Retrieval — TurboVec Index Builder

Loads the extracted embeddings matrix and builds a compressed TurboVec
index for fast cosine similarity search.

Usage::

    python -m retrieval.vector_store.index_builder \
        --embeddings-matrix models/embeddings/embeddings_matrix.npy \
        --embeddings-metadata models/embeddings/embeddings_metadata.csv \
        --output-dir retrieval/vector_store
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from loguru import logger

try:
    from turbovec import TurboQuantIndex

    TURBOVEC_AVAILABLE = True
except ImportError:
    TURBOVEC_AVAILABLE = False


def build_index(
    embeddings_matrix_path: str | Path,
    embeddings_metadata_path: str | Path,
    output_dir: str | Path,
    bit_width: int = 4,
) -> tuple[Path, Path]:
    """
    Build a TurboVec index from the embedding matrix.

    Args:
        embeddings_matrix_path: path to embeddings_matrix.npy (N, 512)
        embeddings_metadata_path: path to embeddings_metadata.csv
        output_dir: where to write the index and metadata
        bit_width: quantisation bit width (4 = 8× compression, 2 = 16×)

    Returns:
        Tuple of (index_path, metadata_path).
    """
    if not TURBOVEC_AVAILABLE:
        raise ImportError(
            "turbovec is not installed. Install it with: pip install turbovec\n"
            "Note: turbovec requires Python 3.11+ and is CPU-only (no GPU needed)."
        )

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # ---- Load data ----
    logger.info(f"Loading embeddings from {embeddings_matrix_path}...")
    matrix = np.load(str(embeddings_matrix_path)).astype(np.float32)
    metadata = pd.read_csv(str(embeddings_metadata_path))

    n_vectors, dim = matrix.shape
    logger.info(f"Loaded {n_vectors} vectors of dimension {dim}")

    assert n_vectors == len(
        metadata
    ), f"Mismatch: matrix has {n_vectors} rows, metadata has {len(metadata)} rows"

    # ---- Build index ----
    logger.info(f"Building TurboQuantIndex (dim={dim}, bit_width={bit_width})...")
    index = TurboQuantIndex(dim=dim, bit_width=bit_width)
    index.add(matrix)

    # ---- Save index ----
    index_path = output_dir / "cough_embeddings.tq"
    index.write(str(index_path))

    index_mb = index_path.stat().st_size / (1024 * 1024)
    raw_mb = (n_vectors * dim * 4) / (1024 * 1024)  # float32
    compression = raw_mb / index_mb if index_mb > 0 else 0

    logger.success(
        f"Index saved: {index_path} | "
        f"{index_mb:.1f} MB (compressed from {raw_mb:.1f} MB, {compression:.1f}× ratio)"
    )

    # ---- Copy metadata alongside the index ----
    meta_dest = output_dir / "index_metadata.csv"
    shutil.copy2(str(embeddings_metadata_path), str(meta_dest))
    logger.success(f"Metadata saved: {meta_dest} | {len(metadata)} rows")

    return index_path, meta_dest


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(
        description="PRISM — Build TurboVec similarity index from extracted embeddings."
    )
    parser.add_argument(
        "--embeddings-matrix",
        type=str,
        default="models/embeddings/embeddings_matrix.npy",
        help="Path to embeddings_matrix.npy.",
    )
    parser.add_argument(
        "--embeddings-metadata",
        type=str,
        default="models/embeddings/embeddings_metadata.csv",
        help="Path to embeddings_metadata.csv.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="retrieval/vector_store",
        help="Directory to write the TurboVec index and metadata.",
    )
    parser.add_argument(
        "--bit-width",
        type=int,
        default=4,
        choices=[2, 4],
        help="Quantisation bit width (4 = 8× compression, 2 = 16×). Default: 4.",
    )
    args = parser.parse_args()

    build_index(
        embeddings_matrix_path=args.embeddings_matrix,
        embeddings_metadata_path=args.embeddings_metadata,
        output_dir=args.output_dir,
        bit_width=args.bit_width,
    )


if __name__ == "__main__":
    main()
