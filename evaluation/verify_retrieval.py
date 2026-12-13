"""Run the app's audio -> retrieval path end to end and record what it returns.

For each input (two synthetic fixtures, plus two real COUGHVID recordings when
datasets/raw/coughvid/ exists locally) this decodes the audio exactly as the app
does, selects the most cough-like segment, encodes it with the index checkpoint
(cough_detector_best.pt) and queries the TurboVec index through RATMPipeline.

What this does and does not show:
* It shows the live path works and that each report's cases come from the index
  (evidence_source == "turbovec") with real subject IDs.
* "Different inputs give different case lists" is a weak check: the 4-bit index
  returns near-ties almost arbitrarily (evaluation/retrieval_geometry.json), so
  almost any two inputs pass it. Retrieval quality is measured in
  retrieval_geometry.json (recall against exact search) and
  index_provenance.json (do indexed segments find themselves).

Run from the repo root:  python -m evaluation.verify_retrieval
Output: evaluation/retrieval_verification.json
"""

import io
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from frontend.inference import audio_to_mel, classify_audio
from frontend.resources import (
    RETRIEVAL_ENCODER,
    load_cough_detector,
    load_ratm_pipeline,
    load_retrieval_encoder,
)
from retrieval.ratm_pipeline import generate_simulated_stats

INDEX = Path("retrieval/vector_store/cough_embeddings.tq")
MATRIX = Path("models/embeddings/embeddings_matrix.npy")
GEOMETRY = Path("evaluation/retrieval_geometry.json")
COUGHVID = Path("datasets/raw/coughvid")
OUTPUT = Path("evaluation/retrieval_verification.json")


def _fixtures() -> list[tuple[str, bytes]]:
    times = np.arange(80000, dtype=np.float32) / 16000
    inputs = []
    for name, wave in (
        ("synthetic_tone_180hz", 0.3 * np.sin(2 * np.pi * 180 * times)),
        (
            "synthetic_white_noise",
            np.random.default_rng(42).normal(0, 0.15, times.shape),
        ),
    ):
        buffer = io.BytesIO()
        sf.write(buffer, wave.astype(np.float32), 16000, format="WAV")
        inputs.append((name, buffer.getvalue()))
    if COUGHVID.is_dir():
        # First two recordings in sorted order: deterministic, not cherry-picked.
        for path in sorted(COUGHVID.glob("*.webm"))[:2]:
            inputs.append((f"coughvid_{path.stem}", path.read_bytes()))
    return inputs


def main() -> None:
    results: dict[str, Any] = {
        "retrieval_encoder": RETRIEVAL_ENCODER.name,
        "audio_queries": [],
    }
    if MATRIX.exists():
        matrix = np.load(MATRIX, mmap_mode="r")
        results["compression"] = {
            "raw_vector_bytes": int(matrix.nbytes),
            "index_bytes": INDEX.stat().st_size,
            "ratio": matrix.nbytes / INDEX.stat().st_size,
        }
    if GEOMETRY.exists():
        geometry = json.loads(GEOMETRY.read_text())
        results["reference_from_retrieval_geometry_json"] = {
            "turbovec_vs_exact": {
                key: value
                for key, value in geometry["4_turbovec_vs_exact"].items()
                if "recall" in key or "overlap" in key
            },
            "random_pair_cosine_p50": geometry["2_random_pair_cosine_uncentred"]["p50"],
        }

    model, device = load_cough_detector()
    encoder = load_retrieval_encoder()
    pipeline = load_ratm_pipeline()
    for index, (name, audio) in enumerate(_fixtures()):
        mel, decoded, sr = audio_to_mel(audio)
        prediction = classify_audio(
            mel, model, device, waveform=decoded, sr=sr, retrieval_model=encoder
        )
        insight = pipeline.generate_insight(
            generate_simulated_stats(0, f"verification_{index}"),
            prediction["retrieval_embedding"],
            f"verification_{index}",
        )
        results["audio_queries"].append(
            {
                "input": name,
                "cough_probability": prediction["probability"],
                "num_segments": prediction["num_segments"],
                "retrieval_embedding_norm": float(
                    np.linalg.norm(prediction["retrieval_embedding"])
                ),
                "evidence_source": insight.evidence_source,
                "cases": [asdict(case) for case in insight.similar_cases],
            }
        )
    lists = [
        tuple(case["subject_id"] for case in query["cases"])
        for query in results["audio_queries"]
    ]
    results["all_case_lists_distinct"] = len(set(lists)) == len(lists)
    OUTPUT.write_text(
        json.dumps(results, indent=2, default=lambda value: value.item()) + "\n"
    )
    for query in results["audio_queries"]:
        assert query["evidence_source"] == "turbovec", query["input"]
        assert abs(query["retrieval_embedding_norm"] - 1) < 1e-5
        assert all(c["similarity_score"] <= 1.0 for c in query["cases"])
    print(f"Saved {OUTPUT}")


if __name__ == "__main__":
    main()
