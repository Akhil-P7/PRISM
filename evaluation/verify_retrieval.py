"""Measure live retrieval and two decoded audio queries without retraining."""

import io
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from backend.services.retrieval_service import find_similar_segments
from frontend.inference import audio_to_mel, classify_audio
from frontend.resources import load_cough_detector, load_ratm_pipeline
from retrieval.ratm_pipeline import generate_simulated_stats


def main():
    matrix_path = Path("models/embeddings/embeddings_matrix.npy")
    index_path = Path("retrieval/vector_store/cough_embeddings.tq")
    results: dict[str, Any] = {"self_queries": [], "audio_queries": []}
    if matrix_path.exists():
        matrix = np.load(matrix_path, mmap_mode="r")
        results["compression"] = {
            "raw_vector_bytes": int(matrix.nbytes),
            "index_bytes": index_path.stat().st_size,
            "ratio": matrix.nbytes / index_path.stat().st_size,
        }
        for index in (0, 5000, 100000):
            query = matrix[index] / np.linalg.norm(matrix[index])
            matches = find_similar_segments(query, k=5)
            results["self_queries"].append(
                {
                    "query_index": index,
                    "own_segment_first": matches[0].embedding_idx == index,
                    "top_similarity_at_least_095": matches[0].similarity_score >= 0.95,
                    "matches": [asdict(match) for match in matches],
                }
            )
    model, device = load_cough_detector()
    pipeline = load_ratm_pipeline()
    times = np.arange(80000, dtype=np.float32) / 16000
    waves = [
        0.3 * np.sin(2 * np.pi * 180 * times),
        np.random.default_rng(42).normal(0, 0.15, times.shape).astype(np.float32),
    ]
    for index, waveform in enumerate(waves):
        buffer = io.BytesIO()
        sf.write(buffer, waveform, 16000, format="WAV")
        mel, decoded, sr = audio_to_mel(buffer.getvalue())
        prediction = classify_audio(mel, model, device, waveform=decoded, sr=sr)
        insight = pipeline.generate_insight(
            generate_simulated_stats(0, f"verification_{index}"),
            prediction["backbone_embedding"],
            f"verification_{index}",
        )
        results["audio_queries"].append(
            {
                "fixture": "tone" if index == 0 else "noise",
                "cough_probability": prediction["probability"],
                "num_segments": prediction["num_segments"],
                "embedding_norm": float(
                    np.linalg.norm(prediction["backbone_embedding"])
                ),
                "evidence_source": insight.evidence_source,
                "cases": [asdict(case) for case in insight.similar_cases],
            }
        )
    ids = [
        [case["subject_id"] for case in result["cases"]]
        for result in results["audio_queries"]
    ]
    results["different_audio_case_lists"] = ids[0] != ids[1]
    Path("evaluation/retrieval_verification.json").write_text(
        json.dumps(results, indent=2, default=lambda value: value.item()) + "\n"
    )
    assert all(
        result["evidence_source"] == "turbovec" for result in results["audio_queries"]
    )
    assert results[
        "different_audio_case_lists"
    ], "Different audio fixtures returned identical case lists"
    print(
        "Live audio retrieval verified; measurements saved to evaluation/retrieval_verification.json"
    )


if __name__ == "__main__":
    main()
