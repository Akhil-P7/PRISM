"""WAV and OGG uploads produce a full report with real models and index (T08/T10)."""

import io

import numpy as np
import pytest
import soundfile as sf

from frontend.inference import audio_to_mel, classify_audio, classify_disease
from frontend.resources import (
    load_cough_detector,
    load_disease_classifier,
    load_ratm_pipeline,
    load_retrieval_encoder,
)
from retrieval.ratm_pipeline import generate_simulated_stats
from tests._assets import (
    DISEASE_HEAD,
    FINETUNED,
    INDEX,
    INDEX_ENCODER,
    INDEX_METADATA,
    TRANSFORMER,
    requires_files,
)

pytestmark = requires_files(
    FINETUNED, INDEX_ENCODER, DISEASE_HEAD, TRANSFORMER, INDEX, INDEX_METADATA
)


@pytest.mark.parametrize("audio_format", ["WAV", "OGG"])
def test_upload_produces_report_with_retrieved_evidence(audio_format):
    t = np.arange(80000) / 16000  # 5 s -> 2 segments
    wave = (0.3 * np.sin(2 * np.pi * 220 * t) * np.exp(-3 * (t % 1))).astype(np.float32)
    buffer = io.BytesIO()
    sf.write(buffer, wave, 16000, format=audio_format)

    mel, decoded, sr = audio_to_mel(buffer.getvalue())
    model, device = load_cough_detector()
    result = classify_audio(
        mel,
        model,
        device,
        waveform=decoded,
        sr=sr,
        retrieval_model=load_retrieval_encoder(),
    )
    assert 0.0 <= result["probability"] <= 1.0
    assert result["num_segments"] == 2

    insight = load_ratm_pipeline().generate_insight(
        patient_stats=generate_simulated_stats(0, f"it_{audio_format}"),
        patient_embedding=result["retrieval_embedding"],
        subject_id=f"it_{audio_format}",
        trajectory_source="simulated",
    )
    assert insight.evidence_source == "turbovec"
    assert insight.similar_cases
    assert all(
        c.subject_id and c.similarity_score <= 1.0 for c in insight.similar_cases
    )

    probabilities = classify_disease(
        result["backbone_embedding"], load_disease_classifier()
    )
    assert len(probabilities) == 9
    assert sum(probabilities.values()) == pytest.approx(1.0, abs=1e-5)
