"""Regression checks for train/serve embedding alignment."""

import io

import numpy as np
import pytest
import soundfile as sf
import torch
import torch.nn.functional as functional

from frontend.inference import (
    _mel_from_segment,
    _segment_waveform,
    audio_to_mel,
    classify_audio,
    classify_disease,
)
from models.cough_detector.model import CoughDetector
from models.disease_classifier.classifier import DiseaseClassifierHead


def test_disease_head_receives_normalized_encode_features():
    torch.manual_seed(42)
    model = CoughDetector(pretrained=False).eval()
    head = DiseaseClassifierHead().eval()
    mel = np.random.default_rng(42).normal(size=(128, 94)).astype(np.float32)
    result = classify_audio(mel, model, torch.device("cpu"))
    captured = []
    handle = head.register_forward_pre_hook(
        lambda module, args: captured.append(args[0].clone())
    )
    try:
        classify_disease(result["backbone_embedding"], head)
    finally:
        handle.remove()
    tensor = torch.from_numpy(mel)[None, None]
    tensor = (tensor - tensor.mean()) / tensor.std().clamp(min=1e-6)
    with torch.no_grad():
        expected = functional.normalize(model.encode(tensor), dim=1)
    torch.testing.assert_close(captured[0], expected, atol=1e-6, rtol=0)


def test_backbone_embedding_comes_from_highest_probability_segment():
    """The app path (waveform given) must use the selected segment's encode()."""
    torch.manual_seed(0)
    model = CoughDetector(pretrained=False).eval()
    rng = np.random.default_rng(0)
    # Four 2.5 s chunks with different content so segments differ.
    waveform = np.concatenate(
        [
            rng.normal(0, 0.05, 40000),
            np.sin(np.linspace(0, 2000 * np.pi, 40000)),
            rng.normal(0, 0.5, 40000),
            np.sign(np.sin(np.linspace(0, 300 * np.pi, 40000))),
        ]
    ).astype(np.float32)
    result = classify_audio(None, model, torch.device("cpu"), waveform=waveform)

    probabilities, embeddings = [], []
    for segment in _segment_waveform(waveform, 16000):
        tensor = torch.from_numpy(_mel_from_segment(segment, 16000))[None, None]
        tensor = (tensor - tensor.mean()) / tensor.std().clamp(min=1e-6)
        with torch.no_grad():
            probabilities.append(torch.sigmoid(model(tensor)[0]).item())
            embeddings.append(functional.normalize(model.encode(tensor), dim=1)[0])
    best = int(np.argmax(probabilities))

    assert result["num_segments"] == len(probabilities) >= 3
    np.testing.assert_allclose(result["segment_probs"], probabilities, atol=1e-6)
    torch.testing.assert_close(
        torch.from_numpy(result["backbone_embedding"]),
        embeddings[best],
        atol=1e-6,
        rtol=0,
    )
    # The check is only meaningful if another segment would give a different vector.
    assert any(
        not torch.allclose(embeddings[best], other, atol=1e-4)
        for i, other in enumerate(embeddings)
        if i != best
    )


@pytest.mark.parametrize("audio_format", ["WAV", "OGG"])
def test_generated_audio_decodes_and_classifies(audio_format):
    waveform = np.random.default_rng(42).normal(0, 0.1, 80000).astype(np.float32)
    buffer = io.BytesIO()
    sf.write(buffer, waveform, 16000, format=audio_format)
    mel, decoded, sr = audio_to_mel(buffer.getvalue())
    result = classify_audio(
        mel,
        CoughDetector(pretrained=False).eval(),
        torch.device("cpu"),
        waveform=decoded,
        sr=sr,
    )
    assert 0 <= result["probability"] <= 1
    assert result["num_segments"] == 2
    assert np.linalg.norm(result["backbone_embedding"]) == pytest.approx(1, abs=1e-6)


def test_soundfile_failure_uses_librosa(monkeypatch):
    buffer = io.BytesIO()
    sf.write(buffer, np.ones(16000, dtype=np.float32), 16000, format="WAV")

    def fail(*args, **kwargs):
        raise RuntimeError("unsupported libsndfile format")

    monkeypatch.setattr(sf, "read", fail)
    mel, waveform, sr = audio_to_mel(buffer.getvalue())
    assert sr == 16000
    assert waveform.size == 16000
    assert np.isfinite(mel).all()


def test_empty_audio_is_rejected():
    buffer = io.BytesIO()
    sf.write(buffer, np.empty(0), 16000, format="WAV")
    with pytest.raises(ValueError, match="nonempty"):
        audio_to_mel(buffer.getvalue())
