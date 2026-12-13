"""Regression checks for train/serve embedding alignment."""

import io
import shutil
import subprocess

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


def _encode_with_ffmpeg(tmp_path, suffix, codec_args):
    """Encode a 2 s 440 Hz tone with ffmpeg into a format soundfile cannot read."""
    wav = tmp_path / "tone.wav"
    t = np.linspace(0, 2, 32000, endpoint=False)
    sf.write(wav, (0.3 * np.sin(2 * np.pi * 440 * t)).astype(np.float32), 16000)
    out = tmp_path / f"tone{suffix}"
    subprocess.run(
        [
            shutil.which("ffmpeg") or "ffmpeg",
            "-v",
            "error",
            "-y",
            "-i",
            str(wav),
            *codec_args,
            str(out),
        ],
        check=True,
    )
    return out.read_bytes()


needs_ffmpeg = pytest.mark.skipif(
    shutil.which("ffmpeg") is None, reason="ffmpeg not installed"
)


@needs_ffmpeg
@pytest.mark.parametrize(
    "suffix,codec_args",
    [(".webm", ["-c:a", "libopus"]), (".m4a", ["-c:a", "aac"])],
)
def test_ffmpeg_fallback_decodes_browser_formats(tmp_path, suffix, codec_args):
    data = _encode_with_ffmpeg(tmp_path, suffix, codec_args)
    with pytest.raises(RuntimeError):  # soundfile alone cannot read it
        sf.read(io.BytesIO(data))
    mel, waveform, sr = audio_to_mel(data)
    assert sr == 16000
    assert waveform.dtype == np.float32 and waveform.ndim == 1
    assert abs(waveform.size - 32000) < 1600  # ~2 s, codec padding allowed
    assert mel.shape[0] == 128 and np.isfinite(mel).all()


@needs_ffmpeg
def test_missing_ffmpeg_gives_clear_error(tmp_path, monkeypatch):
    data = _encode_with_ffmpeg(tmp_path, ".webm", ["-c:a", "libopus"])
    monkeypatch.setattr(shutil, "which", lambda name: None)
    with pytest.raises(ValueError, match="ffmpeg"):
        audio_to_mel(data)


@needs_ffmpeg
def test_undecodable_bytes_report_reason():
    with pytest.raises(ValueError, match="Could not decode this audio file"):
        audio_to_mel(b"this is not audio" * 100)


def test_retrieval_embedding_uses_retrieval_model_on_selected_segment():
    """Queries must be in the index's space (encode() of the index checkpoint)."""
    torch.manual_seed(1)
    detector = CoughDetector(pretrained=False).eval()
    torch.manual_seed(2)
    index_encoder = CoughDetector(pretrained=False).eval()
    rng = np.random.default_rng(3)
    waveform = np.concatenate(
        [rng.normal(0, 0.05, 40000), rng.normal(0, 0.5, 40000)]
    ).astype(np.float32)
    result = classify_audio(
        None,
        detector,
        torch.device("cpu"),
        waveform=waveform,
        retrieval_model=index_encoder,
    )
    segments = _segment_waveform(waveform, 16000)
    best = int(np.argmax(result["segment_probs"]))
    tensor = torch.from_numpy(_mel_from_segment(segments[best], 16000))[None, None]
    tensor = (tensor - tensor.mean()) / tensor.std().clamp(min=1e-6)
    with torch.no_grad():
        expected = functional.normalize(index_encoder.encode(tensor), dim=1)[0]
    torch.testing.assert_close(
        torch.from_numpy(result["retrieval_embedding"]), expected, atol=1e-6, rtol=0
    )
    assert not np.allclose(result["retrieval_embedding"], result["backbone_embedding"])


def test_no_retrieval_model_means_no_retrieval_embedding():
    mel = np.random.default_rng(0).normal(size=(128, 94)).astype(np.float32)
    result = classify_audio(mel, CoughDetector(pretrained=False).eval(), "cpu")
    assert result["retrieval_embedding"] is None
