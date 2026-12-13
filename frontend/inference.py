"""Audio inference shared by the Streamlit page and tests, without UI side effects."""

import io
import os
import shutil
import subprocess
import tempfile

import numpy as np
import torch
import torch.nn.functional as functional


def _decode_with_ffmpeg(
    ffmpeg: str, audio_bytes: bytes, sample_rate: int
) -> np.ndarray:
    """Decode to mono float32 at sample_rate. Uses a temporary file, not a pipe,
    because MP4/M4A containers need a seekable input."""
    with tempfile.TemporaryDirectory() as scratch:
        path = os.path.join(scratch, "upload.audio")
        with open(path, "wb") as handle:
            handle.write(audio_bytes)
        try:
            decoded = subprocess.run(
                [
                    ffmpeg,
                    "-v",
                    "error",
                    "-i",
                    path,
                    "-f",
                    "f32le",
                    "-ac",
                    "1",
                    "-ar",
                    str(sample_rate),
                    "pipe:1",
                ],
                capture_output=True,
                timeout=60,
            )
        except subprocess.TimeoutExpired as exc:
            raise ValueError(
                "Could not decode this audio file (ffmpeg timed out)"
            ) from exc
    if decoded.returncode != 0 or not decoded.stdout:
        reason = decoded.stderr.decode(errors="ignore").strip()[:200]
        raise ValueError(f"Could not decode this audio file: {reason or 'no audio'}")
    return np.frombuffer(decoded.stdout, dtype="<f4").copy()


def audio_to_mel(audio_bytes: bytes, sample_rate: int = 16000) -> tuple:
    import librosa
    import soundfile as sf

    try:
        waveform, sr = sf.read(io.BytesIO(audio_bytes), dtype="float32")
    except (RuntimeError, ValueError):
        try:
            waveform, sr = librosa.load(
                io.BytesIO(audio_bytes), sr=sample_rate, mono=True
            )
        except (RuntimeError, ValueError, OSError):
            # librosa cannot use audioread for every in-memory stream. Decode
            # unsupported container/codec combinations with the image's ffmpeg.
            ffmpeg = shutil.which("ffmpeg")
            if ffmpeg is None:
                raise ValueError(
                    "Audio decoder unavailable: install ffmpeg for this format"
                ) from None
            waveform = _decode_with_ffmpeg(ffmpeg, audio_bytes, sample_rate)
            sr = sample_rate

    if waveform.size == 0 or not np.isfinite(waveform).all():
        raise ValueError("Audio must contain finite, nonempty samples")

    if waveform.ndim > 1:
        waveform = waveform.mean(axis=1)

    if sr != sample_rate:
        waveform = librosa.resample(waveform, orig_sr=sr, target_sr=sample_rate)

    peak = np.abs(waveform).max()
    if peak > 1e-6:
        waveform = waveform / peak

    mel = librosa.feature.melspectrogram(
        y=waveform,
        sr=sample_rate,
        n_mels=128,
        n_fft=2048,
        hop_length=512,
        fmin=20,
        fmax=8000,
    )
    log_mel = librosa.power_to_db(mel, ref=np.max)

    return log_mel, waveform, sample_rate


def _segment_waveform(
    waveform: np.ndarray,
    sample_rate: int = 16000,
    segment_sec: float = 3.0,
    overlap_sec: float = 0.5,
) -> list[np.ndarray]:
    seg_len = int(segment_sec * sample_rate)
    hop = int((segment_sec - overlap_sec) * sample_rate)
    total = len(waveform)

    if total <= seg_len:
        padded = np.zeros(seg_len, dtype=waveform.dtype)
        padded[:total] = waveform
        return [padded]

    segments = []
    start = 0
    while start + seg_len <= total:
        segments.append(waveform[start : start + seg_len])
        start += hop

    if start < total:
        tail = np.zeros(seg_len, dtype=waveform.dtype)
        tail[: total - start] = waveform[start:]
        segments.append(tail)

    return segments


def _mel_from_segment(segment: np.ndarray, sample_rate: int = 16000) -> np.ndarray:
    import librosa

    mel = librosa.feature.melspectrogram(
        y=segment,
        sr=sample_rate,
        n_mels=128,
        n_fft=2048,
        hop_length=512,
        fmin=20,
        fmax=8000,
    )
    return librosa.power_to_db(mel, ref=np.max)


def classify_audio(
    mel_spec, model, device, waveform=None, sr=16000, retrieval_model=None
) -> dict:
    """Score every segment, keep the most cough-like one, and embed it.

    Two embeddings of the selected segment are returned, because the disease head
    and the TurboVec index were produced by different checkpoints:

    * ``backbone_embedding``: ``normalize(model.encode(x))`` from the fine-tuned
      detector (``model``). The disease head was trained on exactly this.
    * ``retrieval_embedding``: ``normalize(retrieval_model.encode(x))``. The index
      was built from ``cough_detector_best.pt`` (evaluation/index_provenance.json),
      so queries must come from that checkpoint. ``None`` if no model is given.

    ``fc_embed`` (the second output of ``model(x)``) is used for neither.
    """
    mels = (
        [_mel_from_segment(segment, sr) for segment in _segment_waveform(waveform, sr)]
        if waveform is not None
        else [mel_spec]
    )
    best_probability = -1.0
    backbone_embedding = None
    best_tensor = None
    probabilities = []
    for mel in mels:
        tensor = torch.as_tensor(mel, dtype=torch.float32, device=device)[None, None]
        tensor = (tensor - tensor.mean()) / tensor.std().clamp(min=1e-6)
        with torch.no_grad():
            # forward() supplies the cough logit; its fc_embed output is unused.
            logits, _ = model(tensor)
            probability = torch.sigmoid(logits).item()
            probabilities.append(probability)
            if probability > best_probability:
                best_probability = probability
                best_tensor = tensor
                backbone_embedding = (
                    functional.normalize(model.encode(tensor), dim=1)[0].cpu().numpy()
                )
    retrieval_embedding = None
    if retrieval_model is not None and best_tensor is not None:
        with torch.no_grad():
            retrieval_embedding = (
                functional.normalize(retrieval_model.encode(best_tensor), dim=1)[0]
                .cpu()
                .numpy()
            )
    return {
        "is_cough": best_probability > 0.5,
        "probability": best_probability,
        "backbone_embedding": backbone_embedding,
        "retrieval_embedding": retrieval_embedding,
        "num_segments": len(mels),
        "segment_probs": probabilities,
    }


def classify_disease(backbone_embedding, classifier) -> dict[str, float]:
    """Use the same L2-normalized encode() features as disease training."""
    from models.disease_classifier.classifier import DISEASE_CLASSES

    device = next(classifier.parameters(), torch.empty(0)).device
    tensor = torch.as_tensor(
        backbone_embedding, dtype=torch.float32, device=device
    ).unsqueeze(0)
    with torch.no_grad():
        probabilities = classifier(tensor).softmax(dim=1)[0].cpu().tolist()
    return dict(zip(DISEASE_CLASSES, probabilities, strict=True))
