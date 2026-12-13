"""Regression checks for train/serve embedding alignment."""

import numpy as np
import torch
import torch.nn.functional as functional

from frontend.inference import classify_audio, classify_disease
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
