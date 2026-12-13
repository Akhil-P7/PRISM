"""Each consumer receives the embedding from the checkpoint it was built with.

TurboVec index <- cough_detector_best.pt encode(); disease head <-
cough_detector_finetuned.pt encode() (evaluation/index_provenance.json).
Both are 512-D unit vectors, so a swap would otherwise go unnoticed.
"""

from types import SimpleNamespace

import numpy as np
import torch

from backend.services import insight_service
from frontend import report as report_module
from retrieval.memory_builder.memory_builder import TrajectoryResult
from retrieval.ratm_pipeline import RATMPipeline, generate_simulated_stats

RETRIEVAL = np.full(512, 1 / np.sqrt(512), dtype=np.float32)
BACKBONE = np.eye(512, dtype=np.float32)[0]


class RecordingPipeline:
    def __init__(self):
        self.embedding = None

    def generate_insight(self, patient_stats, patient_embedding, **kwargs):
        self.embedding = patient_embedding
        pipeline = RATMPipeline(use_retrieval=False)
        pipeline.predict_trajectory = lambda stats: TrajectoryResult(  # type: ignore[method-assign,assignment]  # noqa: E501
            0, "Stable", 0.8, [0.8, 0.1, 0.05, 0.05]
        )
        return pipeline.generate_insight(patient_stats, None, **kwargs)


class RecordingHead(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.seen = None

    def forward(self, x):
        self.seen = x.clone()
        return torch.zeros(x.shape[0], 9)


def test_page_report_routes_each_embedding_to_its_consumer():
    result = {
        "retrieval_embedding": RETRIEVAL,
        "backbone_embedding": BACKBONE,
        "probability": 0.9,
        "num_segments": 2,
        "segment_probs": [0.9, 0.1],
    }
    pipeline, head = RecordingPipeline(), RecordingHead()
    report = report_module.build_audio_report(result, 0, "p1", pipeline, head)
    assert pipeline.embedding is RETRIEVAL
    assert head.seen is not None
    np.testing.assert_array_equal(head.seen[0].numpy(), BACKBONE)
    assert len(report["disease_probabilities"]) == 9
    assert report["trajectory_source"] == "simulated"


def test_page_report_without_classifier_has_no_disease_probabilities():
    result = {
        "retrieval_embedding": RETRIEVAL,
        "backbone_embedding": BACKBONE,
        "probability": 0.2,
        "num_segments": 1,
        "segment_probs": [0.2],
    }
    report = report_module.build_audio_report(result, 1, "p2", RecordingPipeline())
    assert report.get("disease_probabilities") is None


def test_api_service_routes_each_embedding_to_its_consumer(monkeypatch):
    calls = {}

    def fake_generate(patient_stats, patient_embedding, subject_id, k):
        calls["retrieval"] = patient_embedding
        return SimpleNamespace(disease_probabilities=None)

    monkeypatch.setattr(
        insight_service,
        "get_pipeline",
        lambda: SimpleNamespace(generate_insight=fake_generate),
    )
    monkeypatch.setattr(
        insight_service,
        "_predict_disease_probabilities",
        lambda embedding: calls.setdefault("disease", embedding) and {"Healthy": 1.0},
    )
    stats = generate_simulated_stats(0, "api").to_dict("records")
    insight_service.generate_insight(
        stats,
        retrieval_embedding=RETRIEVAL.tolist(),
        backbone_embedding=BACKBONE.tolist(),
    )
    np.testing.assert_array_equal(calls["retrieval"], RETRIEVAL)
    assert calls["disease"] == BACKBONE.tolist()
