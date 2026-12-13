"""Assemble the clinical report for uploaded audio, with no Streamlit calls.

Kept separate from the page so a test can check which embedding goes where:
the TurboVec index was built from cough_detector_best.pt, the disease head was
trained on cough_detector_finetuned.pt features (evaluation/index_provenance.json).
"""

import dataclasses

from frontend.inference import classify_disease
from retrieval.ratm_pipeline import generate_simulated_stats


def build_audio_report(
    result: dict, trajectory_class: int, patient_id: str, pipeline, classifier=None
) -> dict:
    """Return the report dict for one classified clip.

    ``result`` is the output of ``classify_audio``. ``classifier`` may be None
    (disease head unavailable), in which case no disease probabilities are added.
    """
    insight = pipeline.generate_insight(
        patient_stats=generate_simulated_stats(trajectory_class, patient_id),
        # Index space: encode() of cough_detector_best.pt.
        patient_embedding=result["retrieval_embedding"],
        subject_id=patient_id,
        trajectory_source="simulated",
    )
    report = dataclasses.asdict(insight)
    report["audio_analysis"] = {
        key: result[key] for key in ("probability", "num_segments", "segment_probs")
    }
    if classifier is not None:
        # Disease head input: encode() of cough_detector_finetuned.pt.
        report["disease_probabilities"] = classify_disease(
            result["backbone_embedding"], classifier
        )
    return report
