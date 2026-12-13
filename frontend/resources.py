"""Cached inference resources and status based on successful loading."""

import csv
import json
from pathlib import Path

import streamlit as st
import torch

ROOT = Path(__file__).resolve().parents[1]


def usable_file(path: Path) -> bool:
    if not path.is_file():
        return False
    with path.open("rb") as handle:
        return not handle.read(100).startswith(
            b"version https://git-lfs.github.com/spec/"
        )


@st.cache_resource
def load_cough_detector():
    from models.cough_detector.model import build_model
    from models.shared.checkpoint import load_checkpoint

    device = torch.device("cpu")
    path = ROOT / "models/checkpoints/cough_detector_finetuned.pt"
    if not usable_file(path):
        raise FileNotFoundError("Fine-tuned cough checkpoint missing or an LFS pointer")
    model = build_model(num_classes=1, pretrained=False, device=device)
    load_checkpoint(path, model, device=device)
    model.eval()
    return model, device


# The TurboVec index was built from this checkpoint's encode() features, not from
# the fine-tuned one (evaluation/index_provenance.json: cosine 1.0 vs 0.95).
# Retrieval queries must therefore be encoded with it.
RETRIEVAL_ENCODER = ROOT / "models/checkpoints/cough_detector_best.pt"


@st.cache_resource
def load_retrieval_encoder():
    from models.cough_detector.model import build_model
    from models.shared.checkpoint import load_checkpoint

    device = torch.device("cpu")
    if not usable_file(RETRIEVAL_ENCODER):
        raise FileNotFoundError("Index encoder checkpoint missing or an LFS pointer")
    model = build_model(num_classes=1, pretrained=False, device=device)
    load_checkpoint(RETRIEVAL_ENCODER, model, device=device)
    return model.eval()


@st.cache_resource
def load_disease_classifier():
    from models.disease_classifier.classifier import (
        DISEASE_CLASSES,
        DiseaseClassifierHead,
    )

    path = ROOT / "models/checkpoints/disease_classifier_v1.pt"
    if not usable_file(path):
        raise FileNotFoundError("Disease checkpoint missing or an LFS pointer")
    model = DiseaseClassifierHead(input_dim=512, num_classes=len(DISEASE_CLASSES))
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model.eval()


@st.cache_resource
def load_ratm_pipeline():
    from retrieval.ratm_pipeline import RATMPipeline

    pipeline = RATMPipeline(
        transformer_checkpoint=ROOT / "models/checkpoints/temporal_transformer_best.pt",
        use_retrieval=usable_file(ROOT / "retrieval/vector_store/cough_embeddings.tq"),
    )

    if pipeline._use_retrieval:
        try:
            pipeline._get_retrieval_engine()._get_engine()
        except Exception as exc:
            # Remember why, and stop retrying the failed load on every report;
            # reports then label their examples as illustrative.
            pipeline.retrieval_load_error = str(exc)
            pipeline._use_retrieval = False
    return pipeline


def resource_status() -> dict[str, tuple[bool, str]]:
    statuses = {}
    for name, loader in (
        ("Cough detector", load_cough_detector),
        ("Disease classifier", load_disease_classifier),
        ("Retrieval encoder (index checkpoint)", load_retrieval_encoder),
        (
            "Temporal Transformer (synthetic training)",
            lambda: load_ratm_pipeline()._get_transformer(),
        ),
    ):
        try:
            loader()
            statuses[name] = (True, "Loaded")
        except Exception as exc:
            statuses[name] = (False, f"Unavailable: {exc}")
    try:
        from backend.services.retrieval_service import is_index_loaded

        error = load_ratm_pipeline().retrieval_load_error
        loaded = is_index_loaded()
        if loaded:
            statuses["TurboVec index"] = (True, "Loaded")
        elif error:
            statuses["TurboVec index"] = (False, f"Not loaded: {error}")
        else:
            statuses["TurboVec index"] = (False, "Not loaded")
    except Exception as exc:
        statuses["TurboVec index"] = (False, f"Retrieval unavailable: {exc}")
    return statuses


@st.cache_data
def repository_metrics() -> dict:
    from retrieval.ratm_pipeline import TRAJECTORY_NAMES

    path = ROOT / "models/checkpoints/finetune_eval.json"
    auc = json.loads(path.read_text())["clean_test"]["auc"] if path.exists() else None
    metadata = ROOT / "models/embeddings/embeddings_metadata.csv"
    segments = None
    if usable_file(metadata):
        with metadata.open(newline="", encoding="utf-8") as handle:
            segments = sum(1 for _ in csv.DictReader(handle))
    adapters = sum(
        (ROOT / "pipelines/ingestion" / name).exists()
        for name in ("coughvid_adapter.py", "coswara_adapter.py", "icbhi_adapter.py")
    )
    return {
        "segments": segments,
        "adapters": adapters,
        "auc": auc,
        "trajectory_classes": len(TRAJECTORY_NAMES),
    }
