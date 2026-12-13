# API Design Document

# PRISM

## Patient Respiratory Intelligence System

**Version:** 1.0 (research prototype)
**Document Type:** API Specification
**Architecture Style:** REST API
**Framework:** FastAPI
**Data Format:** JSON

---

# 1. Purpose

This document describes the FastAPI backend (`backend/main.py`). The backend is for local use and integration testing. The deployed Hugging Face Space runs only the Streamlit app, which performs inference in-process (`frontend/inference.py`) and does not call this API.

---

# 2. API Architecture

```text
Client (local)
     │
     ▼
 FastAPI app (backend/main.py, prefix /api/v1)
     │
 ┌───┴───────────┐
 ▼               ▼
Retrieval      Insights
router         router
```

---

# 3. Implemented Endpoints (Version 1.0)

Two routers are mounted under `/api/v1` (`backend/api/retrieval.py`, `backend/api/insights.py`). Request and response models are in `backend/schemas/`.

---

## 3.1 Retrieval (`/api/v1/retrieval`)

Queries the TurboVec index (`retrieval/vector_store/cough_embeddings.tq`).

### Similarity Search
`POST /api/v1/retrieval/search`

Request (`SimilaritySearchRequest`): `embedding` (512 floats), `k`, optional `group_by` (`"subject"` to aggregate by patient).

The query embedding must be `F.normalize(encode(x))` from `cough_detector_best.pt`, the checkpoint the index was built from (`evaluation/index_provenance.json`). Vectors from `cough_detector_finetuned.pt` or from the `fc_embed` head live in a different feature space.

Response (`SimilaritySearchResponse`), illustrative shape:
```json
{
  "query_mode": "segment",
  "total_results": 1,
  "results": [
    {
      "embedding_idx": 0,
      "segment_id": 0,
      "subject_id": "<subject uuid>",
      "recording_id": "<recording uuid>",
      "is_cough": false,
      "similarity_score": 0.0
    }
  ]
}
```
With `group_by="subject"`, each result is a `PatientResult` (`subject_id`, `best_similarity`, `avg_similarity`, `num_matching_segments`, `cough_ratio`, `top_segments`).

Scores are approximate TurboVec similarities and are returned as the index reports them; they can exceed 1.0 (25% of returned scores in `evaluation/retrieval_geometry.json`). The insight path caps them at 1.0.

### Index Health
`GET /api/v1/retrieval/health`

Response (`IndexHealthResponse`): `index_loaded`, `num_vectors`, `message`.

---

## 3.2 Insights (`/api/v1/insights`)

### Generate Insight
`POST /api/v1/insights/generate`

Request (`InsightRequest`):
- `patient_stats`: daily statistics (1 to 60 dicts with `cough_count`, `avg_duration`, `avg_intensity`, `night_ratio`, `inter_cough_interval`).
- `retrieval_embedding` (optional, 512 floats): `F.normalize(encode(x))` from `cough_detector_best.pt`, the checkpoint the TurboVec index was built from. Used only for similar-case retrieval; if omitted, retrieval is skipped.
- `backbone_embedding` (optional, 512 floats): `F.normalize(encode(x))` from `cough_detector_finetuned.pt`. Used only for the disease head, which was trained on these features; if omitted, `disease_probabilities` is not filled.
- `subject_id`, `k`.

There are two embeddings because the index and the disease head were built from different checkpoints (`evaluation/index_provenance.json`). Sending the wrong vector to either field gives results in the wrong feature space; the API cannot detect this. The Streamlit app computes both vectors itself (`classify_audio` in `frontend/inference.py`).

Response (`InsightResponse`), main fields:
- `evidence_source`: `turbovec`, `illustrative` or `none`, plus `evidence_note`.
- `trajectory_source`: `simulated` or `provided`; `temporal_training_source`: always `synthetic` (the Temporal Transformer was trained only on synthetic data).
- `trajectory_class`, `trajectory_confidence`, `overall_severity`, `summary`, `observations`, `alerts`.
- `similar_cases`: `subject_id`, `similarity_score` (capped at 1.0), `cough_ratio`, `num_segments`.
- `disease_probabilities` (optional): over the 9 classes in `DISEASE_CLASSES`. The disease head has no held-out evaluation yet (T14).

### Demo Insight
`POST /api/v1/insights/demo`

Request (`DemoInsightRequest`): `trajectory_class`, `subject_id`. Uses a generated history and illustrative similar cases; the response has `evidence_source: "illustrative"`.

---

# 4. Future Expansion (V2 API Roadmap)

V1 runs audio processing, cough detection and temporal analysis inside the Streamlit app (or via CLI scripts). V2 could expose them as separate endpoints. None of these exist yet; the commented-out routers in `backend/main.py` are placeholders.

### Dataset & Recording APIs
* `GET /api/v2/datasets`
* `POST /api/v2/recordings`

### Audio Processing & Detection APIs
* `POST /api/v2/audio/process` (generate spectrograms)
* `POST /api/v2/detection/cough` (run the ResNet-18 detector)
* `POST /api/v2/retrieval/embed` (compute the retrieval embedding from audio)

### Temporal Intelligence APIs
* `POST /api/v2/temporal/analyze` (run the Temporal Transformer)
* `GET /api/v2/temporal/{subject_id}` (get a 30-day trajectory)

### Environmental APIs
* `POST /api/v2/environment/correlation` (AQI/weather correlation)

### Dashboard & Evaluation APIs
* `GET /api/v2/dashboard/overview`
* `GET /api/v2/evaluation/models` (serve the metrics files under `evaluation/` and `models/checkpoints/*_eval.json`)

---

# 5. Internal AI Service Flow

The Streamlit app follows this flow in-process:

```text
Recording Uploaded
       │
       ▼
Audio Processor (log-mel, 3 s segments)
       │
       ▼
ResNet-18 detection (finetuned.pt) → most cough-like segment
       │
       ├── encode() of finetuned.pt → Disease head
       └── encode() of best.pt      → TurboVec retrieval
       │
       ▼
Temporal Transformer on a simulated 30-day history
       │
       ▼
Insight generation (evidence source recorded)
```

Keeping the same request/response models in the API and the app means the backend can later serve other clients, such as mobile apps. Any clinical integration would require clinical validation first.
