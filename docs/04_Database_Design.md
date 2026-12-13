# Database Design Document

# PRISM

## Patient Respiratory Intelligence System

**Version:** 1.0
**Document Type:** Database Design Specification
**Status:** V1 Implementation & V2 Roadmap

---

# 1. Purpose

This document defines the database architecture for PRISM.

The database is designed to support:
* Multi-dataset integration (e.g., COUGHVID, Coswara)
* Audio processing pipelines
* Retrieval-Augmented Temporal Modeling (RATM)

The architecture prioritizes:
* Scalability
* Dataset traceability
* Retrieval efficiency (Vector Search)
* Future extensibility

---

# 2. Storage Architecture

PRISM uses a hybrid storage architecture tailored for V1.

## Relational Layer
**Technology:** PostgreSQL via SQLAlchemy and Alembic (`database/connection.py`; local or Docker Compose)
**Purpose:** Store structured dataset, subject and recording metadata for ingestion and feature extraction. The deployed Streamlit Space does not use the database.

## Vector Layer
**Technology:** TurboVec + CSV metadata. TurboVec is an open-source implementation of Google Research's TurboQuant method, not a Google product.
**Purpose:** Store 512-D acoustic embeddings with segment, subject and recording IDs and the `is_cough` label for similarity retrieval. The metadata has no age, gender or diagnosis columns.

## File Storage Layer
**Technology:** Local / Cloud Filesystem
**Purpose:** Store raw audio files (`.wav`, `.mp3`) and PyTorch model checkpoints (`.pt` tracked via Git LFS). The database stores file paths, not raw files.

---

# 3. Core Relational Entities (Implemented in V1)

The following entities are implemented in `database/models/` (`dataset.py`, `subject.py`, `recording.py`) using SQLAlchemy.

---

## Entity 1: Dataset
Represents the source dataset (e.g., COUGHVID, Coswara).

**Fields:**
| Field       | Type      |
| ----------- | --------- |
| id          | UUID (PK) |
| name        | String    |
| version     | String    |
| description | String    |

**Purpose:** Maintain dataset provenance and allow multi-dataset training/evaluation.

---

## Entity 2: Subject
Represents an individual participant from a dataset.

**Fields:**
| Field                 | Type      |
| --------------------- | --------- |
| id                    | UUID (PK) |
| dataset_id            | UUID (FK) |
| source_subject_id     | String    |
| age                   | Integer   |
| gender                | String    |
| respiratory_condition | String    |
| has_fever             | Boolean   |
| is_smoker             | Boolean   |

**Relationships:**
* Belongs to 1 `Dataset`.
* Has Many `Recordings`.

**Purpose:** Provide a unified representation of participants across disparate public datasets.

---

## Entity 3: Recording
Represents a single audio recording associated with a subject.

**Fields:**
| Field        | Type      |
| ------------ | --------- |
| id           | UUID (PK) |
| subject_id   | UUID (FK) |
| file_path    | String    |
| duration     | Float     |
| equipment    | String    |
| is_cough     | Boolean   |

**Relationships:**
* Belongs to 1 `Subject`.

**Purpose:** Track the actual audio files used for inference and training.

---

# 4. Vector Database Design (Implemented in V1)

The vector database stores semantic representations of the audio to power the RATM pipeline.

**Technology:** TurboVec, 4-bit quantisation
**Index:** `retrieval/vector_store/cough_embeddings.tq` (Git LFS)
**Metadata:** `retrieval/vector_store/index_metadata.csv` (Git LFS; same rows as `models/embeddings/embeddings_metadata.csv`). Columns: `embedding_idx`, `segment_id`, `subject_id`, `recording_id`, `mel_path`, `is_cough`.

**Embedding Source:**
`encode()` output (global average pooling layer, 512-D) of `cough_detector_best.pt`, L2-normalised (`models/embeddings/extract_embeddings.py`). The app queries with the same checkpoint (`evaluation/index_provenance.json`). The disease head uses `encode()` features of a different checkpoint, `cough_detector_finetuned.pt`.

**Size:**
131,155 vectors × 512 dimensions. The index is about 8× smaller than the float32 vectors (measured 7.9×, `evaluation/retrieval_verification.json`).

**Similarity Metric:**
Cosine similarity (approximate, from the quantised index)

**Accuracy caveat:**
The 4-bit index is lossy on these embeddings: a stored row finds itself first 52% of the time (99% with exact float32 search), and 37.5% of its top 10 overlap the exact top 10 (`evaluation/retrieval_geometry.json`, 200 queries).

**Purpose:**
Retrieve acoustically similar segments (and their subjects) from the public datasets and show them as evidence in the report.

---

# 5. Future Expansion (V2 Roadmap)

While V1 handles event detection, temporal feature extraction, predictions, and insight generation in-memory during inference, V2 will introduce the following entities to the Relational Layer to persist the entire intelligence lifecycle for longitudinal tracking.

## Entity: Segment
Represents a specific window of time within a `Recording` (e.g., 0.5s to 3.5s).
* Fields: `start_time`, `end_time`, `duration`, `confidence`

## Entity: Event
Represents a detected respiratory event (e.g., Cough).
* Fields: `event_type`, `timestamp`, `duration`, `intensity`, `confidence`

## Entity: Temporal Features
Generated by the Temporal Transformer pipeline.
* Fields: `cough_count`, `avg_duration`, `avg_intensity`, `night_ratio`, `peak_hour`

## Entity: Environmental Data
Stores environmental context for correlation analysis.
* Fields: `AQI`, `temperature`, `humidity`, `weather_condition`

## Entity: Predictions
Stores outputs from the AI models.
* Fields: `trend_class` (Stable, Improving, Increasing, Abnormal), `risk_score`

## Entity: Insights & Memory Objects
Stores the final explainable AI outputs generated by the RATM pipeline.
* Fields: `insight_text`, `summary`

---

# 6. Entity Relationships (V1 Summary)

```text
Dataset
   │
   ▼ (1 to Many)
Subject
   │
   ▼ (1 to Many)
Recording
   │
   ▼ (File Path Reference)
Filesystem (.wav)
```

V1 stays lightweight: SQL holds ingestion metadata and TurboVec holds the compressed segment vectors for approximate retrieval. V2 would add the entities above for longitudinal tracking.
