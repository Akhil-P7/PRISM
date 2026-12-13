# 01 - PRISM: System Overview & Bootstrap Guide

**Version:** 1.0 (research prototype)
**Document Type:** System Overview & Engineering Onboarding

---

## 1. Executive Overview

PRISM (Patient Respiratory Intelligence System) is a research prototype for respiratory sound analysis. It takes an audio recording, computes log-mel spectrograms, runs a cough detector and a disease head, retrieves acoustically similar segments from public datasets, and produces a report. It is not a medical device and has not been clinically validated.

This document gives the high-level overview and the onboarding steps for contributors.

---

## 2. High‑Level Architecture

A text diagram of the module layout is in `docs/02_System_Architecture.md`, section 3.

### Core Building Blocks
| Layer | Component | Responsibility |
|-------|-----------|----------------|
| **Ingestion** | Audio Processing & Feature Extraction | Load audio, resample to 16 kHz mono, split into 3 s windows (0.5 s overlap), compute 128-band log-mel spectrograms. |
| **Modeling** | Cough Detection CNN | ResNet-18 on 1-channel log-mel input. Scores each 3 s segment; `encode()` returns 512-D global-average-pooled (GAP) features. |
| | Disease Classifier | MLP head over L2-normalised `encode()` features of `cough_detector_finetuned.pt`; 9 classes. No held-out evaluation yet: the subject-level training and evaluation scripts exist (T14), the Colab retrain is pending. |
| | Temporal Transformer | Classifies 30 days of cough statistics into 4 trajectories. **Trained only on synthetic data**; in the app it runs on a simulated history. |
| **Retrieval** | TurboVec Vector Store | Approximate nearest-neighbour search over 131,155 L2-normalised `encode()` vectors from `cough_detector_best.pt`, 4-bit quantised. TurboVec is an open-source implementation of Google Research's TurboQuant method, not a Google product. |
| **API** | FastAPI (Uvicorn) | Retrieval search/health and insight endpoints for local use. The Streamlit app does not call it. |
| **Persistence** | PostgreSQL | Dataset, subject and recording metadata used during ingestion and feature extraction. |
| | TurboVec index files | `retrieval/vector_store/cough_embeddings.tq` + `index_metadata.csv` (Git LFS). |
| **Presentation** | Streamlit app | Upload or record audio, run inference in-process, show the report with its evidence source. |

---

## 3. Data Flow (Audio → Report)

1. **Raw audio**: uploaded (WAV, OGG, FLAC, MP3, WebM or M4A) or recorded in the Streamlit app. Decoding tries soundfile, then librosa, then ffmpeg (needed for M4A and browser WebM/Opus).
2. **Pre-processing**: 16 kHz mono → 3 s windows → log-mel (128 mels) → per-sample z-score.
3. **Cough detection**: `cough_detector_finetuned.pt` scores every segment; the most cough-like segment is kept.
4. **Embeddings of that segment** (two checkpoints, on purpose):
   - Disease head input: `F.normalize(finetuned.encode(x))`.
   - Retrieval query: `F.normalize(best.encode(x))`, because the index was built from `cough_detector_best.pt` (`evaluation/index_provenance.json`: mean cosine 1.0000 with best.pt vs 0.949 with finetuned.pt when re-encoding indexed segments).
5. **Retrieval**: TurboVec returns the nearest indexed segments, grouped by subject and ranked by similarity only.
6. **Simulated context**: a 30-day history is generated (seeded from the patient ID) and classified by the Temporal Transformer. It is labelled as simulated and is not evidence about the audio.
7. **Report**: the app separates "from your audio" (cough probability, disease probabilities, retrieved cases) from "simulated" (trajectory).

Nothing from an uploaded clip is written to the index or the database.

---

## 4. Machine‑Learning Models

All models are implemented in **PyTorch** and stored as `.pt` files (Git LFS). The two cough detectors and the Temporal Transformer are loaded with `models/shared/checkpoint.py` (`weights_only=True` first, with a logged fallback). The disease head is a plain `state_dict` and is loaded with `torch.load(..., weights_only=True)` in `frontend/resources.py`. No TorchScript export is used.

| Model | Architecture | Training Data | Output | Evidence in repo |
|-------|--------------|---------------|--------|------------------|
| **Cough Detection CNN** | ResNet-18, 1-channel conv1 | COUGHVID, Coswara, ICBHI segments, subject-level split (the index holds 131,155 segments) | Cough logit; 512-D GAP features via `encode()` | `finetune_eval.json` clean_test AUC 0.8801 |
| **Disease Classifier** | MLP head with gradient-reversal domain branch | Labelled segments from the three datasets, features from `cough_detector_finetuned.pt` | 9 classes: Healthy, COVID-19, COPD, Asthma, Pneumonia, URTI, LRTI, Bronchiectasis, Bronchiolitis | None yet: the shipped head was trained without a held-out split; retrain and held-out evaluation pending (T14) |
| **Temporal Transformer** | Encoder-only Transformer (3 layers, 4 heads) | **Synthetic** 30-day trajectories only (`datasets/temporal/*.csv`) | Stable, Improving, Increasing, Abnormal | `temporal_eval.json` (synthetic test set only) |

Retrieval uses the L2-normalised `encode()` GAP features, not the `fc_embed` projection head. `fc_embed` exists in the model but is used neither by the app nor by the index.

---

## 5. Engineering Standards & Bootstrap Guide

### 5.1 Technology Stack
- **Core Language:** Python 3.11
- **Backend:** FastAPI
- **Machine Learning:** PyTorch, Librosa, Torchaudio
- **Storage:** PostgreSQL (ingestion metadata) and TurboVec (vector index)
- **Frontend:** Streamlit, deployed as a Docker SDK Space on Hugging Face (port 7860)

### 5.2 Dependency Management (Poetry)
Poetry manages the development environment. The Space uses the smaller pinned `requirements-space.txt` (CPU-only torch).
```bash
pip install poetry
poetry install
poetry shell
```

### 5.3 Python Coding Standards & Pre-Commit
Quality checks:

- **Formatter:** `Black`
- **Import Sorting:** `isort`
- **Linter:** `Ruff`
- **Type Checking:** `MyPy` (pre-commit hook only)

In CI, the `checks` job of `.github/workflows/huggingface_sync.yml` (added in T18) runs ruff, black, isort (pinned versions) and pytest; the `sync-to-hub` job runs only if it passes. MyPy runs only in pre-commit. Initialise the hooks before your first commit:
```bash
poetry add --group dev pre-commit
pre-commit install
```

### 5.4 Testing Framework
We use **Pytest**. Tests live in `tests/` (top-level model and retrieval tests), `tests/unit/` and `tests/integration/`; see `docs/08_Testing_Strategy.md` for the exact layout.
```bash
pytest
```

### 5.5 Git Workflow
- Never commit directly to `main`.
- Work on feature or fix branches (e.g. `fix/viva-review`) and merge through a pull request.
- A push to `main` triggers the Hugging Face sync workflow.

### 5.6 Environment Setup
Copy `.env.example` to `.env` at the project root (never commit `.env`) and adjust the database URL and paths. The Streamlit app reads the checkpoints from `models/checkpoints/` and the index from `retrieval/vector_store/` relative to the project root.
