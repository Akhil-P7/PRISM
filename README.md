---
title: PRISM - Patient Respiratory Intelligence
emoji: 🩺
colorFrom: blue
colorTo: green
sdk: docker
app_port: 7860
pinned: false
---

<div align="center">

# 🫁 PRISM

### Patient Respiratory Intelligence System

**A research prototype for respiratory audio analysis, simulated longitudinal trajectory modelling, and retrieval of acoustically similar cases.**

[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?style=flat-square&logo=python&logoColor=white)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=flat-square&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org)
[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-Docker%20Space-F9AB00?style=flat-square&logo=huggingface&logoColor=white)](https://huggingface.co)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow?style=flat-square)](LICENSE)

</div>

---

## 📋 Overview

**Version 1.0 - research prototype (not a medical device, not clinically validated)**

PRISM turns a respiratory audio clip into a structured report. It combines a cough detector, a 9-class disease head, retrieval of acoustically similar segments from public datasets, and a Temporal Transformer that classifies 30-day cough statistics. The overall design is called **Retrieval-Augmented Temporal Modeling (RATM)**; it is a research prototype built for an internship project.

What each part of the report is based on:

| Report section | Source | Status |
|----------------|--------|--------|
| Cough probability | Uploaded audio, `cough_detector_finetuned.pt` | Clean-test AUC 0.8801 (`models/checkpoints/finetune_eval.json`, `clean_test`) |
| Disease probabilities | Uploaded audio, disease head on `encode()` features of `cough_detector_finetuned.pt` | No held-out evaluation yet: the subject-level split (`evaluation/disease_split.json`) and training/evaluation scripts exist (T14), the Colab retrain is pending; no accuracy is claimed |
| Similar cases | Uploaded audio, TurboVec search with `encode()` features of `cough_detector_best.pt` | Approximate; see the recall caveat below |
| 30-day trajectory | **Simulated** history (seeded from the patient ID); Transformer trained only on synthetic data | Not evidence about the uploaded audio |

```text
Raw Audio → 3 s log-mel segments → Cough Detector (most cough-like segment)
          ├─ encode() of finetuned.pt → Disease head (9 classes)
          ├─ encode() of best.pt      → TurboVec similar-case search
          └─ simulated 30-day stats   → Temporal Transformer → Report
```

---

## 🏗️ Architecture

| Module | Purpose | Technology |
|--------|-------------|------------|
| **Cough Detection CNN** | ResNet-18 adapted for 1-channel log-mel spectrograms. Outputs a cough logit; `encode()` returns 512-D global-average-pooled (GAP) features. | PyTorch |
| **Disease Classifier** | MLP head over L2-normalised `encode()` features of `cough_detector_finetuned.pt`. 9 classes: Healthy, COVID-19, COPD, Asthma, Pneumonia, URTI, LRTI, Bronchiectasis, Bronchiolitis (`models/disease_classifier/classifier.py`). | PyTorch |
| **Temporal Transformer** | 3-layer encoder-only Transformer that classifies 30 days of cough statistics into Stable, Improving, Increasing or Abnormal. **Trained only on synthetic data** (`datasets/temporal/*.csv`). | PyTorch |
| **Retrieval Engine (RATM)** | Searches a 4-bit TurboVec index of 131,155 L2-normalised `encode()` vectors from `cough_detector_best.pt`. Ranking is by similarity only (no trajectory boosting). | TurboVec |
| **Data Foundation** | Normalises COUGHVID, Coswara and ICBHI metadata into one relational schema (used for ingestion and feature extraction, not by the Space). | PostgreSQL / SQLAlchemy |
| **Presentation & API** | The Streamlit app runs inference in-process. A separate FastAPI backend exposes retrieval and insight endpoints for local use. | Streamlit & FastAPI |

### Why two cough-detector checkpoints?

The TurboVec index was built from `encode()` features of `cough_detector_best.pt`, not the fine-tuned checkpoint: re-encoding 32 indexed segments with `best.pt` reproduces the stored vectors (mean cosine 1.0000), while `finetuned.pt` gives 0.949 (`evaluation/index_provenance.json`). So the app loads `best.pt` as a retrieval-only encoder (`frontend/resources.py`, `RETRIEVAL_ENCODER`) and `finetuned.pt` for cough detection and the disease head. Both embeddings come from the same selected segment. The `fc_embed` projection head is not used by the app or the index.

### TurboVec caveat (measured)

TurboVec is an open-source implementation of the TurboQuant quantisation method published by Google Research; it is not a Google product.

- **Compression:** about 8× (measured 7.9×: 268,605,440 bytes of float32 vectors → 34,104,414-byte index, `evaluation/retrieval_verification.json`).
- **Recall is limited on this data** (`evaluation/retrieval_geometry.json`, 200 stored rows used as queries): the index ranks the query row itself first 52% of the time (63.5% within the top 10), versus 99% for exact float32 search. Only 37.5% of its top-10 results overlap the exact top 10. Median similarity error is 0.0019, about the size of the gaps between neighbours, and 25% of returned scores exceeded 1.0 (the app caps them at 1.0 and labels them "approximate").
- **Speed:** on the development laptop, median search latency was 19.2 ms for TurboVec and 26.6 ms for exact brute-force search in RAM (same file). At this index size the main benefit is memory, not speed.

### Known data limitations

- ICBHI (stethoscope) segments are all labelled non-cough and Coswara segments are all cough (`evaluation/retrieval_geometry.json`, `cough_rate_by_dataset`), so part of what the cough detector learns may be dataset identity. The per-dataset evaluation on the clean test split (`evaluation/per_dataset_eval.json`, T15) shows the limits: ICBHI and Coswara each contain only one label there, so their accuracy cannot separate cough detection from recognising the source. COUGHVID, the only source with both labels, gives AUC 0.8491, against 0.8801 pooled. A score that uses only the source-dataset name reaches AUC 0.6152, so dataset identity alone does not explain the pooled AUC, but the model may still use source cues. COUGHVID labels are COUGHVID's own automatic `cough_detected` score, not human annotations.
- `mic_test` and `original_on_mic` in `models/checkpoints/finetune_eval.json` are **invalid**: the test loader never applied the microphone augmentation, so they are clean-test numbers (see `FIXES.md`, T13).

---

## 📚 Documentation

New developers should start with document `01`.

| Document | Description |
|----------|-------------|
| **[01_System_Overview_and_Bootstrap](docs/01_System_Overview_and_Bootstrap.md)** | Start here: overview and onboarding. |
| **[02_System_Architecture](docs/02_System_Architecture.md)** | Data flow and module design. |
| **[03_AI_Model_Design](docs/03_AI_Model_Design.md)** | ML architecture (CNN, disease head, Transformer, TurboVec). |
| **[04_Database_Design](docs/04_Database_Design.md)** | PostgreSQL schema and vector-store files. |
| **[05_Data_Ingestion_Model](docs/05_Data_Ingestion_Model.md)** | Dataset adapters and normalisation logic. |
| **[06_API_Design](docs/06_API_Design.md)** | FastAPI endpoints. |
| **[07_Repository_Architecture](docs/07_Repository_Architecture.md)** | Codebase structure and Git LFS tracking. |
| **[08_Testing_Strategy](docs/08_Testing_Strategy.md)** | Test layout and evaluation evidence. |
| **[09_Deployment_Guide](docs/09_Deployment_Guide.md)** | Docker Space on Hugging Face via GitHub Actions. |

> **Note:** Sprint notes (Colab workflow, embedding pipeline, synthetic data) are in `docs/technical_deep_dives/`. The review log for the viva fixes is `FIXES.md`.

---

## 🚀 Quick Start

### Prerequisites
- **Python 3.11** (`pyproject.toml` allows `>=3.11,<3.14`)
- **Poetry** for the full development environment
- **Git LFS** (checkpoints `.pt`, the TurboVec index `.tq` and metadata CSVs are LFS files)

### Local installation
```bash
# 1. Clone and pull the LFS files (checkpoints and index)
git clone <repo-url>
cd PRISM
git lfs pull

# 2. Install dependencies via Poetry
pip install poetry
poetry install
poetry shell

# 3. Configure your environment
cp .env.example .env

# 4. (Optional) Start the FastAPI backend
uvicorn backend.main:app --reload --host 0.0.0.0 --port 8000

# 5. Start the Streamlit app (runs inference in-process)
streamlit run frontend/app.py
```

### Docker
- **Space image (what Hugging Face runs):** the root `Dockerfile` (Python 3.11-slim, `requirements-space.txt`, Streamlit on port 7860).
  ```bash
  docker build -t prism-space .
  docker run -p 7860:7860 prism-space
  ```
- **Local backend + PostgreSQL:** `docker compose up --build` uses `Dockerfile.local`.

---

## 🧪 Development & Quality Checks

| Tool | Purpose | Command | Where it runs |
|------|---------|---------|---------------|
| **Black** | Formatting | `black .` | pre-commit, CI |
| **isort** | Import sorting | `isort --settings-path pyproject.toml .` | pre-commit, CI |
| **Ruff** | Linting | `ruff check .` | pre-commit, CI |
| **MyPy** | Type checking | `mypy --config-file pyproject.toml <folders>` | pre-commit only |
| **Pytest** | Unit & integration tests | `pytest` | CI |

Install the hooks with `pre-commit install`. In CI, the `checks` job of `.github/workflows/huggingface_sync.yml` (added in T18) runs ruff, black, isort and pytest with pinned linter versions; `sync-to-hub` runs only if it passes. It also runs on pull requests.

---

## ☁️ Hugging Face Deployment

The app runs as a **Docker SDK** Space on port 7860 (front matter above: `sdk: docker`, `app_port: 7860`). A push to `main` triggers `.github/workflows/huggingface_sync.yml`: the `checks` job runs first, and only if it passes does the `sync-to-hub` job fetch all LFS objects and push to the Space. See `docs/09_Deployment_Guide.md`.

---

<div align="center">

*PRISM is an internship research prototype for explainable respiratory audio analysis.*

</div>
