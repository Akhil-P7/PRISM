# PRISM Deployment Guide (Hugging Face Spaces)

This guide explains how PRISM is deployed to Hugging Face Spaces as a **Docker SDK** Space, synced automatically by GitHub Actions.

---

## 1. Prerequisites
- A Hugging Face account with a write access token (`HF_TOKEN`)
- The PRISM repository with Git LFS files available (checkpoints and TurboVec index)
- Docker, only if you want to build the image locally

---

## 2. Files the Space Uses
At the repository root:
- `Dockerfile`: the Space image. `python:3.11-slim`, installs `libsndfile1` and `ffmpeg`, runs as an unprivileged user (uid 1000) in `/home/user/app`, installs `requirements-space.txt`, and starts Streamlit on port 7860:
  ```text
  streamlit run frontend/app.py --server.port=7860 --server.address=0.0.0.0 --server.headless=true --server.enableXsrfProtection=false
  ```
- `requirements-space.txt`: pinned CPU-only runtime (torch/torchvision CPU wheels via the PyTorch extra index, Streamlit, TurboVec, librosa, ...). Training dependencies are not included; training runs on Colab.
- `.dockerignore`: keeps only what the app reads at runtime.
- `README.md`: Hugging Face front matter.
- `.streamlit/config.toml`: theme.

The old backend image is kept as `Dockerfile.local`; `docker-compose.yml` uses it for the local FastAPI + PostgreSQL setup. The Space does not run FastAPI or PostgreSQL.

### README Metadata
The top of `README.md` must contain:
```yaml
---
title: PRISM - Patient Respiratory Intelligence
emoji: 🩺
colorFrom: blue
colorTo: green
sdk: docker
app_port: 7860
pinned: false
---
```
A Docker Space has no `sdk_version` or `app_file`; the Dockerfile `CMD` decides what runs.

---

## 3. Git LFS (Large File Storage)
The app needs these LFS files at runtime. If the Space only receives pointer files, models and retrieval fail to load (the sidebar badges show "Unavailable: ..." for models and "Not loaded" for the index).

| File | Purpose |
|------|---------|
| `models/checkpoints/cough_detector_finetuned.pt` | Cough probability and disease-head features |
| `models/checkpoints/cough_detector_best.pt` | Retrieval-only encoder (the index was built from it) |
| `models/checkpoints/disease_classifier_v1.pt` | Disease head (9 classes) |
| `models/checkpoints/temporal_transformer_best.pt` | Temporal Transformer (synthetic-trained) |
| `retrieval/vector_store/cough_embeddings.tq` | TurboVec 4-bit index |
| `retrieval/vector_store/index_metadata.csv` | Index row → subject/recording metadata |

Relevant `.gitattributes` rules:
```text
*.pt filter=lfs diff=lfs merge=lfs -text
*.tq filter=lfs diff=lfs merge=lfs -text
retrieval/vector_store/*.csv filter=lfs diff=lfs merge=lfs -text
models/embeddings/embeddings_metadata.csv filter=lfs diff=lfs merge=lfs -text
```
The `.gitignore` rule for the runtime folder is anchored (`/vector_store/`), so `retrieval/vector_store/` is tracked.

---

## 4. Automated Deployment (GitHub Actions)

### 4.1 Set GitHub Secrets
In **Settings > Secrets and variables > Actions** add:
- `HF_TOKEN`: Hugging Face access token with write permission.
- `HF_USERNAME`: Hugging Face username.
- `HF_SPACE_NAME`: name of the target Space.

### 4.2 The Workflow
`.github/workflows/huggingface_sync.yml` (read the file for the exact steps) has two jobs:

1. **`checks`** (pushes to `main`, pull requests, manual runs): sets up Python 3.11, installs `ffmpeg` and `libsndfile1`, installs `requirements-space.txt` plus pytest, ruff, black and isort, then runs `ruff check .`, `black --check .`, `isort --check-only --settings-path pyproject.toml .` and `pytest -q`.
2. **`sync-to-hub`** (`needs: checks`, only for `main`, not for pull requests): checks out with full history and LFS, runs `git lfs fetch --all origin` (without it, the push fails with missing LFS objects), then pushes the LFS objects and force-pushes `main` to the Space remote.

The `checks` job was added in T18. The workflow pins the linters (ruff 0.8.6, black 24.10.0, isort 5.13.2). MyPy is not part of CI; it runs as a pre-commit hook.

---

## 5. Verification
After a push to `main`, check the GitHub Actions run: `checks` must pass before `sync-to-hub` starts. Hugging Face then builds the Docker image and starts the container on port 7860; the Space shows **Running** when the build succeeds.

In the app, the sidebar status badges show whether each model, the retrieval encoder and the TurboVec index loaded.

Locally, the same image can be built and run with:
```bash
docker build -t prism-space .
docker run -p 7860:7860 prism-space
```
(Docker was not run on the development laptop during the viva review, so this local build is unverified; see FIXES.md, T01.)

### Troubleshooting
- **"Unavailable" / "Not loaded" badges:** the Space received LFS pointer files instead of the real files. Check the `git lfs fetch --all origin` and `git lfs push --all space main` steps.
- **Remote rejected (missing LFS objects):** the workflow must run `git lfs fetch --all origin` before pushing.
- **`ModuleNotFoundError` in the Space:** add the package to `requirements-space.txt` (not only `requirements.txt` or Poetry).
- **Audio format not decoded:** the image installs `ffmpeg` and `libsndfile1`; keep them in the Dockerfile.
- **Theme not applied:** commit `.streamlit/config.toml`.
