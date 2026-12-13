# PRISM: Google Colab Training & Integration Guide

## 1. Why Colab, and Why Not the Full Project?

Your local machine (Intel UHD 620, CPU-only) is too slow to train the CNN on all segments in reasonable time (epoch times were not recorded in the repository). Google Colab provides a free NVIDIA T4 GPU. However, the full PRISM project includes PostgreSQL, FastAPI, Streamlit, Alembic migrations, and 15+ packages that are irrelevant to model training. Uploading and configuring all of that in Colab would be fragile and wasteful.

**The Strategy**: We upload only the **minimum viable training package** — the model code, shared utilities, config, and pre-computed features. Everything else stays local.

---

## 2. What Gets Uploaded to Colab

### The Minimal Training Package

Only these files and folders are needed. Everything else (backend, frontend, database, retrieval, pipelines, Docker, etc.) stays on your local machine.

```
prism-colab/                          # Upload this to Google Drive
├── configs/
│   └── training.yaml                 # Model hyperparameters
├── models/
│   ├── __init__.py
│   ├── shared/
│   │   ├── __init__.py
│   │   ├── transforms.py             # SpecAugment
│   │   ├── metrics.py                # MetricTracker
│   │   └── checkpoint.py             # Save/load utilities
│   ├── cough_detector/
│   │   ├── __init__.py
│   │   ├── model.py                  # ResNet-18 CNN
│   │   ├── dataset.py                # CoughDataset + DataLoader
│   │   ├── train.py                  # Training loop
│   │   ├── run_training.py           # CLI entry point
│   │   └── evaluate.py              # Evaluation script
│   ├── temporal_transformer/         # Sprint 4 (future)
│   │   └── __init__.py
│   └── embeddings/                   # Sprint 4 (future)
│       └── __init__.py
└── checkpoints/                      # Output dir (created during training)
```

### The Features Data

Separately, upload the pre-computed features:

```
datasets-features.zip                  # zip of datasets/features/ (several GB)
├── mel/                               # one .npy per segment (manifest.csv has 131,470 rows)
│   ├── rec001_seg000.npy
│   └── ...
├── mfcc/                              # one .npy per segment
│   └── ...
└── manifest.csv                       # The master index
```

> [!IMPORTANT]
> The features zip is several GB. Upload it to Google Drive **once**. All future training runs (CNN, Transformer, Embeddings) reuse the same data — you never need to upload it again.

---

## 3. Colab Environment Setup

Each Colab notebook begins with the same setup cell. Colab already has PyTorch + CUDA pre-installed, so we only need a few extras:

```python
# === Cell 1: Setup ===
!pip install -q loguru rich scikit-learn pyyaml

# Mount Google Drive
from google.colab import drive
drive.mount('/content/drive')

# Symlink the code and data into the working directory
import os
os.symlink('/content/drive/MyDrive/prism-colab', '/content/prism')
os.symlink('/content/drive/MyDrive/prism-colab/models', '/content/models')

# Unzip features (only needed once per session)
!unzip -q /content/drive/MyDrive/datasets-features.zip -d /content/features

# Verify GPU
import torch
print(f"GPU: {torch.cuda.get_device_name(0)}")
print(f"CUDA: {torch.cuda.is_available()}")
```

---

## 4. Model-by-Model Workflow

### Model 1: CNN Cough Detector (Sprint 3 — Current)

**What it does**: Binary classification (is_cough / not_cough) + 512-dim embedding generation.

**Input data**: `manifest.csv` + `mel/*.npy` files (already generated in Sprint 2).

**Colab training cell**:
```python
# === Cell 2: Train CNN ===
os.chdir('/content/prism')
!python -m models.cough_detector.run_training \
    --manifest /content/features/manifest.csv \
    --features-dir /content/features \
    --epochs 50 \
    --batch-size 128
```

**Runtime**: not recorded in the repository.

**Output**: `checkpoints/cough_detector_best.pt`

**Evaluation cell**:
```python
# === Cell 3: Evaluate CNN ===
from models.cough_detector.evaluate import run_evaluation
run_evaluation(
    checkpoint_path="checkpoints/cough_detector_best.pt",
    manifest_path="/content/features/manifest.csv",
    features_dir="/content/features",
    output_path="checkpoints/cough_detector_eval.json",
)
```

**Copy checkpoint to Drive**:
```python
# === Cell 4: Save to Drive ===
!cp checkpoints/cough_detector_best.pt /content/drive/MyDrive/prism-colab/checkpoints/
!cp checkpoints/cough_detector_eval.json /content/drive/MyDrive/prism-colab/checkpoints/
```

---

### Model 2: Temporal Transformer (Sprint 4)

**What it does**: Analyses sequences of cough events across multiple recordings for the same patient over time. Predicts disease progression: Stable → Improving → Increasing → Abnormal.

**Input data**: This model does NOT use mel spectrograms or CNN outputs. It consumes 30 days of **daily cough statistics**:
- `cough_count`, `avg_duration`, `avg_intensity`, `night_ratio`, `inter_cough_interval`

The original plan was to derive these by running the CNN over repeated recordings of each patient. The datasets have no such longitudinal recordings, so the Transformer was **trained, validated and tested only on synthetic data** (`datasets/temporal/temporal_{train,val,test}.csv`, generated by `models/temporal_transformer/generate_temporal_data.py`). See `13_Temporal_Transformer_Deep_Dive.md`.

**Colab workflow** (as actually run, `notebooks/PRISM_Temporal_Training.ipynb`):
```
Step 1: Generate (or load) the synthetic 30-day datasets
Step 2: Train the Transformer on the synthetic training split
Step 3: Evaluate on the synthetic test split → temporal_eval.json
```

The Transformer is lightweight (3 layers, 4 heads, d_model 128); training time was not recorded in the repository.

**Output**: `checkpoints/temporal_transformer_best.pt`

---

### Model 3: Embedding Generator + RAG Pipeline (Sprint 4-5)

**What it does**: Retrieval uses the CNN's 512-dim GAP features from `encode()` (not the `fc_embed` head). This phase focuses on:
1. **Generating embeddings** for every segment with `cough_detector_best.pt` in inference mode: `F.normalize(model.encode(x))` (`models/embeddings/extract_embeddings.py`, `notebooks/PRISM_Embedding_Extraction.ipynb`)
2. **Building the TurboVec index** from those embeddings for similarity search
3. **RAG integration** — using retrieved similar cases to generate clinical insights

**Colab workflow**:
```
Step 1: Load cough_detector_best.pt
Step 2: Run inference on all segments → L2-normalised 512-dim encode() features
Step 3: Save embeddings as a single .npy matrix (131,155 × 512 float32 = 268,605,440 bytes of data)
Step 4: Download the embeddings matrix to local machine
```

**Local workflow (after download)**:
```
Step 5: Build TurboVec index locally (CPU-only, fast — it's just vector math)
Step 6: Wire into FastAPI retrieval endpoints
Step 7: Connect to the Streamlit app (which must load cough_detector_best.pt as its retrieval encoder,
        because queries have to come from the same checkpoint as the index)
```

> [!NOTE]
> The TurboVec index building and RATM pipeline run on CPU. Only the embedding extraction (Step 2) was run on a Colab GPU. Note that the 4-bit index is lossy: own-segment recall@1 is 0.52 versus 0.99 for exact search (`evaluation/retrieval_geometry.json`).

---

## 5. Integration: Getting Checkpoints Back Into PRISM

After each Colab training session, you download the checkpoint file(s) and place them into the local project. Here is the exact flow:

```mermaid
graph LR
    subgraph Your Laptop
        A[PRISM Project<br>Full codebase] -->|Upload minimal package| B[Google Drive]
        F[models/checkpoints/<br>*.pt files] -->|Used by| G[FastAPI Backend]
        F -->|Used by| H[Streamlit Dashboard]
    end

    subgraph Google Colab
        B -->|Mount Drive| C[Colab Notebook]
        C -->|GPU Training| D[Trained Checkpoint .pt]
        D -->|Save to Drive| B
    end

    B -->|Download .pt| F
```

### Local integration steps:

```bash
# 1. Download from Google Drive to your local project
#    (Or sync via Google Drive desktop app)

# 2. Place the checkpoint in the expected location:
copy cough_detector_best.pt  C:\Users\Dell\Desktop\PRISM\models\checkpoints\

# 3. The local code reads it from that folder:
#    - evaluate.py reads models/checkpoints/cough_detector_best.pt
#    - extract_embeddings.py uses cough_detector_best.pt (the index checkpoint)
#    - the Streamlit app loads cough_detector_finetuned.pt for cough detection and
#      disease-head features, and cough_detector_best.pt as its retrieval encoder
```

### What the local project does with the checkpoint:
| Component | Uses Checkpoint For |
|-----------|-------------------|
| `evaluate.py` | Running test-set evaluation locally |
| Embedding pipeline | Extracting 512-dim `encode()` vectors for TurboVec (`best.pt`) |
| Streamlit app | Cough detection and disease features (`finetuned.pt`); retrieval queries (`best.pt`) |
| FastAPI backend | Retrieval search over the prebuilt index; insight endpoints load the Temporal Transformer and the disease head. It takes embeddings, not audio (no audio inference endpoint) |

---

## 6. Complete Lifecycle: Local ↔ Colab

```mermaid
graph TB
    subgraph Phase 1 - Data Prep [Local]
        A1[Raw Audio ZIPs] -->|Sprint 1: Ingestion| A2[PostgreSQL Metadata]
        A2 -->|Sprint 2: Feature Extraction| A3[manifest.csv + .npy files]
    end

    subgraph Phase 2 - Training [Google Colab]
        A3 -->|Upload once to Drive| B1[CNN Training<br>T4 GPU]
        B1 -->|best.pt| B4[CNN Fine-tuning]
        B4 -->|finetuned.pt features| B5[Disease Head Training]
        S[Synthetic temporal CSVs] --> B2[Temporal Transformer<br>synthetic data only]
        B1 -->|best.pt| B3[Embedding Extraction<br>encode of best.pt]
    end

    subgraph Phase 3 - Serving [Hugging Face Docker Space and local]
        B1 -->|.pt file| C1[cough_detector_best.pt<br>retrieval encoder]
        B4 -->|.pt file| C4[cough_detector_finetuned.pt]
        B5 -->|.pt file| C5[disease_classifier_v1.pt]
        B2 -->|.pt file| C2[temporal_transformer_best.pt]
        B3 -->|.npy matrix| C3[embeddings_matrix.npy]
        C3 -->|Build index locally| E[TurboVec index .tq]
        C1 --> F[Streamlit app<br>in-process inference<br>Docker Space, port 7860]
        C4 --> F
        C5 --> F
        C2 --> F
        E --> F
        E --> D[FastAPI backend, local<br>retrieval search/health<br>insights generate/demo]
        C2 --> D
        C5 --> D
    end
```

### Summary Table

| Phase | Where | What | GPU Needed? |
|-------|-------|------|-------------|
| Data Ingestion (Sprint 1) | Local | ZIP → PostgreSQL | No |
| Feature Extraction (Sprint 2) | Local | Audio → .npy spectrograms | No |
| CNN Training (Sprint 3) | **Colab** | .npy → trained model | **Yes** |
| Transformer Training (Sprint 4) | **Colab** | Synthetic cough stats → trained model | Not required (small model) |
| Embedding Extraction (Sprint 4) | **Colab** | .npy → 512-dim vectors | **Yes** |
| TurboVec Index (Sprint 5) | Local | Vectors → similarity index | No |
| Streamlit app (Sprint 5-6) | Hugging Face Docker Space / local | In-process inference (audio to report) | No |
| FastAPI backend | Local | Retrieval and insight endpoints (no audio inference) | No |

---

## 7. Preparing the Upload Package

`scripts/prepare_colab.py` prepares the upload:
1. Copies only the required files into a clean `prism-colab/` folder
2. Zips `datasets/features/` into `datasets-features.zip`
3. Prints instructions for uploading to Google Drive

You upload two things to Drive:
- the `prism-colab/` code folder
- `datasets-features.zip` (several GB of features, uploaded once and reused)

Retraining cells for the viva fixes are in `notebooks/RETRAIN_NOTES.md`.

Then open the Colab notebook and click "Run All".
