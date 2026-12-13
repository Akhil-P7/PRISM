# Testing Strategy & Evaluation Framework

# PRISM

## Patient Respiratory Intelligence System

**Version:** 1.0 (research prototype)
**Document Type:** Quality Assurance & Testing Specification
**Framework:** Pytest

---

# 1. Purpose

This document describes how PRISM is tested and what has been evaluated. There are two parts:

1. **Software testing**: does the code do what it claims (pytest suite in `tests/`)?
2. **Model evaluation**: how well do the models perform, and on what data (results under `evaluation/` and `models/checkpoints/*_eval.json`)?

---

# 2. Software Test Layout

`pytest` reads `testpaths = ["tests"]` from `pyproject.toml`. The tree at the time of writing:

```text
tests/
├── __init__.py
├── conftest.py               # shared fixtures (sample audio config, subject and recording dicts)
├── _assets.py                # skip helper: tests that need real checkpoints/index skip when the file is
│                             #   missing or is only a Git LFS pointer
├── test_cough_dataset.py     # subject-level split has no overlap, item shapes, train-only augmentation, pos_weight
├── test_cough_model.py       # forward/encode shapes, fc_embed output is L2-normalised, checkpoint round trip
├── test_retrieval.py         # search-result and patient aggregation, FastAPI retrieval endpoints (TestClient),
│                             #   real-index search (skipped without the LFS index)
├── unit/
│   ├── __init__.py
│   ├── test_app_inference.py     # disease head gets normalize(encode(x)) of the most cough-like segment;
│   │                             #   retrieval embedding comes from the retrieval encoder; audio decoding
│   │                             #   (WAV/OGG, librosa and ffmpeg fallbacks, empty or undecodable input)
│   ├── test_checkpoint.py        # weights_only checkpoint loading, logged fallback, strict mode does not run
│   │                             #   pickled code; inference-weights export matches the original (T16)
│   ├── test_disease_scripts.py   # disease split is subject-level and follows the CNN split; split file detects
│   │                             #   a different manifest or edits; training uses only train rows; evaluator
│   │                             #   refuses a plain state_dict or a mismatched split/backbone; never overwrites
│   │                             #   a checkpoint; per-class metrics on test subjects (T14)
│   ├── test_finetune_dataset.py  # mic-test augmentation is applied, reproducible, no test-time SpecAugment
│   ├── test_per_dataset_eval.py  # per-dataset metrics, undefined values reported as null with a reason,
│   │                             #   dataset-name-only baseline, split reconstruction (T15)
│   ├── test_project_setup.py     # package imports (backend, database, models, retrieval, pipelines, evaluation)
│   ├── test_ratm_pipeline.py     # evidence source (turbovec / illustrative / none) survives to the API;
│   │                             #   simulated history is patient-specific and repeatable
│   ├── test_report_wiring.py     # the app report and the API service send retrieval_embedding to TurboVec
│   │                             #   and backbone_embedding to the disease head
│   ├── test_resources.py         # index load failure is reported and not retried
│   ├── test_retrieval_engine.py  # similarity threshold, ranking ignores trajectory, scores capped at 1.0
│   └── test_training_policy.py   # imbalance modes (sampler / pos_weight / both), checkpoint monitor,
│                                 #   both trainers select and early-stop on the monitored metric
└── integration/
    ├── __init__.py
    ├── test_app_boot.py          # home and insights pages run without exceptions (Streamlit AppTest);
    │                             #   demo report is labelled simulated and illustrative
    └── test_audio_report.py      # WAV and OGG clips go through the real models and index and produce a
                                  #   report with TurboVec evidence and 9 disease probabilities
                                  #   (skipped without the real files)
```

There is no `tests/e2e/` or `tests/fixtures/` directory. Test data is created inside the tests: small synthetic `.npy` mel files and manifests (`tmp_path`), generated tones and noise encoded to WAV/OGG/WebM/M4A, random unit vectors, and `unittest.mock`/`monkeypatch` stubs for search engines and model outputs.

Tests that need the real `.pt` checkpoints or the TurboVec index skip with a reason when only Git LFS pointer files are present (`tests/_assets.py`).

Run everything with:
```bash
pytest
```

---

# 3. Model Evaluation

Software tests check that the code runs as intended; model evaluation measures performance. Each line below names the file the number comes from.

## 3.1 Cough Detection (ResNet-18)
- **Clean test split** (subject-level): `models/checkpoints/finetune_eval.json`, `clean_test`, for `cough_detector_finetuned.pt`: AUC 0.8801, accuracy 0.7461, F1 0.7691, precision 0.9325, recall 0.6544.
- **Validation metrics** stored in checkpoint metadata: `cough_detector_best.pt`, epoch 4: AUC 0.8786, accuracy 0.742, F1 0.7663, precision 0.933, recall 0.6501. These are validation numbers, not test numbers.
- **Invalid:** `mic_test` and `original_on_mic` in `finetune_eval.json`. The test loader never applied the microphone augmentation, so both are clean-test numbers (FIXES.md, T13). `evaluation/mic_robustness_eval.py` produces replacements after a Colab run.
- **Per-dataset evaluation** (T15, `evaluation/per_dataset_eval.py` → `evaluation/per_dataset_eval.json`, full clean test split of 19,733 segments). Its overall numbers reproduce `finetune_eval.json` `clean_test` exactly. In this split ICBHI is all non-cough (accuracy 1.0 equals specificity) and Coswara all cough (accuracy 0.8588 equals recall), so neither says anything about separating coughs from non-coughs within a source. COUGHVID, the only source with both labels, gives AUC 0.8491 (pooled 0.8801). A score using only the source-dataset name reaches AUC 0.6152. COUGHVID labels are COUGHVID's own automatic `cough_detected` score. The split was reconstructed from the TurboVec index rows because the current `manifest.csv` is newer than the checkpoint; the exact match with `clean_test` is the evidence that it is the same split.
- Primary metrics: ROC-AUC (threshold-free), F1, precision and recall. The current operating point has high precision and low recall.

## 3.2 Disease Classification
- **No held-out evaluation yet.** The shipped head (`disease_classifier_v1.pt`) was trained on all labelled segments without a split. T14 added `scripts/train_disease_classifier.py` (trains on the train subjects of `evaluation/disease_split.json`, which follows the CNN's subject split) and `scripts/evaluate_disease_classifier.py` (per-class precision, recall, F1, support and confusion matrix on the test subjects only; it refuses the old plain `state_dict`). The retrain is pending a Colab run. No disease accuracy should be quoted until then.

## 3.3 Temporal Intelligence (Transformer)
- **Synthetic data only.** `models/checkpoints/temporal_eval.json` (identical to `evaluation/temporal_analysis/temporal_eval.json`): 100% accuracy and macro F1 1.0 on 300 synthetic test patients. This shows the synthetic classes are separable and the pipeline works; it is not evidence about real patients.

## 3.4 Retrieval (TurboVec)
- **Index fidelity** (`evaluation/retrieval_geometry.json`, 200 stored rows used as queries): own-segment recall@1 0.52 and recall@10 0.635 for the 4-bit index, versus 0.99 for exact float32 search; 37.5% top-10 overlap with exact search; median similarity error 0.0019; 25% of returned scores above 1.0 (capped in the app).
- **Query/index provenance** (`evaluation/index_provenance.json`): re-encoding indexed segments with `cough_detector_best.pt` reproduces the stored vectors (mean cosine 1.0000); `cough_detector_finetuned.pt` does not (0.949).
- **App path** (`evaluation/retrieval_verification.json`): four inputs through the app's retrieval path all return TurboVec cases; compression measured at 7.9×.
- **Not measured:** whether retrieved cases are clinically relevant (e.g. share a diagnosis with the query). The index metadata has no diagnoses.

---

# 4. Continuous Integration

`.github/workflows/huggingface_sync.yml` runs on pushes to `main`, on pull requests and on manual dispatch:

1. **`checks` job:** installs `requirements-space.txt` plus the tools, then runs `ruff check .`, `black --check .`, `isort --check-only --settings-path pyproject.toml .` and `pytest -q`. LFS files are checked out so model-dependent tests can run.
2. **`sync-to-hub` job:** only on `main` and only if `checks` passed; fetches all LFS objects and pushes to the Hugging Face Space.

This `checks` job was added in T18. The workflow pins the linters (ruff 0.8.6, black 24.10.0, isort 5.13.2). Black and isort match the pre-commit hooks; the pre-commit ruff hook is still `v0.8.0`, while `requirements.txt` and CI use 0.8.6. MyPy runs only as a pre-commit hook, on explicit project folders (`.pre-commit-config.yaml`).

---

# 5. Mocking & Test Data

- **Audio:** generated tones/noise, written to temporary files or in-memory buffers; no patient audio is needed.
- **Features:** tiny synthetic `.npy` mel arrays and manifests in `tmp_path`.
- **Embeddings:** random 512-D vectors, normalised to unit length.
- **Models and search:** `unittest.mock` and `monkeypatch` replace search engines, model outputs and loaders where the test is about wiring, not weights.
