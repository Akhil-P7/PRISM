# PRISM: CNN & Embedding Pipeline Overview

This document summarizes the architecture, implementation, and verification of the primary machine learning pipeline for the PRISM project, covering the transition from raw audio features to compressed vector search indices.

---

## 1. CNN Cough Detector (Sprint 3)

The foundation of the PRISM system is the Convolutional Neural Network (CNN) designed to differentiate coughs from background noise and other sounds.

- **Base Architecture:** ResNet-18 backbone (originally designed for images), adapted for audio processing.
- **Audio Modifications:** The first convolutional layer was modified to accept single-channel (mono) Mel-spectrogram inputs instead of 3-channel RGB images. We leveraged ImageNet pre-trained weights by averaging the RGB channel weights into a single channel.
- **Dual-Head Design:** The model features two output heads:
  1. A binary classifier head (`fc_cough`) outputting a probability logit.
  2. A projection head (`fc_embed`) yielding 512-dimensional embeddings. This head is **not** used for retrieval or by the app; see section 2.
- **Training Environment:** Google Colab (T4 GPU).
- **Dataset:** 3 s log-mel segments from COUGHVID, Coswara and ICBHI with a subject-level split. The 131,155 segments in the index break down as COUGHVID 116,933, ICBHI 7,934 and Coswara 6,288 (`evaluation/retrieval_geometry.json`).
- **Validation metrics of the selected checkpoint** (stored in `cough_detector_best.pt` metadata, epoch 4). These are **validation-split** numbers, not a held-out test result, and the checkpoint was selected on validation loss:
  - **Accuracy:** `0.742`
  - **AUC:** `0.8786`
  - **F1 Score:** `0.7663`
  - **Precision:** `0.9330`
  - **Recall:** `0.6501`
- **Held-out test result** (for the later fine-tuned checkpoint, `cough_detector_finetuned.pt`): clean-test AUC 0.8801, accuracy 0.7461, F1 0.7691, precision 0.9325, recall 0.6544 (`models/checkpoints/finetune_eval.json`, `clean_test`). The `mic_test` and `original_on_mic` entries in that file are invalid (FIXES.md, T13).
- **Caveat:** ICBHI segments are all non-cough and Coswara segments all cough, so some of this performance may come from recognising the dataset. `evaluation/per_dataset_eval.json` (T15, fine-tuned checkpoint) gives AUC 0.8491 on COUGHVID, the only source with both labels, against 0.8801 pooled.
- **Output:** checkpoint saved as `cough_detector_best.pt`. This is the checkpoint the TurboVec index was built from.

---

## 2. Embedding Extraction Pipeline

To enable semantic search and patient clustering, we extracted dense representations (embeddings) from the trained CNN.

- **Extraction Strategy:** Instead of the classifier or projection head outputs, we passed all 131,155 segments through `cough_detector_best.pt` and took `model.encode(x)`: the `AdaptiveAvgPool2d` output after ResNet's `layer4`, i.e. the **512-dimensional GAP features** that feed the cough head (`models/embeddings/extract_embeddings.py`).
- **Normalization:** Vectors were L2-normalised after extraction. For unit vectors, squared Euclidean distance equals 2 − 2 × cosine similarity, so both give the same ranking.
- **Which checkpoint queries the index:** the app must encode queries with the same checkpoint. Re-encoding 32 indexed segments with `best.pt` reproduces the stored vectors (mean cosine 1.0000); `cough_detector_finetuned.pt` gives 0.949 and, even with exact search, a segment then found itself in its top 10 only 3/32 times (`evaluation/index_provenance.json`). The app therefore loads `best.pt` as a retrieval-only encoder, while the disease head uses `encode()` features of `finetuned.pt`.
- **Output:**
  - `embeddings_matrix.npy` (131,155 × 512 float32 values, 268,605,440 bytes of vector data per `evaluation/retrieval_verification.json`; local only, not committed)
  - `embeddings_metadata.csv` (Git LFS; row-aligned, with `subject_id`, `recording_id`, `mel_path`, `is_cough`)

---

## 3. TurboVec Indexing & Retrieval Engine

To search the 131,155 vectors on a CPU with little memory, we built a compressed vector index.

- **TurboVec Compression:** We used `turbovec`, an open-source implementation of Google Research's TurboQuant method (not a Google product), to compress the float32 embeddings into a 4-bit quantised index.
- **Compression Ratio:** 268,605,440 bytes of vectors → 34,104,414-byte index (about 256.2 MiB → 32.5 MiB), i.e. about 8× (measured 7.9×, `evaluation/retrieval_verification.json`).
- **Cost of compression:** the index is lossy on these embeddings. Using 200 stored rows as queries, it ranks the row itself first 52% of the time (63.5% within the top 10) versus 99% for exact float32 search, and 37.5% of its top 10 overlap the exact top 10 (`evaluation/retrieval_geometry.json`). The vectors are non-negative and crowded (for a typical query, hundreds of rows lie within cosine 0.99), so the quantisation error (median 0.0019) is about as large as the gaps between neighbours.
- **Latency:** median 19.2 ms per TurboVec search versus 26.6 ms for exact brute-force search in RAM on the development laptop (same file), so the gain at this size is memory, not speed.
- **FastAPI Integration:** We built a local API (`backend/api/retrieval.py`) that loads this index as a thread-safe singleton, exposing endpoints to search for both similar individual audio segments and aggregate patient matches.

---

## 4. Semantic Coherence Check

An earlier sprint note reported "84.0% semantic coherence (42/50 matches)" from 10 hand-run queries. That run was not saved in the repository, and 10 queries are too few to support a percentage, so it is no longer quoted.

The saved measurement is `evaluation/retrieval_geometry.json` (200 stored rows used as queries; neighbours 2–10, excluding the query row itself):

| Agreement with the query | TurboVec neighbours | Exact-search neighbours | Random pairs (chance) |
|--------------------------|---------------------|-------------------------|-----------------------|
| Same `is_cough` label | 77.7% | 77.9% | 54.4% |
| Same source dataset | 92.3% | 93.4% | 80.4% |

So neighbours share the cough label more often than chance, but they also mostly come from the same dataset, and dataset and cough label are linked (ICBHI all non-cough, Coswara all cough). This shows the embedding space has some structure; it does not show that retrieved cases are clinically similar.

---

## 5. Next Steps Completed: Temporal Transformer (Sprint 4)

The Temporal Transformer has been fully implemented, trained, and verified. See the dedicated documentation:

**[Temporal Transformer Pipeline Overview](13_Temporal_Transformer_Deep_Dive.md)**

- **Architecture:** 3-layer encoder-only Transformer (407,236 trainable parameters) with sinusoidal positional encoding
- **Input:** 30-day windows of 5 daily cough statistics
- **Training data:** synthetic only (`datasets/temporal/*.csv`); no real longitudinal recordings exist in the datasets
- **Output:** 4 trajectory classes (Stable, Improving, Increasing, Abnormal)
- **Test Results:** 100% accuracy, 1.0 macro F1 on the synthetic test set (`models/checkpoints/temporal_eval.json`); not evidence about real patients
- **Checkpoint:** `models/checkpoints/temporal_transformer_best.pt`

---

## 6. RATM Integration (done)

TurboVec retrieval is now wired into the insight generation layer and the Streamlit app (FIXES.md, T08). Queries use `F.normalize(encode(x))` of `cough_detector_best.pt`; cases are ranked by similarity only (no trajectory boosting); scores are capped at 1.0 and labelled approximate; and each report records whether its evidence came from TurboVec, illustrative examples or nothing.
