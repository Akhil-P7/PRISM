# AI Model Design Document

# PRISM

## Patient Respiratory Intelligence System

**Version:** 1.0 (research prototype)

**Document Type:** AI Architecture & Model Design Specification

---

# 1. Purpose

This document defines the AI architecture used in PRISM.

It explains:

* Model selection rationale
* Data representations
* Learning objectives
* Model interactions
* Retrieval-Augmented Temporal Modeling (RATM)
* What has and has not been evaluated

The aim is a respiratory analysis prototype whose outputs come with their evidence, rather than a bare cough classifier.

---

# 2. AI Philosophy

PRISM treats respiratory monitoring as a multi-stage problem.

Instead of:

Audio → Prediction

PRISM follows:

Audio → Event Detection → Temporal Understanding → Disease Classification → Retrieval → Report

Each stage solves a separate problem, and the report states which stage each statement comes from.

---

# 3. AI Pipeline Overview

```text
Raw Audio
      │
      ▼
Audio Representation Layer (log-mel spectrograms, 3 s segments)
      │
      ▼
Cough Detection Layer (ResNet-18, cough_detector_finetuned.pt)
      │  keeps the most cough-like segment
      ├──────────────────────────────┬─────────────────────────────┐
      ▼                              ▼                             ▼
Disease Classification        Retrieval Layer (TurboVec)    Temporal Intelligence
(encode() of finetuned.pt)    (encode() of best.pt)         (simulated 30-day history,
      │                              │                       synthetic-trained model)
      └──────────────┬───────────────┴─────────────────────────────┘
                     ▼
              Report Generation
```

---

# 4. Audio Representation Layer

## Objective

Transform raw audio into machine-learnable representations.

---

# Why Not Feed Raw Audio Directly?

Raw audio contains:

* Background noise
* Device-specific artifacts
* Large dimensionality

Training directly on waveforms generally needs more data and compute than this project had.

---

# Chosen Representation

## Log-Mel Spectrogram

16 kHz mono audio is split into 3 s windows (0.5 s overlap) and converted to a 128-band log-mel spectrogram (n_fft 2048, hop 512, 20–8000 Hz), then z-scored per sample.

Advantages:

* Preserves temporal information
* Preserves frequency information
* Human-auditory inspired
* Well-established in audio AI research
* Compatible with standard image-based CNN architectures

---

# Why Mel Spectrogram Instead of MFCC?

Many older audio projects use:

MFCC → LSTM

MFCCs compress the spectrum further and discard detail that a CNN can use, and they are a poorer fit for ImageNet-pretrained backbones. Log-mel spectrograms keep more of the signal.

---

# 5. Cough Detection Layer

## Objective

Decide whether a segment contains a cough and provide acoustic features for the later stages.

---

# Architecture

**Model:** ResNet-18 CNN with a 1-channel first convolution (ImageNet weights averaged over the 3 input channels).

```text
Log-Mel Spectrogram (1 channel)
        │
        ▼
   ResNet Blocks
        │
        ▼
Global Average Pooling ──► encode(): 512-D GAP features
        │
        ├──► fc_cough → cough logit → sigmoid
        └──► fc_embed → L2-normalised projection (not used by the app or the index)
```

Outputs used by PRISM:

1. `P(Cough)`: probability that the segment contains a cough.
2. `encode(x)`: the 512-D GAP features. After L2 normalisation these feed the disease head and the retrieval query.

**Two checkpoints.** The app uses `cough_detector_finetuned.pt` for the cough probability and for the disease-head features, and `cough_detector_best.pt` as a retrieval-only encoder. The TurboVec index was built from `encode()` features of `best.pt`: re-encoding 32 indexed segments with `best.pt` reproduces the stored vectors (mean cosine 1.0000), while `finetuned.pt` gives 0.949 (`evaluation/index_provenance.json`). Querying with the wrong checkpoint would compare vectors from two different feature spaces.

**Measured performance.** On the clean test split the fine-tuned detector has AUC 0.8801, accuracy 0.7461, F1 0.7691, precision 0.9325 and recall 0.6544 (`models/checkpoints/finetune_eval.json`, `clean_test`). The `mic_test` and `original_on_mic` entries in the same file are invalid: the test loader never applied the microphone augmentation (FIXES.md, T13).

**Known limitation.** ICBHI (stethoscope) segments are all labelled non-cough and Coswara segments are all cough (`evaluation/retrieval_geometry.json`, `cough_rate_by_dataset`), so part of the cough signal may be dataset identity. The per-dataset evaluation on the clean test split (`evaluation/per_dataset_eval.json`, T15) reproduces the pooled `clean_test` numbers exactly. There, ICBHI and Coswara each contain one label only, so their accuracy (1.0 and 0.8588) cannot separate cough detection from recognising the source. COUGHVID, the only source with both labels, gives AUC 0.8491 against 0.8801 pooled; its labels are COUGHVID's own automatic `cough_detected` score, not human annotation. A score that uses only the source-dataset name reaches AUC 0.6152, so dataset identity alone does not explain the pooled AUC, but the model may still use source cues.

---

# 6. Event Generation Layer (conceptual, not implemented in V1)

Purpose:

Convert segment-level predictions into structured respiratory events.

---

Input:

Audio Segment + P(Cough)

Planned output format (illustrative values, not model output):

```json
{
  "timestamp": "2026-01-10T21:04:02",
  "confidence": 0.96,
  "duration": 1.2,
  "intensity": 0.84
}
```

The V1 app scores segments but does not build event records or daily statistics from real audio. The daily statistics given to the Temporal Transformer are simulated (section 7).

---

# 7. Temporal Intelligence Layer

## Objective

Classify how coughing evolves over a 30-day window.

**Training data: synthetic only.** No public dataset has real multi-week cough recordings per patient, so the Transformer was trained, validated and tested on synthetic trajectories (`datasets/temporal/*.csv`, generated by `models/temporal_transformer/generate_temporal_data.py`). Its 100% test accuracy (`models/checkpoints/temporal_eval.json`) only shows that the synthetic classes are separable and the pipeline works; it says nothing about real patients. In the app, the model runs on a simulated history seeded from the patient ID and is labelled as such.

---

# Why Transformer?

RNNs/LSTMs process days one at a time, so early days influence later ones only through the hidden state. Self-attention lets every day attend to every other day directly, and the attention weights can be inspected.

---

# Input Features

For each day:

* Cough Count
* Average Duration
* Average Intensity
* Night Ratio
* Inter-Cough Interval

---

# Output Trajectories

The Temporal Transformer predicts one of four classes:

* `Stable`
* `Improving`
* `Increasing`
* `Abnormal`

---

# 8. Disease Classification Layer

Purpose:

Estimate a probability for each respiratory condition from the acoustic features.

---

# Architecture

An MLP head (`models/disease_classifier/classifier.py`) on the L2-normalised `encode()` features of `cough_detector_finetuned.pt`. During training (`notebooks/PRISM_Disease_Classification.ipynb`) a gradient-reversal domain branch tried to make the features uninformative about the recording device (smartphone vs stethoscope).

Output:

Probability distribution over the 9 classes in `DISEASE_CLASSES`: Healthy, COVID-19, COPD, Asthma, Pneumonia, URTI, LRTI, Bronchiectasis, Bronchiolitis.

**Evaluation status.** The notebook trained on all labelled segments with no held-out split, and the old evaluation script sampled from the same data. No disease accuracy is therefore reported. T14 added `scripts/train_disease_classifier.py`, which trains on the train subjects of `evaluation/disease_split.json` (derived from the same `split_by_subject()` call, seed 42, as the CNN split), and `scripts/evaluate_disease_classifier.py`, which reports per-class precision, recall, F1, support and the confusion matrix on the test subjects only. The retrain is pending a Colab run.

**Known confound.** In the feature manifest, COPD, Asthma, Pneumonia, URTI, LRTI, Bronchiectasis and Bronchiolitis labels come only from ICBHI (stethoscope), while COVID-19 comes only from COUGHVID and Coswara (smartphone). Class and device are therefore confounded; the domain branch is meant to reduce this, but its effect has not been measured.

---

# 9. Retrieval-Augmented Temporal Modeling (RATM)

The main design idea of PRISM.

---

# Problem

A model that outputs only "Asthma: 80%" gives no reason for the number.

---

# Proposed Solution

Retrieval-Augmented Temporal Modeling (RATM). The report shows acoustically similar segments from public datasets next to the model outputs, so a reader can see what the query resembles. These are similar recordings, not confirmed diagnoses.

---

## Components

### Vector Database (TurboVec)
Stores the 131,155 L2-normalised `encode()` vectors from `cough_detector_best.pt`. The metadata (`retrieval/vector_store/index_metadata.csv`) holds segment, subject and recording IDs, the mel path and `is_cough`. It has no diagnoses or trajectories.

### Retriever
Searches TurboVec for the nearest vectors to the query, groups them by subject, applies the similarity threshold and ranks by similarity only. There is no trajectory boosting.

### Memory Builder
Assembles the patient's (simulated) temporal statistics and trajectory and the retrieved cases into a structured "Clinical Memory".

### Insight Generator
Uses rule-based templates to turn the Clinical Memory into a readable report, and records whether the evidence came from TurboVec, illustrative examples (demo mode or no index) or nothing.

---

# 10. Embedding Strategy

Purpose:

Represent each segment as a dense vector for retrieval.

Output:

`F.normalize(encode(x))`: the 512-D global-average-pooled features of `cough_detector_best.pt`, L2-normalised (`models/embeddings/extract_embeddings.py`). The `fc_embed` projection head is not used.

The vectors are compared by inner product, which equals cosine similarity for unit vectors. The features come after a ReLU, so every entry is non-negative (`evaluation/retrieval_geometry.json`), and the vectors are crowded: for a typical query, hundreds of other rows lie within cosine 0.99.

---

# 11. Vector Database Design

Candidate Systems:

### TurboVec (Selected)

TurboVec (`turbovec` package) is an open-source implementation of the TurboQuant quantisation method published by Google Research. It is not a Google product.

Properties:
* No training step (data-oblivious quantisation).
* About 8× smaller than float32 at 4 bits: measured 7.9× (268,605,440 bytes of vectors → 34,104,414-byte index, `evaluation/retrieval_verification.json`).
* Simple CPU-only Python package.

Measured cost of the compression (`evaluation/retrieval_geometry.json`, 200 stored rows used as queries):
* Own-segment recall@1 is 0.52 (recall@10 0.635), versus 0.99 for exact float32 search.
* Only 37.5% of the top-10 results overlap the exact top 10.
* Median similarity error 0.0019, about the size of the gaps between neighbours.
* 25% of returned scores exceeded 1.0; the app caps them at 1.0 and labels them approximate.
* Median search latency 19.2 ms, versus 26.6 ms for exact brute-force search in RAM on the same laptop. At this size the main benefit is memory, not speed. No comparison with FAISS was run.

The student kept TurboVec and states this caveat in the app and documentation.

### ChromaDB
Advantages: metadata support and an easy API. Not selected for V1; it was not benchmarked.

---

# 12. Clinical Insight Generator

Purpose:

Turn the retrieved context into a readable report.

Input:
* Simulated temporal trajectory
* Disease probabilities
* Top-K retrieved cases (or illustrative examples, labelled as such)

Output:
A structured text report with:
* Narrative summary
* Severity assessment (Low/Medium/High), based on the simulated context
* Observations (e.g. "Nighttime coughing is prominent")
* The evidence source for each part

---

# 13. Model Evaluation Strategy

| Component | Metrics | Status |
|-----------|---------|--------|
| Cough detection | Accuracy, precision, recall, F1, ROC AUC | Clean test measured (`finetune_eval.json`, `clean_test`); mic-robustness numbers invalid, rerun pending (T13); per-dataset results in `evaluation/per_dataset_eval.json` (T15) |
| Temporal intelligence | Accuracy, macro F1, confusion matrix | Synthetic test set only (`temporal_eval.json`) |
| Disease classification | Per-class precision, recall, F1, confusion matrix | Not evaluated on held-out subjects yet (T14 scripts ready, Colab retrain pending) |
| Retrieval | Own-segment recall@K, overlap with exact search | Measured (`evaluation/retrieval_geometry.json`); clinical relevance not measured |

---

# 14. Model Training Strategy

Phase 1: Train the ResNet-18 cough detector (`cough_detector_best.pt`) and extract `encode()` embeddings for the index.

Phase 2: Fine-tune the detector (`cough_detector_finetuned.pt`).

Phase 3: Train the disease head on `encode()` features of the fine-tuned detector.

Phase 4: Generate synthetic temporal datasets.

Phase 5: Train the Temporal Transformer on the synthetic data.

Phase 6: Build the TurboVec index from the Phase 1 embeddings.

Phase 7: Implement the RATM pipeline (Memory Builder + Insight Generator).

Training ran on Google Colab. Retraining with the corrected imbalance and checkpoint-selection settings (T11/T12) is pending; see `notebooks/RETRAIN_NOTES.md`.

---

# 15. Future Model Evolution

Future versions may include:

## Real longitudinal data
Train and evaluate the Temporal Transformer on real repeated recordings.

## Environmental Correlation Engine
Add AQI, humidity and temperature as extra Temporal Transformer features.

## Audio Foundation Models
Replace ResNet-18 with larger pretrained audio models (e.g. Wav2Vec2, Audio Spectrogram Transformer, BEATs).

## Multi-Modal Learning
Fuse acoustic embeddings, temporal sequences and environmental time series into one embedding space.

---

# 16. AI Architecture Summary

PRISM uses a staged architecture:

```text
Audio
   │
   ▼
Log-Mel Spectrogram
   │
   ▼
ResNet-18 (finetuned.pt: cough probability, disease features;
           best.pt: retrieval features)
   │
   ├───────────────┬────────────────────┐
   ▼               ▼                    ▼
Disease head   TurboVec retrieval   Temporal Transformer
(9 classes)    (approximate)        (synthetic-trained, simulated input)
   │               │                    │
   └───────┬───────┴────────────────────┘
           ▼
      RATM Engine
           │
           ▼
   Report Generation
```

This architecture balances practicality, research depth and computational feasibility within a student-led research project. Its main open items are a held-out disease evaluation, real longitudinal data and a less lossy retrieval index.
