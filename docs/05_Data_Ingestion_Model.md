# Data Ingestion & Unified Data Model

# PRISM

## Patient Respiratory Intelligence System

**Version:** 1.0
**Document Type:** Data Engineering Specification

---

# 1. Purpose

This document defines:
* Dataset selection
* Dataset integration strategy
* Unified schema design
* Data normalization rules
* Data ingestion pipeline
* Mapping between external datasets and PRISM

This document serves as the bridge between Public Datasets, AI Models, and the Database Layer.

---

# 2. Selected Datasets

After evaluation, PRISM incorporates the following datasets:

## Primary Dataset: COUGHVID V3
**Role:** Primary cough detection dataset (116,933 of the 131,155 indexed segments, `evaluation/retrieval_geometry.json`).
**Reason:** Largest of the three, real-world smartphone recordings, metadata including health status.
**Used For:** Cough detector training and evaluation, the TurboVec index, and the COVID-19/Healthy labels of the disease head.
**Note:** Cough/non-cough labels come from COUGHVID's own `cough_detected > 0.5` score, not from manual annotation.

## Secondary Dataset: Coswara
**Role:** Supplementary cough dataset (6,288 indexed segments).
**Reason:** Smartphone cough recordings with participant metadata (COVID status).
**Used For:** Cough detector training and evaluation, the TurboVec index, and disease-head labels.
**Note:** Every Coswara segment is labelled cough (`cough_rate_by_dataset` in `evaluation/retrieval_geometry.json`).

## Auxiliary Dataset: ICBHI 2017
**Role:** Respiratory pathology dataset (7,934 indexed segments).
**Reason:** Clinical stethoscope recordings with patient diagnoses.
**Used For:** Non-cough examples for the cough detector, the TurboVec index, and most disease classes of the disease head.
**Note:** Every ICBHI segment is labelled non-cough, and COPD, Asthma, Pneumonia, URTI, LRTI, Bronchiectasis and Bronchiolitis labels come only from ICBHI. Dataset (and device) is therefore confounded with both the cough label and the disease label. The per-dataset cough-detector results are in `evaluation/per_dataset_eval.json` (T15).

---

# 3. Data Modeling Philosophy

The datasets have different structures. Instead of forcing them into one strict external format, PRISM introduces a common internal abstraction hierarchy:

`Dataset → Subject → Recording → Segment → Event`

---

# 4. Unified Data Model

## Entity: Dataset
Represents the source dataset.
* **Fields:** `id` (UUID), `name` (String), `version` (String), `description` (String)

## Entity: Subject
Represents a person.
* **Fields:** `id` (UUID), `dataset_id` (UUID), `source_subject_id` (String), `age` (Integer), `gender` (String), `respiratory_condition` (String), `has_fever` (Boolean), `is_smoker` (Boolean)

## Entity: Recording
Represents a single recording.
* **Fields:** `id` (UUID), `subject_id` (UUID), `file_path` (String), `duration` (Float), `equipment` (String), `is_cough` (Boolean)

## Entities: Segment & Event (Conceptual / V2 Roadmap)
Used during inference and RATM processing, but persisted as features rather than raw SQL rows in V1.
* **Segment:** Represents audio chunks (`start_time`, `end_time`, `confidence`).
* **Event:** Represents detected respiratory events (`event_type`, `duration`, `intensity`, `confidence`). Version 1 focuses exclusively on **Cough**.

---

# 5. Dataset Field Mapping

Different datasets are normalized into PRISM's unified schema.

## COUGHVID Mapping
| COUGHVID Field        | PRISM Field           |
| --------------------- | --------------------- |
| `uuid`                | `recording.file_path` / `subject.source_subject_id` |
| `age`                 | `subject.age`         |
| `gender`              | `subject.gender`      |
| `respiratory_condition`| `subject.respiratory_condition` |

## Coswara Mapping
| Coswara Field         | PRISM Field           |
| --------------------- | --------------------- |
| `subject_id`          | `subject.source_subject_id` |
| `age`                 | `subject.age`         |
| `gender`              | `subject.gender`      |
| `covid_status`        | `subject.respiratory_condition` |
| `cough_heavy.wav`     | `recording.file_path` |

## ICBHI Mapping
| ICBHI Field           | PRISM Field           |
| --------------------- | --------------------- |
| `patient_id`          | `subject.source_subject_id` |
| `age`                 | `subject.age`         |
| `gender`              | `subject.gender`      |
| `diagnosis`           | `subject.respiratory_condition` |
| `wav_file`            | `recording.file_path` |

---

# 6. Data Normalization Rules

## Gender Normalization
* "M", "male", "Male" → `Male`
* "F", "female", "Female" → `Female`

## Health Status Normalization
Each adapter maps its source field into `subject.respiratory_condition`; the values stay dataset-specific (labels found in `datasets/features/manifest.csv`):
* COUGHVID (`status`): Healthy, Symptomatic, COVID-19, Unknown
* Coswara (`covid_status`): Healthy, COVID-19, Exposed, Recovered, Respiratory Illness
* ICBHI (`diagnosis`): Healthy, COPD, URTI, LRTI, Pneumonia, Bronchiectasis, Bronchiolitis, Asthma

The disease head uses only segments whose label is one of the 9 `DISEASE_CLASSES` in `models/disease_classifier/classifier.py`: Healthy, COVID-19, COPD, Asthma, Pneumonia, URTI, LRTI, Bronchiectasis, Bronchiolitis. Segments labelled Unknown, Symptomatic, Exposed, Recovered or Respiratory Illness are left out of disease training.

---

# 7. Data Ingestion Pipeline

1. **Raw Dataset Import:** Download and extract COUGHVID, Coswara, ICBHI.
2. **Validation:** Check for missing files, corrupt audio, invalid metadata.
3. **Normalization:** Standardize labels, gender values, and health categories.
4. **Audio Standardization:** Resample recordings to 16 kHz mono and split into 3 s windows with 0.5 s overlap (`pipelines/preprocessing/audio_config.py`).
5. **Feature Generation:** Save 128-band log-mel and 40-coefficient MFCC arrays per segment as `.npy` files, plus `datasets/features/manifest.csv` (`pipelines/preprocessing/run_feature_extraction.py`).
6. **Storage:** Populate the PostgreSQL database during ingestion. Embedding extraction later writes `models/embeddings/embeddings_metadata.csv`.

---

# 8. Directory Structure

```text
datasets/
    raw/
        coughvid/   (+ coughvid.zip)
        coswara/    (+ coswara.zip)
        icbhi/      (+ icbhi.zip)
    features/
        mel/          one .npy log-mel per segment
        mfcc/         one .npy MFCC per segment
        manifest.csv  segment index with dataset, subject, label, is_cough
    temporal/
        temporal_{train,val,test}.csv   synthetic 30-day data for the Temporal Transformer
```

---

# 9. Future Expansion

The data ingestion model is intentionally extensible. Future datasets may include:
* Patient hospital recordings
* Wearable microphone streams
* Home monitoring systems

New sources would need a new adapter in `pipelines/ingestion/`; the Dataset → Subject → Recording schema is intended to stay the same.
