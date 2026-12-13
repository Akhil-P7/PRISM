# PRISM Cough Detector: CNN Implementation & Working Guide

## 1. Overview
The Cough Detector is a convolutional neural network (CNN) designed to identify cough events from Patient respiratory audio recordings. It operates on **Mel Spectrograms** (visual representations of audio frequencies over time) and serves two primary purposes:
1. **Binary Classification**: Determines if a 3-second audio segment contains a cough (`is_cough = True/False`).
2. **Feature Extraction**: `encode()` returns the 512-dimensional global-average-pooled (GAP) features of a segment. L2-normalised `encode()` features of `cough_detector_best.pt` are what the **TurboVec** index stores and what the app queries with; L2-normalised `encode()` features of `cough_detector_finetuned.pt` feed the disease head.

---

## 2. Model Architecture
The model is implemented in PyTorch (`models/cough_detector/model.py`) and utilizes a modified **ResNet-18** architecture.

### Backbone Adaptation
Standard ResNet-18 is designed for RGB images (3 color channels). Respiratory audio is single-channel (mono).
- **The Fix**: We modified the first convolutional layer (`conv1`) to accept **1 input channel** instead of 3.
- **Transfer Learning**: To retain the benefits of ImageNet pretraining, the weights of the original 3 channels were averaged into the new single channel. The intent is to reuse low-level edge and texture filters; the benefit over random initialisation was not measured in this project.

### Dual-Head Output
After the ResNet backbone extracts features, a Global Average Pooling layer flattens the output into a 512-dimensional tensor. This tensor branches into two specialized heads:
1. **Cough Head (`fc_cough`)**: A simple linear layer that outputs a single logit. This is passed through a Sigmoid function to give a probability (0.0 to 1.0) of a cough being present.
2. **Embedding Head (`fc_embed`)**: A multi-layer perceptron (Linear → BatchNorm → ReLU → Linear) that projects the features into an L2-normalised 512-dim vector. It is returned by `forward()` but **not used** by the app, the disease head or the TurboVec index. Retrieval and the disease head both use the GAP features from `encode()`, L2-normalised afterwards (see `frontend/inference.py` and `models/embeddings/extract_embeddings.py`).

---

## 3. Data Pipeline & DataLoader

The pipeline (`models/cough_detector/dataset.py`) turns the per-segment log-mel `.npy` files created in Sprint 2 (131,155 segments are in the index) into training batches.

> [!IMPORTANT]
> **Subject-Level Splitting (Zero Data Leakage)**
> Traditional 80/20 random splits are dangerous in medical AI because audio from the *same patient* might end up in both the training and testing sets, causing the model to "memorize" the patient's background noise rather than learning to detect coughs. We implemented strict **subject-based splitting**, guaranteeing that a patient in the Test set has never been seen by the model during Training.

### Class Imbalance Handling
Over all 131,155 indexed segments there are 84,763 coughs and 46,392 non-coughs (FIXES.md, T11). The original training used **two** corrections at once:
1. **Weighted Random Sampler**: the `DataLoader` samples the minority class (non-cough) more often, so batches are roughly balanced.
2. **Loss Weighting**: `BCEWithLogitsLoss(pos_weight = n_neg / n_pos)`, about 0.55. Because coughs are the majority, this weight is below 1 and **down-weights coughs** again on top of already balanced batches.

This double correction is consistent with the high precision and low recall of the existing checkpoints (clean test: precision 0.9325, recall 0.6544, `models/checkpoints/finetune_eval.json`), though only a retrain can confirm it is the cause. The policy is now set by `imbalance` in `configs/training.yaml`: `sampler` (default; loss weight 1.0), `pos_weight` (no resampling) or `both` (reproduces the original setup for ablation). Retraining with the new default is pending (`notebooks/RETRAIN_NOTES.md`).

### On-the-Fly Augmentation (SpecAugment)
To reduce overfitting, we apply **SpecAugment** (`models/shared/transforms.py`) to the training split only (never at validation or test time):
- **Time Masking**: Randomly zeros out vertical blocks of time (simulates audio dropping out).
- **Frequency Masking**: Randomly zeros out horizontal bands of frequencies (simulates different microphone hardware constraints).
- **Gaussian Noise**: Adds slight background static.

---

## 4. Training Strategy

The training loop (`models/cough_detector/train.py`) is designed for stability and convergence:

- **Optimizer**: `Adam` with a base learning rate of `0.001`.
- **Scheduler**: `CosineAnnealingLR` gradually reduces the learning rate in a cosine curve over 50 epochs, allowing the model to make large adjustments early on, and fine-tune its weights as it gets closer to the optimal solution.
- **Checkpoint selection and early stopping**: the existing checkpoints were selected on validation loss, even though AUC was meant to be the primary metric. The trainer now uses `monitor` in `configs/training.yaml` (default `val_auc`, maximised; `val_loss` also available) for both checkpoint selection and early stopping, with `patience=7`, and stores the monitored value in the checkpoint metadata (T12). Existing checkpoints have not been retrained yet.
- **Metrics Tracking**: Alongside loss, we track **AUC-ROC**, **F1-Score**, precision and recall. AUC-ROC is the primary metric because it does not depend on a threshold or on class balance the way accuracy does.

---

## 5. Performance & Hardware Considerations

### The CPU/Disk Bottleneck
Because your system utilizes an **Intel UHD 620 integrated GPU**, PyTorch falls back to the CPU for training.

By default, PyTorch attempts to spawn multiple background processes (`num_workers=4`) to load data from the hard drive while the CPU trains the network. However, on Windows, PyTorch multiprocessing can frequently cause deadlocks (hanging indefinitely).

To ensure stability, we are currently utilizing `num_workers=0` (loading data on the main thread). Because the CPU must wait for the hard drive to load 131,000 files sequentially per epoch, training is constrained by **Disk I/O speeds**, not CPU computation.

The batch size was set to `128` to reduce per-batch Python overhead. Full training was later moved to Google Colab (see `11_Colab_Training_Workflow.md`).
