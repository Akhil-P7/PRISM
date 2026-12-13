# Colab work still required

No training was run on the laptop. Existing checkpoint metrics describe the old
weights. Run these cells in a GPU Colab after copying this branch to Drive as
`MyDrive/prism-colab` and placing `datasets-features.zip` there, as in the original
notebook. New checkpoints go into a new directory; do not overwrite old weights.

## Cell 1: setup

```python
from google.colab import drive
drive.mount('/content/drive')
from pathlib import Path
import os, sys, zipfile, subprocess, datetime
ROOT = Path('/content/drive/MyDrive/prism-colab')
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))
subprocess.run([sys.executable, '-m', 'pip', 'install', 'torch', 'torchvision', 'numpy', 'pandas', 'scikit-learn', 'scipy', 'loguru', 'rich', 'pyyaml', 'tqdm'], check=True)
FEATURES = Path('/content/prism_features')
FEATURES.mkdir(exist_ok=True)
with zipfile.ZipFile('/content/drive/MyDrive/datasets-features.zip') as archive:
    archive.extractall(FEATURES)
manifests = list(FEATURES.rglob('manifest.csv'))
assert len(manifests) == 1, manifests
MANIFEST = manifests[0]
FEATURES = MANIFEST.parent
OUTPUT = ROOT / 'models' / 'checkpoints' / ('viva_' + datetime.datetime.now(datetime.UTC).strftime('%Y%m%dT%H%M%SZ'))
OUTPUT.mkdir(exist_ok=False)
import torch
assert torch.cuda.is_available(), 'Select a GPU Colab runtime'
torch.manual_seed(42)
torch.cuda.manual_seed_all(42)
```

## Cell 2: base CNN with corrected policy (T11/T12)

```python
from models.cough_detector.run_training import load_config
from models.cough_detector.dataset import create_dataloaders
from models.cough_detector.model import build_model
from models.cough_detector.train import Trainer
config = load_config()
cfg = dict(config['cough_detector'])
cfg['checkpoint_dir'] = str(OUTPUT)
loaders = create_dataloaders(manifest_path=MANIFEST, features_dir=FEATURES,
    batch_size=cfg['batch_size'], num_workers=0, seed=42, imbalance=cfg['imbalance'])
model = build_model(pretrained=True, device=torch.device('cuda'))
best = Trainer(model, loaders['train'], loaders['val'], cfg, torch.device('cuda')).train()
import json
(ROOT / 'evaluation' / 'retrained_cnn_validation.json').write_text(json.dumps(best, indent=2))
```

`sampler` is the default. It forces loss pos_weight to 1.0. `pos_weight` disables
the sampler and weights the loss by n_neg/n_pos. `both` applies the sampler AND
pos_weight, which is the original double correction; use it only to reproduce
the old checkpoint as an ablation (`cfg['imbalance'] = 'both'`), never as the fix.
Do not substitute these weights into the app until evaluation is complete. The
app uses two checkpoints: the TurboVec index and the retrieval encoder are
`cough_detector_best.pt`, and the disease head was trained on
`cough_detector_finetuned.pt`. If you adopt a new base model, re-extract the
embeddings, rebuild the index and update `RETRIEVAL_ENCODER` in
frontend/resources.py together. If you adopt a new fine-tuned model, retrain the
disease head.

## Cell 3: fine-tune with the same corrected policy (T11/T12)

```python
from models.cough_detector.finetune_dataset import create_finetune_loaders
from models.cough_detector.finetune import FineTuneTrainer
from models.shared.checkpoint import load_checkpoint
model = build_model(pretrained=False, device=torch.device('cuda'))
load_checkpoint(OUTPUT / 'cough_detector_best.pt', model, device=torch.device('cuda'))
loaders = create_finetune_loaders(manifest_path=MANIFEST, features_dir=FEATURES,
    batch_size=64, num_workers=0, seed=42, imbalance=cfg['imbalance'])
best = FineTuneTrainer(model, loaders['train'], loaders['val'], torch.device('cuda'),
    checkpoint_path=OUTPUT / 'cough_detector_finetuned.pt',
    imbalance=cfg['imbalance'], monitor=cfg['monitor']).train()
(ROOT / 'evaluation' / 'retrained_finetune_validation.json').write_text(json.dumps(best, indent=2))
```

Checkpoint selection and early stopping both use val_auc (maximize) by default.
Metadata stores the monitor name, mode, value and imbalance policy. Architecture,
learning rates, batch sizes, epoch limits and freeze schedule retain their defaults.

## Cell 4: corrected mic robustness evaluation (T13)

```python
subprocess.run([sys.executable, '-m', 'evaluation.mic_robustness_eval',
    '--checkpoint', str(OUTPUT / 'cough_detector_finetuned.pt'),
    '--baseline-checkpoint', str(OUTPUT / 'cough_detector_best.pt'),
    '--manifest', str(MANIFEST), '--features-dir', str(FEATURES),
    '--output', str(ROOT / 'evaluation' / 'mic_robustness_eval_retrained.json')],
    check=True)
```

In the old `models/checkpoints/finetune_eval.json`, both `mic_test` and
`original_on_mic`, and the notebook's "Improvement on mic audio", were measured
on the clean test set and are invalid as mic-robustness evidence. The file is
kept for audit. FastMicAugment is spectrogram-domain simulation with known flaws
(listed in evaluation/mic_robustness_eval.py), not proof of real microphone
robustness. Test samples use deterministic per-index seeds and no SpecAugment.
This evaluation needs no retraining: the same command with default checkpoints
measures the current models (see evaluation/mic_robustness_eval.json if run).

## Cell 5: disease head on a subject-level split, then held-out evaluation (T14)

Before running this, copy these repo files into `ROOT` on Drive, keeping their folders. `scripts/prepare_colab.py` copies only `configs/` and `models/`, so it does not include them.
- `scripts/__init__.py`
- `scripts/train_disease_classifier.py`
- `scripts/evaluate_disease_classifier.py`
- `evaluation/__init__.py`
- `evaluation/per_dataset_eval.py`
- `evaluation/disease_split.json`
- `retrieval/vector_store/index_metadata.csv`: the real CSV of about 19 MB, not the Git LFS pointer. Run `git lfs pull` locally first.

```python
needed = ['scripts/__init__.py', 'scripts/train_disease_classifier.py',
          'scripts/evaluate_disease_classifier.py', 'evaluation/__init__.py',
          'evaluation/per_dataset_eval.py', 'evaluation/disease_split.json',
          'retrieval/vector_store/index_metadata.csv']
missing = [p for p in needed if not (ROOT / p).exists()]
assert not missing, missing
DISEASE_HEAD = OUTPUT / 'disease_classifier_split.pt'
# Backbone = the fine-tuned checkpoint the app uses today. Do NOT swap in a CNN
# retrained in Cell 3: its split comes from the Colab manifest and may differ,
# which would leak disease test subjects into the backbone's training data.
BACKBONE = ROOT / 'models' / 'checkpoints' / 'cough_detector_finetuned.pt'
SPLIT = ROOT / 'evaluation' / 'disease_split.json'
INDEX_META = ROOT / 'retrieval' / 'vector_store' / 'index_metadata.csv'
subprocess.run([sys.executable, '-m', 'scripts.train_disease_classifier',
    '--manifest', str(MANIFEST), '--features-dir', str(FEATURES),
    '--backbone', str(BACKBONE), '--split-file', str(SPLIT),
    '--index-metadata', str(INDEX_META),
    '--output', str(DISEASE_HEAD)], check=True)
subprocess.run([sys.executable, '-m', 'scripts.evaluate_disease_classifier',
    '--checkpoint', str(DISEASE_HEAD), '--backbone', str(BACKBONE),
    '--manifest', str(MANIFEST), '--features-dir', str(FEATURES),
    '--split-file', str(SPLIT), '--index-metadata', str(INDEX_META),
    '--output', str(ROOT / 'evaluation' / 'disease_classifier_eval.json')], check=True)
```

The split is built in three steps:
1. Manifest rows that are not in the TurboVec index metadata are treated as silent. This is the same reconstruction T15 uses, which reproduces `finetune_eval.json` clean_test.
2. `split_by_subject(seed=42)` runs on the whole reconstructed manifest.
3. The result is filtered to the 9 `DISEASE_CLASSES`.

Because the index metadata comes from the repo, the split does not depend on the `is_silent` flags in the Colab zip. Both scripts check that they reproduce the committed `evaluation/disease_split.json` and stop if they do not. Do not regenerate the file to get past that error.

The hyperparameters are the notebook's: Adam lr 1e-3, batch 64, 25 epochs, final epoch kept. Only the training data changed: it is now train subjects only.

Asthma, Pneumonia and LRTI have no test subjects, so the evaluator reports them with support 0 and null recall and F1. The evaluator refuses `disease_classifier_v1.pt` because it was trained on all labelled data.
