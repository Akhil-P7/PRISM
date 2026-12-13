"""Evaluate clean vs deterministic mic-simulated test sets (T13).

Replaces finetune_eval.json's mic_test and original_on_mic entries, which were
measured on the clean test set because augmentation was train-only. Evaluates
the fine-tuned checkpoint and, for the original-vs-fine-tuned comparison, the
base checkpoint, each on the same clean and mic-simulated test loaders.

Run on Colab (GPU) or locally with datasets/features present:
    python -m evaluation.mic_robustness_eval
"""

import argparse
import json
from pathlib import Path

import torch

from models.cough_detector.evaluate import evaluate
from models.cough_detector.finetune_dataset import create_finetune_loaders
from models.cough_detector.model import CoughDetector
from models.shared.checkpoint import load_checkpoint

LIMITATION = (
    "Simulated spectrogram corruption, not a recorded-microphone benchmark. "
    "Known FastMicAugment flaws (documented, not fixed): the bandpass step "
    "multiplies dB values (-80..0) by 0.1-1.0, which raises the edge bands toward "
    "0 dB instead of attenuating them; the additive gain step is removed by the "
    "per-sample z-score. From the step probabilities in the code, about 6.3% of "
    "test samples (0.3*0.6*0.5*0.7) receive no effective change."
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint", default="models/checkpoints/cough_detector_finetuned.pt"
    )
    parser.add_argument(
        "--baseline-checkpoint",
        default="models/checkpoints/cough_detector_best.pt",
        help="Model before fine-tuning, for the comparison; '' to skip.",
    )
    parser.add_argument("--manifest", default="datasets/features/manifest.csv")
    parser.add_argument("--features-dir", default="datasets/features")
    parser.add_argument("--output", default="evaluation/mic_robustness_eval.json")
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    results: dict = {
        "checkpoint": args.checkpoint,
        "baseline_checkpoint": args.baseline_checkpoint or None,
        "seed": 42,
        "augmentation": "FastMicAugment on test mel spectrograms (augment_prob=1.0, "
        "per-index seeds); no SpecAugment",
        "limitation": LIMITATION,
    }
    loaders = {
        name: create_finetune_loaders(
            args.manifest,
            args.features_dir,
            batch_size=128,
            num_workers=0,
            seed=42,
            augment_prob=1.0,
            augment_splits=splits,
        )["test"]
        for name, splits in (("clean_test", ()), ("mic_test", ("test",)))
    }
    models = {"finetuned": args.checkpoint}
    if args.baseline_checkpoint:
        models["baseline"] = args.baseline_checkpoint
    for label, checkpoint in models.items():
        model = CoughDetector(pretrained=False).to(device)
        load_checkpoint(checkpoint, model, device=device)
        for name, loader in loaders.items():
            key = name if label == "finetuned" else f"baseline_{name}"
            results[key] = evaluate(model, loader, device)
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
