"""Re-evaluate clean versus deterministic spectrogram mic simulation."""

import argparse
import json
from pathlib import Path

import torch

from models.cough_detector.evaluate import evaluate
from models.cough_detector.finetune_dataset import create_finetune_loaders
from models.cough_detector.model import CoughDetector
from models.shared.checkpoint import load_checkpoint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint", default="models/checkpoints/cough_detector_finetuned.pt"
    )
    parser.add_argument("--manifest", default="datasets/features/manifest.csv")
    parser.add_argument("--features-dir", default="datasets/features")
    parser.add_argument("--output", default="evaluation/mic_robustness_eval.json")
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CoughDetector(pretrained=False).to(device)
    load_checkpoint(args.checkpoint, model, device=device)
    results = {
        "checkpoint": args.checkpoint,
        "seed": 42,
        "augmentation": "FastMicAugment on test mel spectrograms; no SpecAugment",
        "limitation": "Simulated spectrogram corruption, not a recorded-microphone benchmark",
    }
    for name, splits in (("clean_test", ()), ("mic_test", ("test",))):
        loader = create_finetune_loaders(
            args.manifest,
            args.features_dir,
            batch_size=128,
            num_workers=0,
            seed=42,
            augment_prob=1.0,
            augment_splits=splits,
        )["test"]
        results[name] = evaluate(model, loader, device)
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
