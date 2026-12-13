"""
Export inference-only cough-detector weights and check they match the original.

A training checkpoint written by ``save_checkpoint`` also holds the Adam
optimizer state (two extra tensors per weight), which inference never uses.
This script writes ``<name>_inference.pt`` with only:

    model_state_dict   the weights and BatchNorm buffers
    epoch              int, copied from the source checkpoint
    metrics            dict[str, float], copied from the source checkpoint
    source_checkpoint  file name of the source checkpoint
    format             "prism-inference-v1"

Every value is a tensor or a plain Python type, so the file loads with
``torch.load(weights_only=True)``, and ``load_checkpoint`` can read it because
the ``epoch`` key is kept.

After writing, the script rebuilds two models, one from the original checkpoint
and one from the exported file, and runs both on the same seeded random inputs
(shape (1, 128, 94), uniform in [-80, 0] dB like a 3 s log-mel segment). It
compares the logits, the L2-normalised embeddings and the encode() features
with ``torch.allclose``, and checks that every state_dict tensor is identical.
It exits with status 1 if any output differs, if any tensor differs, or if the
exported file is not loadable with weights_only=True.

Only the cough detector (``models.cough_detector.model.CoughDetector``) is
supported. This script does not change which file the app loads.

Usage:
    python scripts/export_inference_weights.py \\
        models/checkpoints/cough_detector_finetuned.pt \\
        --output-dir /some/scratch/dir --report /some/scratch/dir/report.json
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.cough_detector.model import build_model  # noqa: E402
from models.shared.checkpoint import (  # noqa: E402
    load_checkpoint,
    torch_load_checkpoint,
    weights_only_failure_reason,
)

FORMAT = "prism-inference-v1"
INPUT_SHAPE = (1, 128, 94)  # channels, n_mels, frames for 3 s at 16 kHz, hop 512


def _plain_metrics(metrics: Any) -> dict[str, float]:
    """Keep only metrics that convert to float, as plain Python floats."""
    if not isinstance(metrics, dict):
        return {}
    plain = {}
    for key, value in metrics.items():
        try:
            plain[str(key)] = float(value)
        except (TypeError, ValueError):
            continue
    return plain


def export_inference_weights(source: Path, output_dir: Path) -> Path:
    """Write ``<source stem>_inference.pt`` into ``output_dir``."""
    checkpoint, _ = torch_load_checkpoint(source)
    payload = {
        "model_state_dict": checkpoint["model_state_dict"],
        "epoch": int(checkpoint.get("epoch", -1)),
        "metrics": _plain_metrics(checkpoint.get("metrics", {})),
        "source_checkpoint": source.name,
        "format": FORMAT,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    target = output_dir / f"{source.stem}_inference.pt"
    torch.save(payload, target)
    return target


def _random_inputs(n_inputs: int, seed: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return -80.0 * torch.rand((n_inputs, *INPUT_SHAPE), generator=generator)


def _max_abs_diff(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a - b).abs().max().item())


def verify_export(
    source: Path,
    exported: Path,
    *,
    n_inputs: int = 10,
    seed: int = 0,
    rtol: float = 1e-5,
    atol: float = 1e-6,
) -> dict[str, Any]:
    """Compare original and exported models on seeded random inputs."""
    device = torch.device("cpu")

    # The exported file must load in the safe mode, with no fallback. A failure
    # is recorded (and fails the check) rather than raised, so the outputs are
    # still compared and reported.
    try:
        torch_load_checkpoint(exported, allow_unsafe_fallback=False)
        exported_weights_only = True
        weights_only_error = None
    except pickle.UnpicklingError as exc:
        exported_weights_only = False
        weights_only_error = weights_only_failure_reason(exc)

    original = build_model(num_classes=1, pretrained=False, device=device)
    load_checkpoint(source, original, device=device)
    original.eval()

    restored = build_model(num_classes=1, pretrained=False, device=device)
    # This script has just written the exported file itself, so the fallback is
    # allowed here only to finish the comparison after a failed safe load.
    load_checkpoint(exported, restored, device=device, allow_unsafe_fallback=True)
    restored.eval()

    original_state = original.state_dict()
    restored_state = restored.state_dict()
    state_equal = original_state.keys() == restored_state.keys() and all(
        torch.equal(original_state[k], restored_state[k]) for k in original_state
    )

    inputs = _random_inputs(n_inputs, seed)
    outputs: dict[str, dict[str, Any]] = {}
    with torch.no_grad():
        logits_a, embed_a = original(inputs)
        logits_b, embed_b = restored(inputs)
        feats_a = original.encode(inputs)
        feats_b = restored.encode(inputs)
    for name, a, b in (
        ("logits", logits_a, logits_b),
        ("embeddings", embed_a, embed_b),
        ("encode_features", feats_a, feats_b),
    ):
        outputs[name] = {
            "allclose": bool(torch.allclose(a, b, rtol=rtol, atol=atol)),
            "max_abs_diff": _max_abs_diff(a, b),
        }

    all_close = all(entry["allclose"] for entry in outputs.values())
    return {
        "source_checkpoint": str(source.as_posix()),
        "source_bytes": source.stat().st_size,
        "exported_file": exported.name,
        "exported_bytes": exported.stat().st_size,
        "size_ratio_source_over_exported": round(
            source.stat().st_size / exported.stat().st_size, 3
        ),
        "exported_loads_with_weights_only_true": exported_weights_only,
        "weights_only_error": weights_only_error,
        "state_dict_tensors_identical": bool(state_equal),
        "n_inputs": n_inputs,
        "seed": seed,
        "input_shape": [n_inputs, *INPUT_SHAPE],
        "input_distribution": "uniform in [-80, 0] (log-mel dB range)",
        "rtol": rtol,
        "atol": atol,
        "outputs": outputs,
        "all_outputs_allclose": all_close,
        "passed": bool(all_close and exported_weights_only and state_equal),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("checkpoints", nargs="+", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--n-inputs", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--report", type=Path, default=None, help="optional JSON report path"
    )
    args = parser.parse_args(argv)

    results = []
    for source in args.checkpoints:
        exported = export_inference_weights(source, args.output_dir)
        result = verify_export(source, exported, n_inputs=args.n_inputs, seed=args.seed)
        results.append(result)
        status = "OK" if result["passed"] else "MISMATCH"
        print(
            f"{status}: {source.name} ({result['source_bytes']} B) -> "
            f"{exported} ({result['exported_bytes']} B); "
            f"outputs allclose={result['all_outputs_allclose']}"
        )

    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(results, indent=2) + "\n")

    return 0 if all(r["passed"] for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
