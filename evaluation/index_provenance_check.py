"""Which checkpoint produced the TurboVec index, and does the app's query match it?

Re-encodes a fixed random sample of indexed segments with each cough-detector
checkpoint and compares the result with the stored row of
models/embeddings/embeddings_matrix.npy (the matrix the index was built from).
Cosine 1.0 means "this checkpoint produced the index".

It then asks, for each checkpoint, whether each re-encoded segment finds itself
(or its own subject) in the top 10 using (a) exact float32 search over the matrix
and (b) the 4-bit TurboVec index.

Needs datasets/features/ (mel .npy files) locally. CPU only, a few minutes.
Run from the repo root:  python -m evaluation.index_provenance_check
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as functional

from backend.services.retrieval_service import get_engine
from models.cough_detector.model import build_model
from models.shared.checkpoint import load_checkpoint

SEED = 0
N_SAMPLE = 32
K = 10
MATRIX = Path("models/embeddings/embeddings_matrix.npy")
METADATA = Path("retrieval/vector_store/index_metadata.csv")
FEATURES = Path("datasets/features")
CHECKPOINTS = ("cough_detector_best.pt", "cough_detector_finetuned.pt")
OUTPUT = Path("evaluation/index_provenance.json")


def main() -> None:
    device = torch.device("cpu")
    matrix = np.load(MATRIX, mmap_mode="r")
    meta = pd.read_csv(METADATA)
    rows = np.sort(np.random.default_rng(SEED).choice(len(meta), N_SAMPLE, False))

    mels = []
    for i in rows:
        mel = torch.from_numpy(np.load(FEATURES / meta.mel_path[i])).float()[None]
        mels.append((mel - mel.mean()) / mel.std().clamp(min=1e-6))  # app's z-score
    batch = torch.stack(mels)
    stored = functional.normalize(torch.from_numpy(np.array(matrix[rows])), dim=1)

    result: dict = {
        "seed": SEED,
        "n_sample": N_SAMPLE,
        "rows": rows.tolist(),
        "cosine_to_stored_rows": {},
    }
    encoded = {}
    for name in CHECKPOINTS:
        model = build_model(num_classes=1, pretrained=False, device=device)
        load_checkpoint(Path("models/checkpoints") / name, model, device=device)
        model.eval()
        with torch.no_grad():
            encoded[name] = functional.normalize(model.encode(batch), dim=1)
        cos = (encoded[name] * stored).sum(dim=1)
        result["cosine_to_stored_rows"][name] = {
            "mean": float(cos.mean()),
            "min": float(cos.min()),
            "max": float(cos.max()),
        }

    # Self-retrieval: does an indexed segment find itself when encoded by each
    # checkpoint? The app queries with the index checkpoint (best.pt) since the
    # review; it used finetuned.pt before.
    full = np.asarray(matrix, dtype=np.float32)
    engine = get_engine()
    result["queries_find_themselves_top10"] = {}
    for name in CHECKPOINTS:
        hits = {"exact": [0, 0], "turbovec": [0, 0]}  # [own segment, own subject]
        for query, i in zip(encoded[name].numpy(), rows, strict=True):
            exact_top = np.argsort(-(full @ query))[:K]
            approx_top = [m.embedding_idx for m in engine.search(query, k=K)]
            for key, top in (("exact", exact_top), ("turbovec", approx_top)):
                hits[key][0] += int(i in {int(t) for t in top})
                hits[key][1] += int(meta.subject_id[i] in set(meta.subject_id[top]))
        result["queries_find_themselves_top10"][name] = {
            key: {"own_segment": f"{a}/{N_SAMPLE}", "own_subject": f"{b}/{N_SAMPLE}"}
            for key, (a, b) in hits.items()
        }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result["cosine_to_stored_rows"], indent=2))
    print(json.dumps(result["queries_find_themselves_top10"], indent=2))


if __name__ == "__main__":
    main()
