# ruff: noqa: N803, N806, N816, B905, SIM300  (math-style names in a measurement script)
# mypy: ignore-errors
# (exploratory measurement script with heterogeneous result dicts)
"""Embedding geometry and TurboVec retrieval quality (read-only on the index).

Measures, on models/embeddings/embeddings_matrix.npy (the vectors the index was
built from): sign/norm statistics, random-pair cosine distribution, exact float32
nearest neighbours, the 4-bit TurboVec index's recall against exact search,
the quantisation error, the effect of mean-centring, and how stable retrieved
subject lists are under tiny query perturbations.

Experimental indexes are built in a temporary directory and deleted afterwards;
the repository index is only loaded. Needs datasets/features/manifest.csv for the
source-dataset join. CPU, about 3 minutes.

Run from the repo root:  python -m evaluation.retrieval_geometry_check
Output: evaluation/retrieval_geometry.json
"""

from __future__ import annotations

import io
import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path.cwd()))

from turbovec import TurboQuantIndex  # noqa: E402

from retrieval.vector_store.search import TurboVecSearchEngine  # noqa: E402

SCRATCH = Path(tempfile.mkdtemp(prefix="prism_geometry_"))  # experimental indexes
OUT = Path("evaluation/retrieval_geometry.json")
MATRIX = Path("models/embeddings/embeddings_matrix.npy")
EMB_META = Path("models/embeddings/embeddings_metadata.csv")
IDX_META = Path("retrieval/vector_store/index_metadata.csv")
INDEX = Path("retrieval/vector_store/cough_embeddings.tq")
MANIFEST = Path("datasets/features/manifest.csv")

SEED_PAIRS = 0
SEED_QUERIES = 1
SEED_PERTURB = 2
N_PAIRS = 20_000
N_QUERIES = 200
K = 10
N_PERTURB = 50

R: dict = {
    "config": {
        "seed_pairs": SEED_PAIRS,
        "seed_queries": SEED_QUERIES,
        "seed_perturb": SEED_PERTURB,
        "n_random_pairs": N_PAIRS,
        "n_queries": N_QUERIES,
        "k": K,
        "n_perturb_queries": N_PERTURB,
    }
}


def q(x, ps=(1, 5, 50, 95, 99)):
    x = np.asarray(x, dtype=np.float64)
    d = {
        "mean": float(x.mean()),
        "std": float(x.std()),
        "min": float(x.min()),
        "max": float(x.max()),
    }
    for p in ps:
        d[f"p{p}"] = float(np.percentile(x, p))
    return d


def normalise(x):
    return x / np.linalg.norm(x, axis=1, keepdims=True).clip(1e-12)


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------- load + alignment
t0 = time.time()
mm = np.load(MATRIX, mmap_mode="r")
N, D = mm.shape
X = np.asarray(mm, dtype=np.float32)
log(f"matrix {X.shape}")

emb_meta = pd.read_csv(EMB_META)
idx_meta = pd.read_csv(IDX_META)
manifest = pd.read_csv(MANIFEST)
active = manifest[~manifest["is_silent"]].reset_index(drop=True)

align = {
    "matrix_rows": int(N),
    "dim": int(D),
    "emb_meta_rows": len(emb_meta),
    "idx_meta_rows": len(idx_meta),
    "emb_meta_equals_idx_meta": bool(emb_meta.equals(idx_meta)),
    "embedding_idx_is_arange": bool(
        (emb_meta["embedding_idx"].to_numpy() == np.arange(len(emb_meta))).all()
    ),
    "manifest_nonsilent_rows": len(active),
}
# source dataset via mel_path join (manifest may have drifted since extraction)
mp = manifest.drop_duplicates("mel_path").set_index("mel_path")
ds = emb_meta["mel_path"].map(mp["dataset"])
cough_manifest = emb_meta["mel_path"].map(mp["is_cough"])
align["mel_path_found_in_manifest"] = int(ds.notna().sum())
align["is_cough_consistent_with_manifest"] = float(
    (cough_manifest[ds.notna()].astype(bool) == emb_meta["is_cough"][ds.notna()]).mean()
)
align["positional_match_with_current_nonsilent_manifest"] = (
    bool((active["mel_path"].to_numpy()[:N] == emb_meta["mel_path"].to_numpy()).all())
    if len(active) >= N
    else False
)
index = TurboQuantIndex.load(str(INDEX))
try:
    align["index_len"] = int(len(index))
except TypeError:
    align["index_len"] = None
align["index_dim"] = int(index.dim)
align["index_bit_width"] = int(index.bit_width)
R["alignment"] = align
dataset = ds.fillna("UNKNOWN").to_numpy()
is_cough = emb_meta["is_cough"].astype(bool).to_numpy()
subject = emb_meta["subject_id"].astype(str).to_numpy()
recording = emb_meta["recording_id"].astype(str).to_numpy()
R["dataset_counts"] = pd.Series(dataset).value_counts().to_dict()
R["cough_rate_by_dataset"] = (
    pd.DataFrame({"d": dataset, "c": is_cough}).groupby("d").c.mean().to_dict()
)

# ---------------------------------------------------------------- 1. sign / norms
norms = np.linalg.norm(X, axis=1)
R["1_sign_and_norms"] = {
    "frac_nonnegative": float((X >= 0).mean()),
    "frac_exact_zero": float((X == 0).mean()),
    "frac_negative": float((X < 0).mean()),
    "min_entry": float(X.min()),
    "row_norm": q(norms),
    "rows_with_norm_within_1e-4_of_1": float((np.abs(norms - 1) < 1e-4).mean()),
    "per_dim_mean_of_rows": q(X.mean(0)),
    "dims_never_active": int(((X > 0).sum(0) == 0).sum()),
}
Xn = normalise(X)
del X
mu = Xn.mean(0)
R["1_sign_and_norms"]["norm_of_mean_vector"] = float(np.linalg.norm(mu))
R["1_sign_and_norms"]["cos_rows_to_mean_direction"] = q(Xn @ (mu / np.linalg.norm(mu)))

# exact duplicate rows (can make own-row rank > 1 legitimately)
_, inv, counts = np.unique(
    Xn.view(np.dtype((np.void, Xn.dtype.itemsize * D))),
    return_inverse=True,
    return_counts=True,
)
R["1_sign_and_norms"]["rows_in_exact_duplicate_groups"] = int(
    (counts[inv.ravel()] > 1).sum()
)
log("1 done")

# ---------------------------------------------------------------- 2. random pairs
rng = np.random.default_rng(SEED_PAIRS)
a = rng.integers(0, N, N_PAIRS)
b = rng.integers(0, N, N_PAIRS)
keep = a != b
a, b = a[keep], b[keep]
cos_pairs = np.einsum("ij,ij->i", Xn[a], Xn[b])
R["2_random_pair_cosine_uncentred"] = q(cos_pairs) | {"n": int(len(a))}
chance = {
    "same_subject": float((subject[a] == subject[b]).mean()),
    "same_recording": float((recording[a] == recording[b]).mean()),
    "same_is_cough": float((is_cough[a] == is_cough[b]).mean()),
    "same_dataset": float((dataset[a] == dataset[b]).mean()),
}
R["random_pair_label_agreement_chance"] = chance
log("2 done")

# ---------------------------------------------------------------- 3. exact search
rng = np.random.default_rng(SEED_QUERIES)
qidx = np.sort(rng.choice(N, N_QUERIES, replace=False))


def exact_search(M, queries, k):
    S = M @ M[queries].T  # (N, nq)
    top = np.argpartition(-S, k, axis=0)[: k + 1]
    out_idx, out_sim, own_rank = [], [], []
    for j, qi in enumerate(queries):
        cand = top[:, j]
        cand = cand[np.argsort(-S[cand, j], kind="stable")][:k]
        out_idx.append(cand)
        out_sim.append(S[cand, j])
        own_rank.append(int((S[:, j] > S[qi, j]).sum()) + 1)
    return np.array(out_idx), np.array(out_sim), np.array(own_rank), S


def neighbour_stats(idx, sim, own_rank, queries, S=None, eps_list=()):
    # neighbours excluding the query row itself
    nb = [row[row != qi][: K - 1] for row, qi in zip(idx, queries)]
    nb = np.array(nb)
    qq = queries[:, None]
    res = {
        "own_rank": q(own_rank, ps=(50, 95, 99))
        | {"frac_rank1": float((own_rank == 1).mean())},
        "top1_sim": q(sim[:, 0]),
        "gap_self_minus_best_other": q(
            1.0 - np.array([s[r != qi][0] for s, r, qi in zip(sim, idx, queries)])
        ),
        "top10_sim_spread(top1-top10)": q(sim[:, 0] - sim[:, -1]),
        "nb2_10_same_recording": float((recording[nb] == recording[qq]).mean()),
        "nb2_10_same_subject": float((subject[nb] == subject[qq]).mean()),
        "nb2_10_same_is_cough": float((is_cough[nb] == is_cough[qq]).mean()),
        "nb2_10_same_dataset": float((dataset[nb] == dataset[qq]).mean()),
    }
    cv = dataset[queries] == "COUGHVID"
    res["nb2_10_same_is_cough_coughvid_queries_only"] = float(
        (is_cough[nb[cv]] == is_cough[queries[cv]][:, None]).mean()
    )
    res["nb2_10_neighbour_is_coughvid_given_coughvid_query"] = float(
        (dataset[nb[cv]] == "COUGHVID").mean()
    )
    for name in ("COUGHVID", "Coswara", "ICBHI"):
        m = dataset[queries] == name
        if m.any():
            res[f"nb2_10_same_dataset_{name}_queries(n={int(m.sum())})"] = float(
                (dataset[nb[m]] == name).mean()
            )
    if S is not None:
        for eps in eps_list:
            # number of OTHER rows whose exact sim is within eps of the best-other sim (near-tie set)
            best_other = np.array(
                [s[r != qi][0] for s, r, qi in zip(sim, idx, queries)]
            )
            cnt = (S >= (best_other - eps)[None, :]).sum(0) - 1  # minus self
            res[f"near_tie_set_size_within_{eps:g}_of_best_other"] = q(
                cnt, ps=(5, 50, 95)
            )
    return res, nb


ex_idx, ex_sim, ex_rank, S_unc = exact_search(Xn, qidx, K)
log("3 exact search done")

# ---------------------------------------------------------------- 4. TurboVec (app path)
engine = TurboVecSearchEngine(INDEX, IDX_META)
tv_idx, tv_sim, tv_t = [], [], []
for qi in qidx:
    t = time.perf_counter()
    res = engine.search(Xn[qi], k=K)
    tv_t.append(time.perf_counter() - t)
    tv_idx.append([r.embedding_idx for r in res])
    tv_sim.append([r.similarity_score for r in res])
tv_idx = np.array(tv_idx)
tv_sim = np.array(tv_sim)
exact_of_returned = np.array([S_unc[tv_idx[j], j] for j in range(len(qidx))])
qerr = np.abs(tv_sim - exact_of_returned)
own_pos = np.array(
    [list(r).index(qi) + 1 if qi in r else 0 for r, qi in zip(tv_idx, qidx)]
)


def recall_sets(a_idx, b_idx, k):
    return float(
        np.mean([len(set(x[:k]) & set(y[:k])) / k for x, y in zip(a_idx, b_idx)])
    )


R["4_turbovec_vs_exact"] = {
    "own_segment_recall@1": float((own_pos == 1).mean()),
    "own_segment_recall@5": float(((own_pos >= 1) & (own_pos <= 5)).mean()),
    "own_segment_recall@10": float((own_pos >= 1).mean()),
    "exact_own_segment_recall@1": float((ex_rank == 1).mean()),
    "exact_own_segment_recall@10": float((ex_rank <= 10).mean()),
    "overlap_turbovec_top10_with_exact_top10": recall_sets(tv_idx, ex_idx, 10),
    "overlap_turbovec_top5_with_exact_top5": recall_sets(tv_idx, ex_idx, 5),
    "abs_err_approx_minus_exact_sim": q(qerr.ravel()),
    "signed_err_approx_minus_exact_sim": q((tv_sim - exact_of_returned).ravel()),
    "turbovec_reported_scores_gt_1_frac": float((tv_sim > 1).mean()),
    "turbovec_top1_score": q(tv_sim[:, 0]),
    "exact_sim_of_turbovec_top1": q(exact_of_returned[:, 0]),
    "search_latency_ms": q(np.array(tv_t) * 1000, ps=(50, 95)),
}
log("4 turbovec done")

# near-tie analysis uses the quantisation error scale
eps_p50 = float(np.percentile(qerr, 50))
eps_p95 = float(np.percentile(qerr, 95))
unc_stats, ex_nb = neighbour_stats(
    ex_idx, ex_sim, ex_rank, qidx, S_unc, eps_list=(eps_p50, eps_p95, 0.001, 0.01)
)
R["3_exact_search_uncentred"] = unc_stats
R["3_exact_search_uncentred"][
    "note"
] = "neighbour stats exclude the query row; eps values are quantisation-error p50/p95 plus fixed 0.001/0.01"
tv_stats, _ = neighbour_stats(
    tv_idx, tv_sim, np.where(own_pos == 0, K + 1, own_pos), qidx
)
R["4_turbovec_vs_exact"]["turbovec_label_agreement"] = {
    k: v for k, v in tv_stats.items() if k.startswith("nb2_10")
}
del S_unc

# ---------------------------------------------------------------- 5. mean-centring
Xc = normalise(Xn - mu)
cos_pairs_c = np.einsum("ij,ij->i", Xc[a], Xc[b])
R["5_centred"] = {"random_pair_cosine": q(cos_pairs_c) | {"n": int(len(a))}}
cx_idx, cx_sim, cx_rank, S_c = exact_search(Xc, qidx, K)
c_stats, c_nb = neighbour_stats(
    cx_idx, cx_sim, cx_rank, qidx, S_c, eps_list=(0.001, 0.01)
)
R["5_centred"]["exact_search"] = c_stats
R["5_centred"]["overlap_centred_top10_vs_uncentred_top10_exact"] = recall_sets(
    cx_idx, ex_idx, 10
)

# experimental indexes in the scratchpad: uncentred rebuild (timing) + centred
builds = {}
for name, M in (("uncentred_4bit", Xn), ("centred_4bit", Xc)):
    t = time.perf_counter()
    ix = TurboQuantIndex(dim=D, bit_width=4)
    ix.add(np.ascontiguousarray(M, dtype=np.float32))
    t_add = time.perf_counter() - t
    path = SCRATCH / f"exp_{name}.tq"
    t = time.perf_counter()
    ix.write(str(path))
    t_write = time.perf_counter() - t
    s, i = ix.search(np.ascontiguousarray(M[qidx]), k=K)
    i = np.asarray(i)
    s = np.asarray(s)
    pos = np.array([list(r).index(qi) + 1 if qi in r else 0 for r, qi in zip(i, qidx)])
    ex_ref = cx_idx if name.startswith("centred") else ex_idx
    exact_ret = np.einsum("jkd,jd->jk", M[i], M[qidx])
    st, _ = neighbour_stats(i, s, np.where(pos == 0, K + 1, pos), qidx)
    builds[name] = {
        "add_seconds": t_add,
        "write_seconds": t_write,
        "file_bytes": path.stat().st_size,
        "own_recall@1": float((pos == 1).mean()),
        "own_recall@5": float(((pos >= 1) & (pos <= 5)).mean()),
        "own_recall@10": float((pos >= 1).mean()),
        "overlap_top10_with_exact_top10": recall_sets(i, ex_ref, 10),
        "abs_err_approx_minus_exact": q(np.abs(s - exact_ret).ravel()),
        "label_agreement": {k: v for k, v in st.items() if k.startswith("nb2_10")},
    }
    log(f"build {name}: add {t_add:.1f}s")
    if name == "centred_4bit":
        centred_index = ix
R["5_experimental_indexes"] = builds
log("5 done")

# ---------------------------------------------------------------- 6. T08 claim
rng = np.random.default_rng(SEED_PERTURB)
pq = rng.choice(qidx, N_PERTURB, replace=False)


def subj_list(vec, k=5, eng=engine):
    return [p.subject_id for p in eng.search_by_subject(vec, k=k)]


def exact_subj_list(vec, M, k=5, fetch=50):
    s = M @ (vec / np.linalg.norm(vec))
    top = np.argpartition(-s, fetch)[:fetch]
    top = top[np.argsort(-s[top])]
    out = []
    for t in top:
        if subject[t] not in out:
            out.append(subject[t])
    return out[:k]


def perturb(v, target_cos, r):
    n = r.standard_normal(D).astype(np.float32)
    n -= n.dot(v) * v
    n /= np.linalg.norm(n)
    theta = np.arccos(target_cos)
    return np.cos(theta) * v + np.sin(theta) * n


t08 = {}
for tc in (0.9999, 0.999, 0.99):
    same, jac, jac_exact, real_cos = [], [], [], []
    for qi in pq:
        v = Xn[qi]
        v2 = perturb(v, tc, rng)
        real_cos.append(float(v.dot(v2) / np.linalg.norm(v2)))
        l1, l2 = subj_list(v), subj_list(v2)
        same.append(l1 == l2)
        jac.append(len(set(l1) & set(l2)) / len(set(l1) | set(l2)))
        e1, e2 = exact_subj_list(v, Xn), exact_subj_list(v2, Xn)
        jac_exact.append(len(set(e1) & set(e2)) / len(set(e1) | set(e2)))
    t08[f"perturb_cos_{tc}"] = {
        "turbovec_identical_top5_subject_list_frac": float(np.mean(same)),
        "turbovec_top5_subject_jaccard_mean": float(np.mean(jac)),
        "exact_top5_subject_jaccard_mean": float(np.mean(jac_exact)),
    }
# another segment of the same recording as a natural "same clip, different crop"
pairs = []
rec_groups = pd.Series(np.arange(N)).groupby(recording).apply(list)
for qi in pq:
    others = [o for o in rec_groups[recording[qi]] if o != qi]
    if others:
        pairs.append((qi, others[0]))
same, jac, cosv = [], [], []
for i1, i2 in pairs:
    l1, l2 = subj_list(Xn[i1]), subj_list(Xn[i2])
    same.append(l1 == l2)
    jac.append(len(set(l1) & set(l2)) / len(set(l1) | set(l2)))
    cosv.append(float(Xn[i1] @ Xn[i2]))
t08["same_recording_other_segment"] = {
    "n_pairs": len(pairs),
    "cosine_between_segments": q(cosv, ps=(5, 50, 95)),
    "turbovec_identical_top5_subject_list_frac": float(np.mean(same)) if same else None,
    "turbovec_top5_subject_jaccard_mean": float(np.mean(jac)) if jac else None,
}
# turbovec vs exact subject list for the same query
jac_te = []
for qi in pq:
    l1, e1 = subj_list(Xn[qi]), exact_subj_list(Xn[qi], Xn)
    jac_te.append(len(set(l1) & set(e1)) / len(set(l1) | set(e1)))
t08["turbovec_vs_exact_top5_subject_jaccard_same_query"] = float(np.mean(jac_te))

# the actual T08 fixtures (tone / noise) if the model loads
try:
    import soundfile as sf

    from frontend.inference import audio_to_mel, classify_audio
    from frontend.resources import load_cough_detector

    model, device = load_cough_detector()
    times = np.arange(80000, dtype=np.float32) / 16000
    waves = {
        "tone": 0.3 * np.sin(2 * np.pi * 180 * times),
        "noise": np.random.default_rng(42)
        .normal(0, 0.15, times.shape)
        .astype(np.float32),
    }
    embs = {}
    for name, w in waves.items():
        buf = io.BytesIO()
        sf.write(buf, w, 16000, format="WAV")
        mel, decoded, sr = audio_to_mel(buf.getvalue())
        pred = classify_audio(mel, model, device, waveform=decoded, sr=sr)
        embs[name] = np.asarray(pred["backbone_embedding"], dtype=np.float32)
    fx = {"cosine_tone_vs_noise": float(embs["tone"] @ embs["noise"])}
    for name, e in embs.items():
        s = Xn @ e
        srt = np.sort(s)[::-1]
        fx[name] = {
            "frac_nonnegative": float((e >= 0).mean()),
            "exact_top1_sim": float(srt[0]),
            "exact_top5_sims": [float(x) for x in srt[:5]],
            "rows_within_0.001_of_top1": int((s >= srt[0] - 0.001).sum()),
            "rows_within_p95_quant_err_of_top1": int((s >= srt[0] - eps_p95).sum()),
            "rows_within_0.01_of_top1": int((s >= srt[0] - 0.01).sum()),
            "turbovec_top5_subjects": subj_list(e),
            "exact_top5_subjects": exact_subj_list(e, Xn),
        }
        r2 = np.random.default_rng(7)
        fx[name]["turbovec_top5_identical_under_cos0.9999_perturb"] = subj_list(
            e
        ) == subj_list(perturb(e, 0.9999, r2))
        fx[name]["sim_to_dataset_mean_direction"] = float(e @ (mu / np.linalg.norm(mu)))
    t08["t08_fixtures"] = fx
except Exception as exc:  # pragma: no cover
    t08["t08_fixtures"] = {"error": repr(exc)}
R["6_t08_claim"] = t08

# ---------------------------------------------------------------- 7. structure + mitigations
sec7 = {}
hist, edges = np.histogram(cos_pairs, bins=10, range=(0, 1))
sec7["random_pair_cosine_hist_uncentred"] = {
    f"{edges[i]:.1f}-{edges[i+1]:.1f}": int(h) for i, h in enumerate(hist)
}
# 2-means (spherical) on the normalised vectors to characterise the bimodality
r7 = np.random.default_rng(3)
cent = Xn[r7.choice(N, 2, replace=False)].copy()
for _ in range(25):
    lab = np.argmax(Xn @ cent.T, axis=1)
    cent = normalise(np.stack([Xn[lab == c].mean(0) for c in range(2)]))
clusters = {}
for c in range(2):
    m = lab == c
    clusters[f"cluster_{c}"] = {
        "size": int(m.sum()),
        "is_cough_rate": float(is_cough[m].mean()),
        "dataset_share": pd.Series(dataset[m])
        .value_counts(normalize=True)
        .round(4)
        .to_dict(),
        "frac_zero_entries": float((Xn[m] == 0).mean()),
    }
clusters["cosine_between_centroids"] = float(cent[0] @ cent[1])
clusters["frac_random_pairs_same_cluster"] = float((lab[a] == lab[b]).mean())
clusters["mean_cos_random_pairs_same_cluster"] = float(
    cos_pairs[lab[a] == lab[b]].mean()
)
clusters["mean_cos_random_pairs_diff_cluster"] = float(
    cos_pairs[lab[a] != lab[b]].mean()
)
sec7["spherical_2means_seed3"] = clusters
# local density: rows with cos >= t to each query (uncentred)
S = Xn @ Xn[qidx].T
for t in (0.999, 0.995, 0.99):
    sec7[f"rows_with_cos_ge_{t}_per_query"] = q((S >= t).sum(0) - 1, ps=(5, 50, 95))
# exact brute-force latency (in-RAM float32 and via mmap)
lat = []
for qi in qidx[:50]:
    t = time.perf_counter()
    s_ = Xn @ Xn[qi]
    top = np.argpartition(-s_, 50)[:50]
    top = top[np.argsort(-s_[top])]
    lat.append(time.perf_counter() - t)
sec7["exact_bruteforce_latency_ms_in_ram"] = q(np.array(lat) * 1000, ps=(50, 95))
# TurboVec over-fetch + exact float32 rerank
for fetch in (50, 100, 200):
    pos1, ov = [], []
    for j, qi in enumerate(qidx):
        res = engine.search(Xn[qi], k=fetch)
        cand = np.array([r_.embedding_idx for r_ in res])
        sims = Xn[cand] @ Xn[qi]
        order = cand[np.argsort(-sims, kind="stable")]
        pos1.append(order[0] == qi or abs(float(Xn[order[0]] @ Xn[qi]) - 1) < 1e-6)
        ov.append(len(set(order[:10]) & set(ex_idx[j])) / 10)
    sec7[f"turbovec_fetch{fetch}_exact_rerank"] = {
        "own_or_exact_duplicate_at_rank1": float(np.mean(pos1)),
        "overlap_top10_with_exact_top10": float(np.mean(ov)),
    }
# can TurboQuantIndex do higher bit widths?
for bw in (8,):
    try:
        ix = TurboQuantIndex(dim=D, bit_width=bw)
        sec7[f"bit_width_{bw}_supported"] = True
    except Exception as exc:
        sec7[f"bit_width_{bw}_supported"] = repr(exc)
R["7_structure_and_mitigations"] = sec7
log("7 done")

R["runtime_seconds"] = time.time() - t0
OUT.write_text(
    json.dumps(
        R, indent=2, default=lambda v: v.item() if hasattr(v, "item") else str(v)
    )
    + "\n"
)
log(f"wrote {OUT}")

import shutil  # noqa: E402

shutil.rmtree(SCRATCH, ignore_errors=True)
