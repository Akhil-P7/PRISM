# PRISM viva review

## Status

All work is on the branch `fix/viva-review`. No `.pt` checkpoint was changed,
and the untracked `diagrams/` folder was left alone. T01–T13 were first done by
one coding agent; a second agent then reviewed them and added the follow-ups
marked "Review follow-up" below.

**What the per-commit "health check" proved.** `/_stcore/health` only shows the
Streamlit server process started. Streamlit does not run the page script until a
browser connects, so that check could not catch an import error or a crash in
`frontend/app.py`. From the review onward, `scripts/check_app_start.py` also runs
both pages with Streamlit's `AppTest` in a fresh interpreter with the project root
removed from `sys.path`, and records the result in `evaluation/boot_checks.json`
(`apptest_passed`).

## Baseline

Date: 2026-12-13 (Asia/Calcutta). Commands ran through Git Bash. Python checks used `.venv/Scripts/python`, Python 3.11.15 (system Python 3.14 lacks fastapi and pytest and is outside the project's declared Python range).

### git status

```text
On branch main
Your branch is up to date with 'origin/main'.

Untracked files:
  (use "git add <file>..." to include in what will be committed)

        diagrams/

nothing added to commit but untracked files present (use "git add" to track)
```

### git lfs ls-files

```text
4a2bd7ed80 - frontend/assets/hero.png
d7aed1a513 * models/checkpoints/cough_detector_best.pt
79fba4c9bc * models/checkpoints/cough_detector_finetuned.pt
749eb4e806 * models/checkpoints/disease_classifier_v1.pt
26f655b053 * models/checkpoints/temporal_transformer_best.pt
b9ff96aef1 * models/embeddings/embeddings_metadata.csv
```

### python -c "import backend.main"

Succeeded with no output in the project environment, unlike the expected missing-module failure.

### python -m pytest -q

```text
============================= test session starts =============================
platform win32 -- Python 3.11.15, pytest-8.4.2, pluggy-1.6.0
rootdir: C:\Users\Dell\Desktop\PRISM
configfile: pyproject.toml
testpaths: tests
plugins: anyio-4.13.0, asyncio-0.24.0, cov-6.3.0
asyncio: mode=Mode.STRICT, default_loop_scope=None
collected 29 items

tests\test_cough_dataset.py .......                                      [ 24%]
tests\test_cough_model.py ......                                         [ 44%]
tests\test_retrieval.py ..........                                       [ 79%]
tests\unit\test_project_setup.py ......                                  [100%]

============================= 29 passed in 23.64s =============================
```

### git check-ignore -v retrieval/vector_store/search.py

```text
.gitignore:87:vector_store/ retrieval/vector_store/search.py
```

### ls retrieval/vector_store

The directory listing (`ls -l`) contained:

```text
__init__.py
__pycache__/
cough_embeddings.tq
index_builder.py
index_metadata.csv
search.py
```

The index is 34,104,414 bytes and metadata CSV is 18,841,714 bytes. `git ls-files retrieval/vector_store` returned no output. T07 will require the requested CSV LFS rule.

All new measurements are saved in `evaluation/viva_review_baseline.json`. No model-performance metrics were measured. Baseline tests do not verify the proposed fixes. Final verification has not run.

## Evidence files

`evaluation/T05_tests.txt` ... `T13_tests.txt` are the pytest outputs the first
agent captured at each task's commit (colour codes stripped). They show the
tests passing at that point, not today's state; the final run is under Final
verification. `T08_live_retrieval.txt` is the log of the first live-retrieval run,
which queried with the wrong checkpoint; it is superseded by
`retrieval_verification.json` (T08 follow-up).

## Task log

### T01: Docker SDK Space

The root Dockerfile launched the backend instead of the Streamlit app. Preserved
it as Dockerfile.local and updated Compose to use that file. The root image now
uses Python 3.11, an unprivileged user and port 7860. README declares Docker SDK.
The slim requirements file is supplied by T02. Verification: static Docker/README
checks and a Streamlit server health check after the task commit
(evaluation/boot_checks.json).

Review follow-up: there was no `.dockerignore`, so `COPY . .` would put `.venv/`,
training data, notebooks and docs into a locally built image. Added one that
excludes the virtualenv, training data, the 268 MB embedding matrix (the app reads
the compressed index instead), notebooks, docs and tests. The boot check now also executes both pages
(see Status). Docker was not run on this laptop, so the image itself is unverified.

### T02: Slim CPU runtime

The full development freeze pulled notebook, database and training packages into
the Space. Added requirements-space.txt with the requested CPU torch/torchvision,
Streamlit, Starlette and Uvicorn pins plus imports needed by inference and tests.
Verification: the first check (evaluation/runtime_dependencies.txt) was a
Windows dry-run against the already-installed venv, which says little about the
Space. Review follow-up: `pip install --dry-run --ignore-installed` for Linux
x86_64 / CPython 3.11 wheels resolves all 86 packages with every pin honoured
(evaluation/space_dependency_resolution.json). This is resolution only; nothing was
installed or imported on Linux. Unpinned sub-dependencies may still differ from
the versions tested locally.

Commit-hook note: the mypy hook runs `mypy .`, which also checks the untracked
`diagrams/` folder, and 6 type errors already existed on `main` (ingestion base
adapter, old disease evaluator). The hook was therefore skipped for every commit
from T02 onward; formatting and lint hooks stayed on. While it was skipped, later
commits added 9 new type errors (tests and evaluation/verify_retrieval.py). The
review fixed those 9; T18 narrows the hook scope.

### T03: Frontend import path

Direct Streamlit execution could not find the frontend package. frontend/app.py
now inserts its resolved project root before importing frontend.styles.
Verification: import ordering inspection. The original health check could not
prove this fix: the local venv adds the repo root to `sys.path` through an
editable-install `.pth` file, so the bug cannot happen locally. Review follow-up:
the boot check now strips the repo root from `sys.path` before running the pages.
A copy of app.py without the insert fails that check with
`No module named 'frontend'`; the real app.py passes.

### T04: Track nested vector-store source

The broad vector_store/ ignore hid the retrieval package and its artifacts from
Git. Anchored the rule to /vector_store/ so only the root runtime directory is
ignored. Verification: git check-ignore returns no match for search.py; startup
health check passes. The newly visible package and artifacts are committed in T07.

### T05: Match disease training embeddings

The app passed fc_embed projection features to a head trained on normalized GAP
features. Extracted UI-independent audio inference into frontend/inference.py;
the selected segment now supplies F.normalize(model.encode(x)) to the disease
head and exposes backbone_embedding for retrieval. fc_embed is unused here.
Verification: test_app_inference captures the actual head input and compares it
to normalized encode() at atol=1e-6; post-commit app health is checked.

Review follow-up: that test used the single-spectrogram path, which the app never
takes (the app always passes the waveform, so it scores every 3 s segment and
keeps the most cough-like one). A new test feeds a multi-segment waveform and
checks that the vector equals normalized `encode()` of the highest-probability
segment, and that another segment would have given a different vector.
The disease head is now consistent with its training. Retrieval is not yet: the
TurboVec index was built from `cough_detector_best.pt`, while the app encoded
queries with `cough_detector_finetuned.pt`; fixed in the T08 follow-up.

### T06: Traceable metrics and real status

Removed fabricated counters and AUC. The home page reads segment metadata and
clean_test AUC from repository files and counts the actual adapters/classes.
Shared cached resources report successful model loads or an explicit error;
missing checkpoints cannot silently produce predictions from random weights.
TurboVec says Not loaded until an index is loaded. LFS-pointer hero images are
handled without trying to decode them. Files: frontend/resources.py, app.py,
styles.py, pages/insights.py and retrieval/ratm_pipeline.py.
Verification: forbidden-number search, resource status/metric JSON snapshot,
and post-commit app startup. Browser/AppTest checks follow in T17.

Review follow-up: the AUC tile said only "Clean test AUC" on a page that also
advertises a 9-class disease model, so it could be read as disease accuracy. It is
now labelled "Cough detector AUC (clean test)", and the caption says there is no
held-out disease metric yet. If the index failed to load, the error was stored
but never shown, and every report retried the load. The badge now shows
"Not loaded: <reason>" and retrieval is switched off after one failure
(tests/unit/test_resources.py). Removed stale, gitignored `frontend/__pycache__`
bytecode from June that still contained the old placeholder strings, so the
spec's grep now exits with no match.

### T07: Commit retrieval code and artifacts

The package existed only in this laptop's ignored working tree. Added its existing
Python source and initializer, the TurboVec index, and metadata CSV to Git. The
CSV is LFS-tracked alongside the existing .tq rule. The source was not rewritten,
but the pre-commit formatters (black/isort/ruff --fix) changed search.py and
index_builder.py before the commit, and the pre-edit originals were not kept, so
those exact formatting edits are not recorded.
Verification: backend import, retrieval tests, git lfs ls-files, and app health.

### T08: Real retrieval with evidence provenance

Uploaded/microphone audio calls generate_insight with normalized GAP features;
only Demo Mode calls generate_demo_insight. Cached startup detects/loads the index.
ClinicalInsight, API responses, memory/templates and report UI distinguish
TurboVec matches, illustrative examples and no evidence. Real subject IDs and
raw similarity scores are shown; empty successful searches stay real searches.
Removed the unsupported cough-ratio trajectory boost. Failures explicitly use
illustrative evidence. Verification: pipeline provenance tests and live indexed
queries (JSON under evaluation/), plus post-commit health.

Review follow-up (two problems the first pass missed):

1. *Query and index came from different models.* The index was built from
   `encode()` features of `cough_detector_best.pt` (the embedding notebook and
   `extract_embeddings.py` both use it), but the app encoded queries with
   `cough_detector_finetuned.pt`. The task description assumed the fine-tuned
   checkpoint, which is wrong. Evidence (evaluation/index_provenance.json, 32
   random indexed segments, seed 0): re-encoding with best.pt reproduces the
   stored vectors (mean cosine 1.0000); finetuned.pt gives 0.949 (min 0.861).
   Queried with finetuned vectors, a segment found itself in its top 10 only
   3/32 times even with exact search. Fix (student's choice): the app now loads
   best.pt as a retrieval-only encoder. `classify_audio` returns
   `retrieval_embedding` (best.pt) for TurboVec and `backbone_embedding`
   (finetuned) for the disease head, both from the same selected segment. With
   best.pt queries the same segments find themselves 31/32 times with exact
   search and 18/32 with TurboVec. A badge shows whether this encoder loaded.
   Cost: a second ResNet-18 in memory, and best.pt must stay in the Space.
2. *The 4-bit index is lossy on this data.* evaluation/retrieval_geometry.json
   (200 stored rows, seed 1): TurboVec ranks the row itself first 52% of the
   time (top 10: 63.5%) versus 99% for exact float32 search, and only 37.5% of
   its top 10 overlap the exact top 10. The embeddings are non-negative and
   locally very dense (median 512 other rows within cosine 0.99 of a query), and
   the quantisation error (median 0.0019) is about the size of the gap between
   neighbours. Scores can exceed 1.0 (25% of returned scores). The student chose
   to keep TurboVec and state this: scores are now capped at 1.0, labelled
   "Approximate similarity", and the report caption quotes the measured recall.
   Mean-centring (subtract the dataset mean before indexing) raised recall@1
   from 52% to 65% and top-10 overlap from 37.5% to 47.3% at the same file size
   (retrieval_geometry.json). It was not adopted because it needs an index rebuild
   and query-side centring, and the student chose to keep the current index and
   state the caveat.

Second review: the FastAPI `/insights/generate` endpoint still took one
`patient_embedding` and sent it to both TurboVec and the disease head. It now takes
`retrieval_embedding` (best.pt) and `backbone_embedding` (finetuned) separately.
The page's report assembly moved to `frontend/report.py`, so
tests/unit/test_report_wiring.py can check that each consumer gets the right
vector, for both the page and the API. Before this, swapping the two would have
passed every test, since both are 512-D unit vectors. The index, metadata,
retrieval config, Transformer and disease checkpoint paths were relative to the
working directory, so starting the app from another folder silently disabled
retrieval. They now resolve from the code's location, and the AppTest boot
check (which runs in a temporary folder) now really loads the index.

Also: the module docstrings still described trajectory boosting; they now say
ranking is by similarity only. tests/unit/test_retrieval_engine.py checks the
threshold filter, that order is unaffected by trajectory, and the 1.0 cap.
evaluation/verify_retrieval.py now runs the app path with the best.pt encoder on
two synthetic inputs and the first two COUGHVID recordings (sorted, not picked).
All four return TurboVec cases. The first recording's top match (similarity
0.9999) is the subject of index row 0, which is very likely the same recording;
this can't be confirmed without the ingestion database. "Different inputs give
different lists" is a weak check given the near-ties, and is described as such.

### T09: Separate simulated trajectories from audio

The chosen trajectory previously looked like a confident conclusion about the
clip. UI and JSON now label the generated 30-day context and synthetic-only
Transformer training. Patient IDs seed histories through SHA-256, so different
patients vary while repeat runs are reproducible. Audio no longer selects the
suggested trajectory. Disease/retrieval output is separated from context
confidence, severity and narrative. The hard-coded fallback normalization
statistics were removed; they duplicated values computed from the tracked
synthetic training CSV, which now supplies them.
Verification: repeatability/different-patient and provenance tests; app health.

Review follow-up: the separation was incomplete. The retrieval observation
(an audio-derived result) still appeared in the simulated "Context summary" and
"Context observations", and could raise "Context severity". In simulated mode it
is now left out of all three and shown under "From your audio: acoustic retrieval
evidence". The CSV path was relative to the working directory, so the
Transformer failed if the app was started from another folder; it is now resolved
from the module's location. The demo-mode test now asserts the separation.

### T10: Decode accepted audio formats robustly

Soundfile alone cannot handle every browser recording. Added the requested
librosa BytesIO fallback and an ffmpeg pipe fallback for formats librosa cannot
decode from a buffer. Empty/nonfinite audio is rejected clearly. Playback uses
the upload's MIME type. Files: frontend/inference.py, pages/insights.py and audio
unit tests. Verification: generated WAV and OGG both classify successfully;
forced soundfile failure exercises the fallback. Full report checks follow in T17.

Review follow-up: the librosa in-memory fallback uses the same libsndfile as
soundfile, so in practice only the ffmpeg fallback adds formats, and it had no
test. It also read from a pipe, which cannot decode MP4/M4A (those need seeking),
and when ffmpeg produced no samples the user saw an unrelated "nonempty samples"
message. ffmpeg now reads a temporary file (deleted afterwards) and its own error
is passed on. New tests encode WebM/Opus and M4A/AAC with ffmpeg, confirm
soundfile alone cannot read them, and check that a 16 kHz mono waveform comes out.
They also cover a missing ffmpeg and bytes that are not audio.
Second review: the uploader did not accept `.m4a`, so the M4A fix could not be
reached from the app. It now accepts M4A, and the label lists WEBM and M4A.

### T11: One imbalance correction at a time (code fixed, retrain pending)

The original training used a balanced sampler *and* a loss weight of
n_neg/n_pos (over all 131,155 indexed segments: 46,392 / 84,763 = 0.547; the
training split's value is close to this). Because coughs are the majority, that
weight down-weights coughs again on top of already balanced batches. This is
consistent with high precision and low recall (finetune_eval.json clean_test:
0.9325 / 0.6544), though only a retrain can confirm it is the cause. Added a logged policy shared by base and fine-tuning loaders/trainers:
`sampler` (default) uses loss weight 1.0; `pos_weight` uses the weight without
resampling; `both` applies both. Review follow-up: the first version made `both`
a silent alias of `sampler`, so the option did nothing. On the student's
decision, `both` now really reproduces the original double correction, with a
warning, so the old setup can be rerun as an ablation against `sampler`.
Files: configs/training.yaml, cough dataset/train/CLI files, shared/training_policy.py.
Verification: policy and mismatched-loader tests, without training. Run cells 1/2
in notebooks/RETRAIN_NOTES.md on Colab; existing checkpoints remain unchanged.

### T12: Select checkpoints using the primary metric (code fixed, retrain pending)

Training selected lower validation loss even when AUC worsened. Base and
fine-tuning trainers now share a val_auc/max default monitor (or val_loss/min),
use it for both selection and early stopping, and save its value in checkpoint
metadata. Nonfinite monitored values cannot become best. Verification: opposing
AUC/loss and nonfinite-value unit tests; no training performed. Colab cells 2/3
in RETRAIN_NOTES.md generate newly selected checkpoints in a separate directory.

Review follow-up: those tests only covered the helper class, so a trainer could
have gone back to selecting on loss without any test failing. A new test runs the
real `Trainer` and `FineTuneTrainer` with training stubbed and validation scores
scripted so that AUC and loss disagree. It checks the saved epoch, the monitor
name and value in the checkpoint metadata, and that training stops after
`patience` epochs without improvement. A deliberate break (base trainer
hard-coded to `val_loss`) makes the test fail, so it really checks the wiring.

### T13: Actually augment the mic test split

FineTuneDataset only augmented training, so the old mic_test numbers were clean
test measurements and are invalid as microphone-robustness evidence. Added
augment_splits (default train) and deterministic per-index evaluation seeds;
SpecAugment remains training-only. No global random state is changed for test
samples. Added evaluation/mic_robustness_eval.py to write fresh results separately.
Verification: tiny real NPY fixtures differ between clean/augmented test datasets,
repeat exactly, retain labels, and never use test-time SpecAugment. Old JSON is
untouched. Run Colab cell 4 for replacement metrics; evaluation pending.

Review follow-up:
- **Not only mic_test is invalid.** `original_on_mic` (AUC 0.8732) in
  finetune_eval.json came from the same unaugmented loader. So the notebook's
  "original vs fine-tuned on mic audio, Improvement" was clean versus clean.
  Treat all three as invalid. The eval script now also evaluates the base
  checkpoint on the same loaders, so that comparison can be redone properly.
- **The notebook still reproduced the bug.** The notebook that produced those
  numbers called the loader without `augment_splits`, and would have overwritten
  finetune_eval.json again with the same mistake. Its eval cell now requests the
  augmented test split, writes to evaluation/finetune_eval_rerun.json instead,
  and a markdown cell explains the correction. The final copy/download cells now
  export that new file rather than the old one.
- **The mic simulation itself is flawed (documented, not fixed, by the student's
  decision).** Mel values are in dB (-80..0), so the "bandpass" step, which
  multiplies by 0.1-1.0, makes the edge bands louder instead of quieter. The
  "gain" step adds a constant that the per-sample z-score then removes. From the
  step probabilities in the code, about 6.3% of mic-test samples (0.3×0.6×0.5×0.7)
  get no effective change. These flaws are commented in FastMicAugment and stated
  in the eval output's `limitation` field. Fixing them would change training
  augmentation, which would need a retrain.

### T14: Disease classifier has no held-out evaluation

**What was wrong.** The notebook `notebooks/PRISM_Disease_Classification.ipynb` trained the disease head on every labelled segment and kept no test set. So `models/checkpoints/disease_classifier_v1.pt` has never been tested on people it did not see in training. The old `scripts/evaluate_disease_classifier.py` drew 200 segments per class from that same data, so it measured training accuracy. The old `scripts/train_disease_classifier.py` trained on random numbers (`MockEmbeddingDataset`).

**Why it mattered.** No disease metric from this project could be presented as evidence that the model works on new people.

**What changed.**
- `scripts/train_disease_classifier.py` is now the real training script. It follows the notebook's method: the 9 `DISEASE_CLASSES`, features from `F.normalize(encode())` of `cough_detector_finetuned.pt`, ICBHI as domain 0, `UnifiedUniversalClassifier`, Adam with lr 1e-3, batch 64, 25 epochs, the same gradient-reversal alpha schedule, balanced class weights, and the final epoch kept. Some implementation details differ, but the method does not:
  - features are computed once instead of in every batch (the CNN is frozen in eval mode, so the vectors are the same);
  - shuffling is seeded;
  - alpha uses `math.exp` instead of `torch.exp`;
  - a final batch of exactly one sample would be dropped, because BatchNorm cannot train on one sample. This does not happen with the committed split.
- The one real change is the data. The head is trained on **train subjects only**.
- **How the split is made.** The current `datasets/features/manifest.csv` was rewritten after the CNN was trained. It now marks every row as non-silent, which adds 315 Coswara rows that the TurboVec index does not contain. Splitting that file as it stands would put people in different splits from the ones the CNN used. So the script uses the same reconstruction as T15 (`reconstruct_training_manifest` in `evaluation/per_dataset_eval.py`):
  - any manifest row that is not in `retrieval/vector_store/index_metadata.csv` is treated as silent;
  - `split_by_subject(seed=42)` then runs on the whole reconstructed manifest;
  - the result is filtered to the disease labels.
  The reconstructed split has 19,733 test segments from 5,364 subjects. That matches T15's test split exactly (both files). T15 found that this split reproduces every metric in `models/checkpoints/finetune_eval.json` → `clean_test` exactly (`evaluation/per_dataset_eval.json`, abs_diff 0.0 on all six metrics). This is strong evidence, but not proof, that every disease test subject was also a test subject when the fine-tuned CNN was trained. The base CNN used the same function and seed, but no saved number confirms its split on its own. The reconstruction leaves out 278 disease segments (272 Healthy, 6 COVID-19) and 14 Healthy subjects who appear only in those rows (`evaluation/disease_split.json`).
- An earlier version of this fix split the current manifest without the reconstruction. Many of its test subjects were in the CNN's training split, so it was replaced.
- The split is saved in `evaluation/disease_split.json`: subject IDs, subject and segment counts per class for each split, the reconstruction summary, and a SHA-256 fingerprint. The new checkpoint stores that fingerprint and the backbone's SHA-256 in its metadata. Training stops if the split recomputed from the manifest and index metadata does not match the file.
- `scripts/evaluate_disease_classifier.py` recomputes the test rows in exactly the same way and checks them against the fingerprint and the per-class counts. It reports per-class precision, recall, F1 and support, plus the 9×9 confusion matrix. It **refuses** any checkpoint without matching split metadata, so it refuses `disease_classifier_v1.pt` (a plain state_dict).
- The mock script moved to `scripts/examples/domain_adversarial_mock_demo.py`, with a docstring saying it is a demo on random data.

**Limitation you must state.** The test split (`evaluation/disease_split.json`) has:
- **No test subjects** for Asthma, Pneumonia or LRTI. In the whole dataset Asthma has 1 subject, LRTI 2 and Pneumonia 6.
- **Very few test subjects** for URTI (1 subject, 112 segments), Bronchiolitis (1 subject, 8 segments), Bronchiectasis (3 subjects, 128 segments) and COPD (5 subjects, 427 segments). Scores for these classes are anecdotal.
- **Mostly Healthy segments:** 9,206 of the 10,571 test segments.

So report per-class recall and macro F1 over the classes that have test data, not overall accuracy. The evaluator lists the zero-support classes with support 0 and null recall and F1.

**How verified.**
- 12 unit tests in `tests/unit/test_disease_scripts.py` use a tiny fake manifest with a fake index that leaves out some rows. They check that:
  - rows missing from the index are excluded, and the split follows `split_by_subject` on the reconstructed manifest;
  - the splits share no subjects;
  - editing the split file is detected;
  - a different manifest or a different index file is rejected;
  - an LFS pointer instead of the CSV is rejected;
  - `main()` trains only on train-split rows (run with a fake encoder);
  - a plain state_dict, a different split and a different backbone are all refused;
  - checkpoints are never overwritten;
  - per-class metrics and the confusion matrix are produced.
- Deliberately breaking the train-only selection, or the fingerprint check, makes the tests fail.
- On the real data, the split file shows 0 subjects shared between any two splits. All 2,660 disease test subjects are in the reconstructed CNN test split.
- Running the evaluator on `disease_classifier_v1.pt` stops with `CheckpointProvenanceError` and writes nothing.
- No training was run on the laptop.

**Status: fixed, retrain pending.** Run the Colab cell "T14" in `notebooks/RETRAIN_NOTES.md`. Do not report any disease metric until `evaluation/disease_classifier_eval.json` exists.

### T15: Measure shortcut learning per source dataset

**What was wrong.** In this data the source dataset decides the label. Every ICBHI (stethoscope) segment is labelled non-cough, every Coswara segment is labelled cough, and COUGHVID labels come from COUGHVID's own `cough_detected > 0.5` score. So the clean-test AUC of 0.8801 (models/checkpoints/finetune_eval.json, clean_test) could be partly earned by recognising which dataset a clip came from rather than by detecting coughs. This had never been measured.

**What changed.** There is a new script, `evaluation/per_dataset_eval.py`. It loads `cough_detector_finetuned.pt` and rebuilds the test split by calling the same `create_finetune_loaders()` / `split_by_subject()` code that training used (seed 42, silent rows dropped, 70/15/15 split by subject). It runs on clean test data only: no mic augmentation, no SpecAugment, the same per-sample z-score, batch size 128, num_workers=0. For each source dataset, and for all data together, it reports the segment count, label shares, accuracy, precision, recall, specificity, F1 and AUC. When a metric cannot be computed, the script sets it to null and writes the reason next to it. As a control, it also scores a "dataset-name-only" baseline: each test segment gets its dataset's cough share from the train split.

The script writes two files:
- `evaluation/per_dataset_eval.json` holds all the numbers below.
- `evaluation/per_dataset_predictions.csv` holds one row per test segment (mel_path, subject_id, dataset, label, logit, prob; 19,733 rows). Every metric can be recomputed from this file without running inference again.

**A problem we found with the split.** `datasets/features/manifest.csv` was rewritten on 2026-06-25, two days after the checkpoint was saved (2026-06-23). The rewrite marked every row as non-silent. That brought back 315 Coswara rows that are not in the TurboVec index, which was built on 2026-06-19 (per_dataset_eval.json, split.reconstruction.rows_remarked_silent). Most of these rows are near-silent. Their median mel standard deviation is 2.09 dB, against 19.36 dB for the 6,288 indexed Coswara rows. Not all of them are silent, though: the largest value among the 315 is 19.82 dB (split.reconstruction.mel_std_db).

These rows bring in 15 subjects who appear nowhere else in the data (split.reconstruction.subjects_only_in_remarked_rows), and that reshuffles the whole subject split. Suppose you split the current manifest as it is now. The real test set has 5,364 subjects, and only 1,713 of them would land in the new test set. Also, 6,808 of the new test set's 20,163 segments would come from subjects the model trained on, which is data leakage (split.drift_vs_current_manifest).

The script therefore treats rows missing from the index as silent before it calls the split code. With that change, the overall result matches finetune_eval.json clean_test on all six metrics (loss 0.48118, accuracy 0.7461, AUC 0.8801, F1 0.7691, precision 0.9325, recall 0.6544), with an absolute difference of 0.0 on each (consistency_with_finetune_eval.abs_diff). This is strong evidence that it is the same test split. It cannot be proved, because the manifest inside the Colab zip is not available.

**Results** (full test split of 19,733 segments, so no sampling was needed; 643.5 s on a laptop CPU, see runtime.total_seconds; all numbers from per_dataset_eval.json):
- **COUGHVID** (17,571 segments, 66.77% cough): AUC 0.8491, accuracy 0.723, precision 0.9252, recall 0.6366. COUGHVID is the only source with both classes, so it is the only test of cough detection within a single source.
- **Coswara** (1,020 segments, all cough): accuracy 0.8588. Because every segment is a cough, accuracy here is just recall, and AUC is undefined.
- **ICBHI** (1,142 segments, all non-cough): accuracy 1.0. Because every segment is non-cough, accuracy here is just specificity, and AUC is undefined. Getting every stethoscope clip right may come from recognising the recording source rather than from detecting coughs.
- **Overall:** AUC 0.8801, against 0.8491 within COUGHVID alone. Adding the single-label datasets raises the headline number. The dataset-name-only baseline reaches AUC 0.6152 (dataset_prior_baseline.auc), so dataset identity alone does not explain the model's score. That does not show the model ignores source cues.

**How verified.**
- The overall metrics match finetune_eval.json clean_test with zero difference (see above).
- The script was run again for this revision. The per-dataset numbers, the baseline and the consistency check came out exactly the same as in the first version of the JSON.
- 14 unit tests in `tests/unit/test_per_dataset_eval.py` cover:
  - the metric function on a small hand-made prediction table: accuracy, precision, recall, specificity, F1, AUC, label shares and the predicted-cough share; mixed-class, all-negative and all-positive datasets; nulls with reasons; and a probability of exactly 0.5 counting as cough
  - the stratified sampler
  - the dataset-only baseline, including a test dataset that never appears in train (scored 0.5)
  - the manifest reconstruction, including the count of subjects found only in the re-flagged rows
  - the mel std comparison
  - the split-drift leakage count
  - the interpretation text
- One more test recomputes every per-dataset metric from `per_dataset_predictions.csv` and checks that it equals the JSON.
- black, isort, ruff and mypy pass.

**Status:** fixed. The measurement is done; no retraining was involved.

### T16: Checkpoint loading used unsafe pickle

**What was wrong.** `load_checkpoint` in `models/shared/checkpoint.py` called `torch.load(..., weights_only=False)`. That runs full Python unpickling, so a tampered `.pt` file could run code as soon as it was loaded. Three of the models the app loads go through this function: the fine-tuned cough detector, the retrieval encoder (`cough_detector_best.pt`) and the Temporal Transformer. The disease head does not use this function. `frontend/resources.py` (`load_disease_classifier`) already loaded it with `torch.load(..., weights_only=True)`.

**Why it mattered.** None of the real checkpoints needs the unsafe mode. Their contents are tensors, ints, floats, strings and dicts.

**What changed.**
- `models/shared/checkpoint.py`: a new helper, `torch_load_checkpoint`, tries `weights_only=True` first. If torch raises `pickle.UnpicklingError`, the helper logs a warning that names the file and the reason (for example `numpy.core.multiarray.scalar`), then loads the file again with `weights_only=False`. Torch raises that error when safe mode rejects an object, and also for some damaged files in the old non-zip format, so those files reach the fallback too. Other errors, such as a damaged zip archive, are raised unchanged. A missing file is caught earlier by `load_checkpoint`'s own existence check. `load_checkpoint` now uses this helper and takes a new keyword-only argument, `allow_unsafe_fallback`. It defaults to True, as the task asked. Its other arguments and its return value have not changed.
- **Security limit.** A malicious file always contains an object that safe mode rejects. With the default `allow_unsafe_fallback=True`, such a file is still unpickled in full after the warning, and its code runs. A test shows this on purpose (`test_default_fallback_still_runs_pickled_code`). So the change reduces the risk and makes it visible in the log. It does not remove it. With `allow_unsafe_fallback=False` the file is refused and no pickled code runs (`test_strict_mode_does_not_run_pickled_code`).
- `scripts/export_inference_weights.py` (new): writes `<name>_inference.pt`. That file holds only `model_state_dict` plus small metadata: epoch, metrics as floats, the source file name and a format tag. The Adam optimizer state is dropped. The script then checks the export:
  - The exported file must load with `weights_only=True`. A failure is recorded in the report, not raised.
  - Every state_dict tensor must be identical to the original.
  - Two models are rebuilt, one from the original and one from the export, and run on 10 seeded random log-mel inputs. Their logits, embeddings and `encode()` features must agree under `torch.allclose`.
  If any check fails, the script exits with status 1.
- **Not changed:** the app still loads the same files. Nothing was added under `models/`.

**How it was verified** (torch 2.5.1+cpu, numpy 1.26.4; all results are in `evaluation/checkpoint_loading_check.json`).
- All four files in `models/checkpoints/` load with `weights_only=True`, and none needs the fallback.
  - The three files that `load_checkpoint` can read (best, finetuned, temporal) also load with `allow_unsafe_fallback=False`.
  - `disease_classifier_v1.pt` is a bare state_dict, so `load_checkpoint` cannot read it in either mode. The app and `backend/services/insight_service.py` load it directly with `weights_only=True`, and that works.
- The export was run on the two cough checkpoints. Output went to a scratch folder only.
  - finetuned: 130,858,098 B to 46,876,521 B
  - best: 136,297,513 B to 46,875,782 B
  - In both cases every tensor is identical, the export loads with `weights_only=True`, and the largest output difference on the 10 inputs is 0.0.
- Tests in `tests/unit/test_checkpoint.py` (10 tests). They check that:
  - a plain checkpoint loads in safe mode with no warning;
  - a checkpoint with a numpy scalar falls back, and the warning names the file and the rejected global;
  - the same file raises `UnpicklingError` when `load_checkpoint` is called with `allow_unsafe_fallback=False`;
  - a harmless stand-in payload does not run in strict mode, but does run with the default fallback;
  - a missing file raises `FileNotFoundError`;
  - the export round trip passes;
  - a corrupted export makes `verify_export` report mismatched tensors and logits, and makes the script exit with status 1;
  - an export holding a numpy scalar fails only the safe-load check.
- Result: 38 tests passed across `test_checkpoint.py` and four related test files. black, isort, ruff and mypy report no problems.

**Status:** fixed, with the unsafe fallback on by default as the spec asks. For strict loading, pass `allow_unsafe_fallback=False`.

### T17: Tests that reflect the system

**What was wrong.** The suite did not check the deployed app at all: no test ran
the Streamlit pages, and none put real audio through the real models and index.

**What changed.**
- `tests/_assets.py` skips a test, with a stated reason, when a checkpoint or
  index file is missing or is a Git LFS pointer (smaller than 1 KB).
- `tests/integration/test_app_boot.py` runs the home and Insights pages with
  Streamlit's `AppTest`. It also clicks "Generate Demo Insight" and checks the
  report is labelled "Simulated 30-day context" with evidence source
  "illustrative".
- `tests/integration/test_audio_report.py` puts a generated WAV and OGG through
  the real cough detector, retrieval encoder, TurboVec index and disease head.
  It checks 2 segments, a probability in [0, 1], TurboVec evidence with capped
  scores, and 9 disease probabilities that sum to 1.
- `tests/test_retrieval.py` gains a real-index smoke test (131,155 vectors,
  sorted scores, valid IDs), skipped when the index is absent.
- The spec's other unit tests (`test_app_inference`, `test_ratm_pipeline`,
  `test_finetune_dataset`) were added in T05/T08/T13 and extended in the review.

**How verified.** The full suite passes locally. It also passed in a fresh venv
holding only `requirements-space.txt` plus pytest, which is what CI installs.

### T18: CI that actually runs checks

**What was wrong.** `huggingface_sync.yml` only pushed to the Space; nothing
was checked first.

**What changed.**
- A `checks` job (Ubuntu, Python 3.11, ffmpeg/libsndfile) installs
  `requirements-space.txt` plus pytest, ruff, black and isort, then runs
  `ruff check .`, `black --check .`, `isort --check-only .` and `pytest -q`.
  The linters are pinned to the versions the project uses, because the newest
  black reformats one file differently.
- `sync-to-hub` now `needs: checks`, and runs only on pushes to main.
- Both jobs use `actions/checkout@v4` with `lfs: true`.
- The pre-commit mypy hook now checks the project folders instead of `.`.
- isort skips `datasets/`. Walking it made `isort .` take over 10 minutes; it
  now takes about 8 seconds.

**Caveats.** CI has not run yet, because nothing was pushed. Each run downloads
the LFS checkpoints, which counts against GitHub's LFS bandwidth quota.
`pipelines/ingestion/base_adapter.py` still has 5 SQLAlchemy typing errors from
before this review; mypy is not part of CI.

### T19: Make the documentation match the code and the evidence

**What was wrong.** The README and docs described a system that does not exist and quoted numbers that no file in the repository supports.
- They called PRISM "Production Ready", "proprietary" and "state-of-the-art". They said the models were "exported via TorchScript", but TorchScript is not used anywhere.
- They claimed "16x compression" and "10-19% faster than FAISS". The measured compression is 7.9× (`evaluation/retrieval_verification.json`), and FAISS was never tested. `configs/retrieval.yaml` repeated the 16x figure and called TurboVec "Google's". `.env.example` had a FAISS section and a 44.1 kHz sample rate. `requirements.txt` pinned `faiss-cpu`, which no code imports.
- They said retrieval used the `fc_embed` head of a single model, and that retrieval "grounds" predictions in "historical cases".
- They listed Bronchitis and Pertussis as disease classes. Neither is one of the 9 `DISEASE_CLASSES`.
- Doc 08 showed a test tree (`tests/e2e`, `tests/fixtures`) that does not exist.
- Doc 06 listed endpoints that do not exist (`/embed`, `/memory`, `GET /insights`).
- Doc 09 still described the Streamlit SDK.
- Doc 11 showed a "FastAPI Inference" step that feeds the dashboard.
- Doc 12 quoted "84.0% semantic coherence" from a run that was never saved.
- Doc 13 had a per-epoch training table and a training time that are not in the repository.
- Doc 03 ended with a duplicated tail containing a stray "ation```".

**Why it mattered.** An examiner who checks any of these claims against the code or the JSON files would find they are false. That would undermine trust in the numbers that are real.

**What changed** (README.md, docs/01–09, docs/technical_deep_dives/10–13, plus comment or value fixes in `configs/retrieval.yaml`, `.env.example` and `requirements.txt`):

- **Wording.** The README now calls PRISM a research prototype, and its footer calls it an internship research prototype. Removed: TorchScript, "proprietary", "state-of-the-art", the FAISS speed claim and the duplicated tail.

- **Two checkpoints.** Wherever the README and docs 01, 02, 03, 06, 07, 11 and 12 describe the models, they now state the actual setup:
  - Retrieval uses L2-normalised `encode()` features of `cough_detector_best.pt`. The index was built from that checkpoint: re-encoding gives mean cosine 1.0000, against 0.949 for the fine-tuned checkpoint (`evaluation/index_provenance.json`).
  - Cough detection and the disease head use `cough_detector_finetuned.pt`.
  - `fc_embed` is not used.
  - Doc 06 now documents that `POST /api/v1/insights/generate` takes two separate optional vectors: `retrieval_embedding` (best.pt, used for TurboVec) and `backbone_embedding` (finetuned.pt, used for the disease head).
  - Doc 01 now says which loader each model uses. The cough detectors and the Temporal Transformer go through `models/shared/checkpoint.py`. The disease head is a plain `state_dict` loaded with `torch.load(weights_only=True)`.
  - Doc 11's lifecycle diagram and summary table now show fine-tuning, disease-head training, the Streamlit app doing inference in-process on the Docker Space, and a local-only FastAPI backend.

- **TurboVec.** The docs now describe it as an open-source implementation of Google Research's TurboQuant, not a Google product. They give:
  - compression of about 8× (measured 7.9×, `evaluation/retrieval_verification.json`);
  - the recall caveat from `evaluation/retrieval_geometry.json`: recall@1 of 0.52 against 0.99 for exact search, 37.5% overlap with the exact top 10, and 25% of returned scores above 1.0;
  - ranking by similarity only, with no trajectory boosting.

- **Synthetic Transformer.** Every description of the Temporal Transformer says it was trained only on synthetic data, and that the app runs it on a simulated history.

- **Disease head.** The docs list the 9 real classes and say there is no held-out evaluation yet. They name the T14 scripts and `evaluation/disease_split.json`. No disease accuracy is quoted.

- **Shortcut learning (T15).** The README and docs 03, 05, 08 and 12 now cite `evaluation/per_dataset_eval.json`:
  - Its pooled results match `finetune_eval.json` `clean_test` exactly.
  - ICBHI and Coswara each contain only one label in the test split, so their accuracy cannot separate cough detection from recognising the source.
  - COUGHVID, the only source with both labels, gives AUC 0.8491, against 0.8801 pooled.
  - A score that uses only the dataset name reaches AUC 0.6152.
  - COUGHVID labels are COUGHVID's own automatic score, not human annotations.

- **Invalid numbers.** `mic_test` and `original_on_mic` are marked invalid. The best.pt numbers are labelled as validation metrics.

- **Rewrites.**
  - Doc 08 now shows the real `tests/` tree, including the T14–T17 tests: `_assets.py`, the integration tests, and `test_disease_scripts`, `test_per_dataset_eval`, `test_checkpoint`, `test_resources` and `test_report_wiring`.
  - Doc 06 lists only the real endpoints.
  - Doc 09 describes the Docker SDK Space on port 7860.
  - Doc 07 says ingestion lives in `pipelines/ingestion/`, adds `frontend/report.py` and corrects which `datasets/` files are committed.
  - The docs now list M4A among the accepted upload formats.
  - CI is described as the `checks` job added in T18 (ruff, black, isort and pytest, with pinned linters), which must pass before `sync-to-hub` runs.

- **Unsourced numbers.** These were removed or replaced with saved ones. For example, "84% coherence" became the saved label-agreement table, and a file size measured with `ls` became the vector byte count in `evaluation/retrieval_verification.json`.

**How it was verified.**
- Every number in the docs was checked against its source: checkpoint metadata or one of the JSON files under `evaluation/` and `models/checkpoints/`.
- A script checked that every relative link and backticked repository path exists. The only misses are context-relative names such as `api/insights.py` and branch names.
- grep finds none of these anywhere in README.md or docs/: "Production Ready", "proprietary", "16x", "TorchScript" as a claim, Bronchitis, Pertussis, "PRISM Team", "historical cases" or `patient_embedding`. "84.0%" appears only in doc 12's sentence explaining why the figure was withdrawn.
- git grep shows that `faiss` is imported nowhere before the pin was removed.
- `configs/retrieval.yaml` still parses to the same values.
- `pytest tests/unit/test_project_setup.py tests/unit/test_report_wiring.py` passes (9 tests).

**Report changes.** The internship report (.docx) was not edited. The edits the student must make are listed under "Report changes".

**Status:** fixed (docs). The report edits are the student's to make.

## Report (.docx) changes for the student

The internship report was not edited. Make these changes yourself:

- Work Responsibilities, bullet 'Building a retrieval-augmented insight-generation engine (RATM) using a quantized vector store (TurboVec) to ground model predictions in similar historical cases.' -> 'Building a retrieval-augmented insight engine (RATM) that uses TurboVec, an open-source implementation of Google Research's TurboQuant, to show acoustically similar segments from public datasets next to the model outputs.'
- Work Responsibilities, bullet 'Developing and exposing the complete pipeline through an asynchronous FastAPI backend and an interactive Streamlit clinical dashboard.' -> 'Building a Streamlit app that runs the full inference pipeline in-process, plus a separate FastAPI backend with retrieval and insight endpoints for local use.'
- Work Responsibilities, 'Setting up an automated CI/CD deployment pipeline using GitHub Actions to deploy the system to Hugging Face Spaces.' -> add 'as a Docker SDK Space (port 7860), with ruff, black, isort and pytest run in a checks job that must pass before each sync'. The checks job is committed (T18).
- 1.1 Overview, 'a retrieval-augmented engine that grounds every generated insight in acoustically similar historical cases' -> 'a retrieval engine that shows acoustically similar segments from public datasets as supporting context (retrieval is approximate; see 3.3)'. Also, after 'a temporal Transformer', add 'trained on synthetic data, because no real 30-day recordings are available'.
- 1.3 Objectives, 'Design and train a Transformer-based model for 30-day trajectory classification' -> add 'on synthetic longitudinal data'.
- 1.3 Objectives, 'Build a retrieval-augmented engine (RATM) to ground predictions in historical evidence.' -> 'Build a retrieval-augmented engine (RATM) that shows acoustically similar segments from public datasets alongside the predictions.'
- 2.1 Architectural Overview, 'A user interacts with a Streamlit dashboard that communicates with a FastAPI backend; the backend routes requests to three cooperating engines' -> 'A user interacts with a Streamlit app that runs the audio, temporal and RATM engines in-process. A separate FastAPI backend exposes the retrieval and insight engines for local use. PostgreSQL holds ingestion metadata only; the deployed Space reads checkpoints and the TurboVec index from files.'
- 2.2 Cough Detection CNN, retrieval description. Old: 'The network branches into two heads after global average pooling: a binary cough-classification head, and an embedding head producing a 512-dimensional, L2-normalized acoustic embedding used later for retrieval.' New: 'After global average pooling, the 512-D features (CoughDetector.encode()) feed a binary cough head; a projection head (fc_embed) also exists but is not used. Retrieval uses the L2-normalised encode() GAP features of cough_detector_best.pt, the checkpoint the TurboVec index was built from (re-encoding indexed segments reproduces the stored vectors with mean cosine 1.0000, against 0.949 for the fine-tuned checkpoint; evaluation/index_provenance.json). Cough detection and the disease head use the fine-tuned checkpoint cough_detector_finetuned.pt, whose L2-normalised encode() features are the disease-head input.'
- 2.2, '...using a weighted sampler and weighted binary cross-entropy loss to address class imbalance' -> 'The original training used a weighted sampler and a pos_weight of n_neg/n_pos (about 0.55) together. Because coughs are the majority, this weight down-weights coughs again on batches the sampler has already balanced, which is consistent with the low recall. The policy is now configurable, defaulting to the sampler only, and a retrain is pending.'
- 2.2, 'trained on 131,155 real audio segments' -> 'trained on segments from COUGHVID, Coswara and ICBHI; the retrieval index holds 131,155 segments (COUGHVID 116,933, ICBHI 7,934, Coswara 6,288; evaluation/retrieval_geometry.json)'. Add: 'All ICBHI segments are non-cough and all Coswara segments are cough, so part of the learned signal may be dataset identity. On the clean test split, COUGHVID, the only source with both labels, gives AUC 0.8491 against 0.8801 pooled (evaluation/per_dataset_eval.json).'
- 2.2, 'a strict subject-level train/validation split' -> 'a subject-level train/validation/test split'.
- 2.2 or 2.5 (new sentence, because the report never mentions the disease head): 'A 9-class disease head (Healthy, COVID-19, COPD, Asthma, Pneumonia, URTI, LRTI, Bronchiectasis, Bronchiolitis) with a gradient-reversal domain branch was trained on encode() features of the fine-tuned detector. A subject-level training and evaluation script now exists, but the retrain has not run yet, so no disease accuracy is reported.'
- 2.3 Temporal Transformer: keep the synthetic-data statement. Add: 'In the app, the 30-day history is simulated (seeded from the patient ID) and labelled as simulated context, not as evidence about the uploaded audio.'
- 2.4 RATM, 'TurboVec, a lightweight vector store applying 4-bit quantization to the 512-D acoustic embeddings' -> 'TurboVec, an open-source implementation of Google Research's TurboQuant method, which quantises the 131,155 L2-normalised encode() vectors of cough_detector_best.pt to 4 bits'.
- 2.4, 'the Retriever queries TurboVec for the most similar historical cases' -> 'the Retriever queries TurboVec for the most acoustically similar segments from the public datasets'.
- 2.4, 'a Memory Builder assembles the current trajectory, demographics, and retrieved cases' -> remove 'demographics' (neither the memory builder nor the index metadata holds demographic fields). Use: 'assembles the (simulated) trajectory statistics and the retrieved cases'.
- 2.4, 'grounded in concrete retrieved evidence rather than an unexplained probability score' -> 'with the evidence source (TurboVec, illustrative or none) shown for each report. Retrieved cases are ranked by similarity only, with no trajectory boosting, and are acoustically similar segments, not confirmed diagnoses.'
- 2.5 Backend, Dashboard and Technology Stack, 'I exposed the complete pipeline through a FastAPI backend (Retrieval and Insights routers, thread-safe model singletons) and built an interactive Streamlit dashboard' -> 'I built a Streamlit app that runs inference in-process and is deployed as a Docker SDK Space on Hugging Face (port 7860), plus a FastAPI backend (retrieval search/health and insight generate/demo endpoints, taking embeddings rather than audio) for local use'. In the stack list, 'PostgreSQL and SQLite for storage' -> 'PostgreSQL for ingestion metadata' (SQLite is not used).
- 3.1 Development and Training Workflow, 'consumed locally by the evaluation script, the FastAPI inference endpoints, the embedding-extraction pipeline, and the Streamlit dashboard' -> 'consumed locally by the evaluation script, the embedding-extraction pipeline (cough_detector_best.pt) and the Streamlit app (cough_detector_finetuned.pt for detection and disease features, cough_detector_best.pt for retrieval queries)'. There is no FastAPI inference endpoint. Optional: change '6 GB' to 'several GB', because the size was never measured.
- 3.2 Testing and Deployment, 'a GitHub Actions workflow triggered on pushes to the main branch ran linting and tests' -> 'a GitHub Actions workflow runs ruff, black, isort and pytest in a checks job (also on pull requests), and only if they pass does it fetch the LFS checkpoints and index and push to the Docker Space'. Also: 'integration tests for the API layer, keeping large model artifacts out of the regular test suite' -> 'integration tests for the API, the Streamlit pages (AppTest) and a full audio-to-report run with the real checkpoints and index; tests that need those files skip automatically when only Git LFS pointer files are present'. And 'where the Streamlit application rebuilds' -> 'where the Docker image is rebuilt'.
- 3.3 Results, CNN. Old: 'evaluated on a held-out test split of the 131,155-segment dataset, achieved 74.2% accuracy, an AUC of 0.8786, an F1 score of 0.7663, precision of 0.9330, and recall of 0.6501'. These are validation metrics stored in cough_detector_best.pt (epoch 4). New: 'On the held-out clean test split, the fine-tuned detector achieved AUC 0.8801, accuracy 0.7461, F1 0.7691, precision 0.9325 and recall 0.6544 (models/checkpoints/finetune_eval.json, clean_test)'. Alternatively, keep the old numbers, labelled 'validation metrics of the base checkpoint'. Keep the 'conservative operating point' remark.
- 3.3 Results, TurboVec. Old: 'approximately 7.9× compression ... while retaining 84.0% semantic coherence in retrieved neighbours — evidence that the CNN's embedding space ... is genuinely useful for grounding clinical insights in similar historical cases'. New: 'The 4-bit TurboVec index is about 8× smaller than the float32 vectors (measured 7.9×, evaluation/retrieval_verification.json), but it is lossy on these embeddings. With 200 stored rows as queries, it ranks the row itself first 52% of the time, against 99% for exact search, and 37.5% of its top 10 overlap the exact top 10 (evaluation/retrieval_geometry.json). Retrieved neighbours share the query's cough label 77.7% of the time against 54.4% by chance, but they also share its source dataset 92.3% of the time (80.4% by chance). This shows structure in the embedding space, not clinical similarity.' Remove the 84.0% figure: it has no saved source.
- 3.3, scope-boundaries paragraph ('Two scope boundaries were disclosed...'): add (a) the disease head has no held-out evaluation yet (retrain pending); (b) the microphone-robustness numbers in finetune_eval.json (mic_test, original_on_mic) are invalid, because the test loader never applied the augmentation; (c) retrieval is approximate (recall figures above); (d) dataset and label are confounded: in the test split ICBHI is all non-cough and Coswara all cough, most disease classes come only from ICBHI, and a score that uses only the source-dataset name reaches AUC 0.6152, against 0.8801 for the model (evaluation/per_dataset_eval.json). If you use the older report file, its version of this paragraph mentions evaluating the 'architecturally complete' Disease Classification module; keep that sentence and say evaluation is pending.
- Skills Learned, 'Handling class imbalance and overfitting through weighted sampling, weighted loss functions, and data augmentation' -> add 'including finding that combining a balanced sampler with pos_weight double-corrects the imbalance'.
- Anywhere else the report says 'grounded in historical cases', 'historical evidence' or 'clinically similar cases', replace it with 'acoustically similar segments from public datasets'. The index metadata contains no diagnoses or outcomes.

## Final verification (2026-12-13, full output in evaluation/final_verification.txt)

- `git check-ignore -v retrieval/vector_store/search.py`: no output (not ignored).
- `git lfs ls-files`: the 4 `.pt` checkpoints, `cough_embeddings.tq`, both metadata CSVs, hero image.
- Placeholder-number grep over `frontend/`: no matches.
- `import backend.main`: ok.
- `pytest`: 116 passed, 0 failed (tests needing real model files skip, with a reason, when only LFS pointers exist).
- ruff, black and isort: clean (the untracked local `diagrams/` folder is excluded; it is not part of the repo).
- Exact Space command: health endpoint ok, and both pages run under AppTest with the project root removed from `sys.path`.
- Retrieval sanity: see `retrieval_geometry.json` and `index_provenance.json`. The spec's expectation that every stored segment ranks itself first does not hold for the 4-bit index (52% at rank 1), as explained under T08.
- Not done here: Docker build (Docker is not installed on this laptop), manual browser check, CI run (nothing pushed to main).
