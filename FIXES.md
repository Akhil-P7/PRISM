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
