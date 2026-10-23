# Public Release File Set

`PUBLIC_FILES.txt` is the exact, sorted allowlist for the RAFT + SHARP/CREST release. It includes runtime dependencies, training and grid entrypoints, configuration and cohort manifests, bundled data, preprocessing, portable tests, and licenses. Files not listed are excluded from the export.

## Create the public directory

From the repository root:

```bash
python scripts/export_public.py --output /path/to/new-public-directory
```

The destination must not exist. The exporter checks every copied file against its source and copies no Git history, experiment results, caches, checkpoints, or research-only campaigns. It neither deletes source files nor stages, commits, or pushes anything. Publish the exported directory as the public repository; committing in the original research worktree alone does not exclude already tracked research files.

## Included scope

| Files | Purpose |
|---|---|
| `reproduce.py`, `run.py`, `scripts/train_forecasting.py`, `reproduction/` | Shared arguments, train/evaluate entrypoints, grids, runtime configuration |
| `models/`, `layers/`, `utils/`, `data_provider/`, `exp/`, `common/` | RAFT, exact/HNSW retrieval, CREST, Recall diagnostics, loaders and metrics |
| `configs/` | Presets, nested whole-series IDs, 100K anchors and reference hashes |
| `Datasets/paper_data/` | Wiki and Quito-Hour: separate 100K, 200K, 400K and 800K Parquet files |
| `data/ETT/`, `data/experiment/`, `data/general_checksums.json` | Six General datasets and their checksums |
| `Datasets/` preprocessing modules and metadata | Common schema, Quito converter, train-only TSF, nested selection, packaging |
| `experiments/main_raft_sharp_crest/frozen_cohorts.json` | Compatibility data still read by `data_provider/frozen_panel.py`; no historical campaign Python code is included |
| `tests/`, `requirements-test.txt` | Portable checks, including small four-method training/evaluation tests |
| READMEs, licenses, attribution, `PUBLIC_FILES.txt`, export script | Usage, provenance and release selection |

`run.py` remains because the public entrypoint imports its shared argument parser. Keep the complete allowlist rather than selecting only the model and launcher.

## Verify an exported copy

Activate the forecasting environment described in the main README and run from the exported directory:

```bash
pip install -r requirements-test.txt
python -m pytest tests --ignore=tests/test_dataset_preparation.py -q
python scripts/train_forecasting.py --data-type web --data-dir Datasets/paper_data \
  --dataset extended_wikipedia --scale 200000 --pred-len 7 --method 'S&C' --dry-run
python reproduce.py --dataset quito_hour --scale 200000 --pred_len 288 \
  --canonical_root Datasets/paper_data --prepare_only --output outputs/quito-data-check
```

The portable tests check all bundled Web scales, fixed-anchor targets, method routing, STP/MMR, Recall, loaders, and complete small Web/General training runs. They require no prior Git commit or research output directory. CUDA tests run only where CUDA is available.

For the optional full-population preprocessing tests, use a Python 3.10+ environment with `Datasets/requirements.txt`, the forecasting dependencies, and pytest installed:

```bash
python -m pytest tests/test_dataset_preparation.py -q
```

## Reproducibility boundary

The bundle supports the four methods on the six supplied General datasets and the supplied Wiki/Quito-Hour nested scales. It preserves model/retrieval configuration, cohorts, train-only normalization and fixed-100K evaluation. TailedTS configurations and manifests are included, but its raw forecasting data must be supplied separately. New custom datasets require preprocessing and a compatible forecasting configuration, as described in `Datasets/README.md`.

Portable checks and bounded training establish that the selected files are sufficient to execute the protocol; they do not constitute a fresh full paper-scale training campaign. Identical floating-point scores across environments or multithreaded HNSW builds are not guaranteed. Dependency versions, device availability and thread settings must be recorded for comparisons.

## File-set validation (2026-10-23)

An exported copy containing only the 110 allowlisted files was checked without `.git`, research campaigns, or original-worktree imports:

- 307 forecasting/runtime tests passed; 20 CUDA-only cases were skipped because CUDA was unavailable.
- All eight bounded Web/General × four-method training runs completed, including checkpoint reload and evaluation.
- 20 preprocessing tests passed (TSF/selection and Quito conversion checked in their available dependency environments).
- 24 Wiki/Quito scale–horizon combinations passed raw-data/query/scaler/available-reference checks; fixed-anchor target hashes matched across scales at each horizon.
- All six General CSV checksums and 24 dataset–horizon split/shape checks passed.

The 12 multiprocessing DataLoader tests were run outside the restricted sandbox after the sandbox run stalled; all 12 passed. No full paper-scale training was repeated for this file-selection audit.
