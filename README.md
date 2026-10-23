# SHARP and CREST

This repository provides the RAFT-based implementation of **Scalable and Reliable Retrieval-Augmented Forecasting in Web-Scale Time Series Data**.

The paper introduces two complementary methods, applicable independently or together without changing the forecasting backbone:

- **SHARP** (Scalable Hierarchical Approximate Retrieval for Prediction) uses HNSW and adaptive two-stage retrieval to efficiently obtain valid candidates under temporal-overlap masking.
- **CREST** (Candidate Reliability Estimation with State Signatures and Trajectories) uses state agreement and candidate trajectories to adapt candidate selection and weighting. High reliability favors the retrieval ranking; low reliability encourages more diverse contributions.

## License

Code is distributed under the [MIT License](LICENSE), retaining the upstream THUML notice. Quito TSF functions retain their [MIT notice](src/preprocessing/LICENSE.quito). Dataset licenses and attribution are listed in [data/web/ATTRIBUTION.txt](data/web/ATTRIBUTION.txt).

## Installation

Forecasting was validated with Python 3.9 and PyTorch 1.10. CUDA is used when available; add `--no_use_gpu` for CPU execution.

```bash
pip install -r requirements.txt
```

## Datasets

### Included forecasting data

Wiki and Quito-Hour are included under `data/web/`. Each has separate `100000.parquet`, `200000.parquet`, `400000.parquet`, and `800000.parquet` files containing complete train/validation/test series. Total size including metadata is approximately **10.42 MiB**. The default data root is the repository’s `data/` directory. Packaged Web data are selected automatically when no canonical path is supplied and `data/web/processed/` is absent.

| Dataset / CLI name | Input length | Forecast horizons | Series at 100K / 200K / 400K / 800K |
|---|---:|---|---|
| Quito-Hour / `quito_hour` | 576 | 48, 288, 512 | 10 / 18 / 36 / 73 |
| Extended Wikipedia / `extended_wikipedia` | 576 | 7, 28, 59 | 61 / 119 / 238 / 476 |
| TailedTS / `tailedts_202401` | 168 | 24, 48, 96 | 518 / 1,036 / — / — |

TailedTS data are external; its cohort manifests are included. Standard datasets are **ETTh1, ETTh2, ETTm1, ETTm2, Exchange, and Weather**, with horizons 96, 192, 336, and 720. Their CSV files are included under `data/general/ETT/` and `data/general/experiment/` (approximately **31.34 MiB**); SHA256 checksums are recorded in `data/general/checksums.json`.

The supplied cohorts are nested: each larger scale includes every series from the smaller scales, including the original 100K evaluation anchor. Series are never cut to meet an exact candidate count. Scale labels approximate candidate-window counts; changing the forecast horizon changes the actual count, not the selected series.

**No raw-data conversion or TSF preprocessing is required to run the included Wiki/Quito-Hour cohorts.** The Quick Start below explicitly selects `data/web` so it also works when another data directory exists locally.

To use another web-scale dataset, see [data/README.md](data/README.md) for the common Parquet schema, Quito conversion example, TSF analysis, and nested series selection. Custom dataset names are supported by preprocessing; forecasting a new dataset also requires a supported dataset configuration in `reproduce.py`.

## Experimental Results

The paper evaluates RAFT, kNN-MTS, and PIR. It reports up to **25.1×** faster retrieval-augmentation construction with SHARP at 1.6M entries, scalability to **12.8M** entries, and up to **54.8%** forecasting-error reduction with CREST. These are paper-wide results; the portable entrypoint below runs the RAFT configurations.

## Quick Start

### 1. Verify the included data

Run the examples from the repository root. The implementation is under `src/`; the root entrypoint and training script require no `PYTHONPATH` changes.

```bash
python reproduce.py --dataset extended_wikipedia --scale 200000 --pred_len 7 \
  --canonical_root data/web --prepare_only --output outputs/wiki-check
```

This checks cohort, normalization, and available reference query/target hashes without retrieval or training.

### 2. Train and evaluate

Use `scripts/train_forecasting.py` to choose the data type, directory, dataset, and method. Each invocation prepares retrieval, trains the model, and evaluates the best-validation checkpoint.

For the supplied Wiki 200K cohort, H=7:

```bash
python scripts/train_forecasting.py --data-type web --data-dir data/web \
  --dataset extended_wikipedia --scale 200000 --pred-len 7 \
  --method 'S&C' --seed 42 --output outputs/wiki-200k-H7-SC-seed42
```

Set `--scale` to `100000`, `200000`, `400000`, or `800000`. For Quito-Hour, use `--dataset quito_hour --pred-len 288`; other paper horizons are listed above. Web `--data-dir` points to the root containing dataset directories, either the supplied `data/web` or an external common-Parquet root. TailedTS requires external data. All supplied scales retain the 100K evaluation anchor.

Choose one of the four methods:

| `--method` | Configuration |
|---|---|
| `RAFT` | RAFT with exact retrieval |
| `SHARP` | RAFT + SHARP |
| `CREST` | RAFT + CREST with exact retrieval |
| `'S&C'` | RAFT + SHARP & CREST |

For a General dataset, point `--data-dir` directly to the directory containing its CSV:

```bash
python scripts/train_forecasting.py --data-type general --data-dir data/general/ETT \
  --dataset ETTh1 --pred-len 96 --method SHARP --seed 42 \
  --output outputs/ETTh1-H96-SHARP-seed42
```

ETTh1/ETTh2/ETTm1/ETTm2 use `data/general/ETT`; Exchange/Weather use `data/general/experiment`. Expected filenames are `<dataset>.csv` for ETT and `<dataset>_wide.csv` for Exchange/Weather. Omit `--scale` for General datasets.

Change `--method`, `--seed`, and `--pred-len` for another run. Add `--dry-run` to validate the configuration without retrieval or training. Extra `reproduce.py` options go after `--`, for example `-- --no_use_gpu --save_predictions` or `-- --train_epochs 20`. The launcher uses the active Python environment and preserves the existing model, retrieval, and training defaults. Use `python scripts/train_forecasting.py --help` for launcher options.

Use a new output directory for each run. Outputs include `metrics.json`, `timing.json`, training history, and the best-validation checkpoint. `--save_predictions` also saves predictions. Web-scale comparisons use **`fixed_test_MSE` / `fixed_test_MAE`** on the original 100K anchor series; `full_test_MSE` / `full_test_MAE` cover the selected population. These MSE/MAE values use train-only normalization.

## File Descriptions

- `scripts/train_forecasting.py`: configurable Web/General training launcher.
- `reproduce.py`, `src/reproduction/`: experiment entrypoint, configuration, evaluation, and grids.
- `src/models/RAFT.py`, `src/layers/Retrieval.py`: forecasting model and retrieval integration.
- `src/utils/panel_crest.py`, `src/utils/stp_reliability.py`, `src/utils/value_mmr.py`: CREST components.
- `src/preprocessing/`: Quito conversion, TSF analysis, and nested selection.
- `data/general/`, `data/web/`: General CSVs and packaged Web cohorts; [data/README.md](data/README.md) explains preprocessing.
- `configs/cohorts/`: frozen series identities and reference hashes.

## Reproducing Experiments

CLI options override JSON presets supplied with `--config`. Use `--help` for all parameters.

| Setting | CLI parameter(s) |
|---|---|
| Model seed / horizon / scale | `seed`, `pred_len`, `scale` |
| Selected k / candidate pool C / reliability neighborhood N | `topm`, `mmr_candidate_pool`, `profile_reliability_k` |
| STP level / transition / dispersion weights | `stp_state_weight`, `stp_transition_weight`, `stp_dispersion_weight` |
| HNSW graph / construction / search | `hnsw_m`, `hnsw_ef_construction`, `hnsw_ef_search` |
| Initial search multiplier / strategy | `hnsw_oversample_factor`, `candidate_search_strategy` |
| Query / MMR batch sizes | `retrieval_batch_size`, `value_mmr_chunk_size` |

The paper uses k=40, C=100, N=40 and initial multiplier 5. STP weights default to `.5/.25/.25` for level/transition/dispersion and can be overridden through CLI options. Model seeds do not change cohorts. Web grids use seeds 0/1/42; General grids use 0/1/2. See `python -m src.reproduction.sweep --help` for grid options.

`--retrieval_only` skips training while measuring candidate/index preparation and train/validation/test retrieval. Numerical CPU threads default to 32 during preparation and 4 during training; HNSW thread settings are separate. Multithreaded HNSW construction and numerical environments can cause variation across runs.

## Public Release Files

[PUBLIC_FILES.txt](PUBLIC_FILES.txt) lists the exact publication file set. See [the release guide](docs/PUBLIC_RELEASE.md) to export only these files and verify a standalone copy.
