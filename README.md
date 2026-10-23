# SHARP and CREST

This repository provides RAFT, PIR and kNN-MTS integrations for **Scalable and Reliable Retrieval-Augmented Forecasting in Web-Scale Time Series Data**.

The paper introduces two complementary methods, applicable independently or together without changing the forecasting backbone:

- **SHARP** (Scalable Hierarchical Approximate Retrieval for Prediction) uses HNSW and adaptive two-stage retrieval to efficiently obtain valid candidates under temporal-overlap masking.
- **CREST** (Candidate Reliability Estimation with State Signatures and Trajectories) uses state agreement and candidate trajectories to adapt candidate selection and weighting. High reliability favors the retrieval ranking; low reliability encourages more diverse contributions.

## License

Project integration code uses the [MIT License](LICENSE). PIR/PatchTST retain the [THUML MIT notice](src/pir/LICENSE); DLinear retains its [Apache-2.0 license](src/knn_mts/LICENSE.dlinear). See [third-party attribution](THIRD_PARTY_NOTICES.txt). Quito TSF functions retain their [MIT notice](src/preprocessing/LICENSE.quito). Dataset licenses and attribution are listed in [data/web/ATTRIBUTION.txt](data/web/ATTRIBUTION.txt).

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

The paper evaluates RAFT, kNN-MTS, and PIR. It reports up to **25.1×** faster retrieval-augmentation construction with SHARP at 1.6M entries, scalability to **12.8M** entries, and up to **54.8%** forecasting-error reduction with CREST. These are paper-wide results. The launcher defaults to RAFT; optional frameworks reproduce the PIR and DLinear + raw-window kNN-MTS RQ1 protocols.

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

## PIR and kNN-MTS RQ1

Add `--framework pir` or `--framework knn_mts` to the same launcher. Methods are
`BASE`, `SHARP`, `CREST`, and `'S&C'`; `PIR`/`KNN` are framework-specific baseline aliases.
Existing RAFT commands remain valid. Install the selected optional dependencies:

```bash
pip install -r requirements-pir.txt
pip install -r requirements-knn-mts.txt
```

```bash
python scripts/train_forecasting.py --framework pir --data-type web --data-dir data/web \
  --dataset extended_wikipedia --pred-len 7 --method 'S&C' --seed 0 \
  --output outputs/pir-wiki-H7-s0-SC
python scripts/train_forecasting.py --framework knn_mts --data-type general --data-dir data/general \
  --dataset ETTh1 --pred-len 96 --method CREST --seed 0 \
  --output outputs/knn-ETTh1-H96-s0-CREST
```

| RQ1 setting | PIR | kNN-MTS variant |
|---|---|---|
| Backbone | PatchTST plus native quality estimator/refiner | DLinear, shared across methods |
| General input / horizons | L=96; H=96,192,336,720 | L=720; H=96,192,336,720 |
| Web input / horizons | Dataset-specific lengths/horizons above | Same dataset-specific lengths/horizons |
| Web population / evaluation | Published nested 200K / 100K anchor fixed-test | Same cohort and anchor |
| LR / scheduler / batch | 1e-4 for pretraining and refinement / type1 / 32 | 1e-4 / type1 / 32 |
| Epochs / patience | 10 pretrain + 10 refine / 3 | General 10/3; Web 100/10 |
| CREST State/Dispersion/Transition | 0.5 / 0.25 / 0.25 | 0.5 / 0.25 / 0.25 |
| Selected K / candidate pool | 50 / 100 | 50 / 100 |
| Baseline search | Native cosine, GPU, per channel | Pearson keys, CPU FAISS, global scalar-variable bank |
| CREST effect | Candidate selection only; original cosine softmax, beta and refiner retained | Candidate selection and Gaussian weights; original DLinear mixture retained |
| SHARP | HNSW, masking only within the same series; c=2 General, c=5 Web | HNSW; no masked train queries, so no two-stage search |
| HNSW | M=32, efC=400, efS=400; build/search threads 32 | Same |
| Search / MMR query batch | Prepared query batch 1024 | Query 1024 / MMR 1024; model forward remains 32 |

Integration validation used Python 3.9.25, Torch 1.10.0, NumPy 1.24.3, pandas 2.3.3, scikit-learn 1.6.1, hnswlib 0.9.0, PyArrow 21.0.0, threadpoolctl 3.5.0, matplotlib 3.9.2 and FAISS 1.9.0. These are tested versions, not a cross-platform lockfile.

Both optional RQ1 runners reject a different initial LR or CREST weight vector.
Native diagnostic options follow `--` (PIR uses underscores, kNN-MTS uses hyphens).
Use `-- --cpu` for PIR or `-- --device cpu` for kNN-MTS to explicitly run the
model and CREST on CPU. By default the model and CREST require CUDA;
kNN-MTS FAISS/HNSW search uses CPU 32 threads. Its FAISS policy is Flat below
30,000 candidate windows, OPQ32+IVF+PQ32 at or above 30,000, with an HNSW coarse
quantizer from 1,000,000. The launcher initializes Intel MKL before Torch where
MKL is installed; runtime library/thread details are recorded.

kNN-MTS transfers candidate futures by `future - candidate_last + query_last`;
its final mixture remains `lambda = 0.2 / (mean_selected_distance + 0.2)` with
Pearson distance `1-rho`. PIR retains its own instance normalization and native
cosine softmax temperature 1. These are distinct aggregation contracts.

### Training shell scripts

These scripts execute search preparation, training (or compatible backbone reuse),
and evaluation. Choose methods with `--methods`; quote `'SHARP&CREST'` because
`&` has a special meaning in the shell. Add `--dry-run` to print commands only.

| Model | General datasets | Web-scale datasets |
|---|---|---|
| PIR | `scripts/train_pir_general.sh` | `scripts/train_pir_web.sh` |
| kNN-MTS | `scripts/train_knn_mts_general.sh` | `scripts/train_knn_mts_web.sh` |

```bash
# PIR: ETTh1, H=96, seed=0, three augmentation conditions.
bash scripts/train_pir_general.sh --datasets ETTh1 --horizons 96 --seeds 0 \
  --methods SHARP CREST 'SHARP&CREST' --output-root outputs/pir-general-selected

# kNN-MTS: bundled Wiki 200K, H=7, seed=0, SHARP + CREST.
bash scripts/train_knn_mts_web.sh --datasets wiki --horizons 7 --seeds 0 \
  --methods 'SHARP&CREST' --output-root outputs/knn-wiki-selected

# PIR: all Web datasets/horizons/seeds, with externally supplied TailedTS.
bash scripts/train_pir_web.sh --methods SHARP CREST 'SHARP&CREST' \
  --tailedts-data-dir /path/to/processed --output-root outputs/pir-web-selected

# kNN-MTS: preview all General conditions before training.
bash scripts/train_knn_mts_general.sh --methods BASE SHARP CREST 'SHARP&CREST' --dry-run
```

Omitted datasets, horizons and seeds use the RQ1 defaults below; omitted methods
select all four conditions, including `BASE`. `--datasets` accepts canonical
names and lowercase aliases such as `etth1`, `wiki` and `tailedts`. A horizon
selection must be valid for every selected dataset; otherwise run those datasets
separately. Web runs retain the nested 200K cohort and 100K fixed-test anchor.

`--data-dir` overrides the bundled root. `--tailedts-data-dir` points to the root
containing `tailedts_202401/`, while leaving Wiki/Quito on bundled data. Without
external TailedTS data, select `--datasets quito_hour wiki`. Scripts check source
file availability for every selected dataset before starting training.

Use an activated Python environment with the model's requirements installed,
or set `SHARP_PYTHON=/path/to/python`. Scripts work from any working directory,
resolve explicit relative paths from that directory, and stream output without
buffering. Default outputs are `outputs/rq1-<framework>-<suite>`; each run is
stored under `<dataset>/H<horizon>/seed<seed>/<method>`, with a shared `cache/`.
Existing verified completed runs are skipped; incomplete outputs are preserved
and cause a stop. Use a new `--output-root` for a separate experiment.

Run the complete grids (omit `--execute` to inspect commands):

```bash
python -m src.reproduction.model_sweep --framework pir --suite general --output-root outputs/pir-general --execute
python -m src.reproduction.model_sweep --framework pir --suite web --output-root outputs/pir-web --execute
python -m src.reproduction.model_sweep --framework knn_mts --suite general --output-root outputs/knn-general --execute
python -m src.reproduction.model_sweep --framework knn_mts --suite web --output-root outputs/knn-web --execute
```

Each framework has 288 General and 108 Web conditions. General seeds are 0/1/2,
except ETTm1 0/1/10; Web seeds are 0/1/42. TailedTS requires an external common
Parquet root via `--data-dir`. Wiki/Quito and all General datasets run directly
from bundled data. Cohorts are never resampled by seed or horizon.

The single-run cache defaults to `outputs/model-cache`; grids use their own
`cache` directory. DLinear trains once per data/H/seed/training configuration.
PIR shares the complete pretrain boundary including RNG states, then refines
separately for each method. Cache keys validate data and source contracts.
Existing output directories are not overwritten; grids skip only verified,
completed outputs and stop on incomplete ones.

Model-native files preserve detailed timings: PIR `retrieval_timing.json` and
`wall_timing.json`; kNN-MTS `timing.json` and `query_batch_protocol.json`.
kNN-MTS reports train retrieval as **not performed** (`null`), and times
candidate/key/index/profile preparation plus validation/test search,
reliability, MMR and aggregation. Nested timing scopes must not be added twice.
Cached training costs are distinguished from fresh training. Do not combine
historical seed-0 batch-32 timing with the current batch-1024 protocol.

Web accuracy is `fixed_test_MSE` / `fixed_test_MAE`. PIR stores these at the
root of `metrics.json`; kNN-MTS stores them under `test`. General kNN-MTS
accuracy is `test.combined.MSE/MAE`, and PIR uses `MSE/MAE`. Preset summaries
are in `configs/rq1_{pir,knn_mts}_{general,web}.json`.

## File Descriptions

- `scripts/train_forecasting.py`: configurable Web/General training launcher.
- `reproduce.py`, `src/reproduction/`: experiment entrypoint, configuration, evaluation, and grids.
- `src/pir/`, `src/knn_mts/`: independent model runners, retrieval and training implementations.
- `src/models/RAFT.py`, `src/layers/Retrieval.py`: forecasting model and retrieval integration.
- `src/utils/panel_crest.py`, `src/utils/stp_reliability.py`, `src/utils/value_mmr.py`: CREST components.
- `src/preprocessing/`: Quito conversion, TSF analysis, and nested selection.
- `data/general/`, `data/web/`: General CSVs and packaged Web cohorts; [data/README.md](data/README.md) explains preprocessing.
- `configs/cohorts/`: frozen series identities and reference hashes.

## RAFT Reproduction Options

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
