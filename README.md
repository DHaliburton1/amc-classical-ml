# Automatic Modulation Classification with Classical Machine Learning

This project classifies the 11 modulation types of RadioML2016.10a from raw IQ samples, using only classical machine learning (no deep learning). The pipeline extracts features, tunes five classifiers with cross-validation, scores the held-out test set once, runs a feature ablation, and analyzes how and why accuracy breaks down as SNR drops.

## Setup (Windows, Miniconda)

```
cd C:\dev\amc-classical-ml
conda env create -f environment.yml
conda activate amc
python -m ipykernel install --user --name amc
```

Put the dataset in `data\`:

```
data\RML2016.10a_dict.dat     (Kaggle download; DeepSig's .pkl also works, update paths.raw_data)
```

The file is a Python 2 pickle. `amc/data.py` opens it with a restricted unpickler that only rebuilds numpy arrays and refuses anything else, so a tampered file cannot run code. On first load it also checks the expected structure (220 keys, each holding 1000 records of shape 2×128) and writes `data/cache/rml2016a.npz`. Every later run reads that cache instead of the pickle.

Check the install:

```
python -m tests.test_basic
```

This checks the cumulant formulas against the Swami & Sadler table values and checks that the unpickler rejects a malicious file.

## Running

```
python run_all.py --config configs/quick.yaml     # 5% of the data, about 10 minutes
python run_all.py --config configs/full.yaml      # the real run, about 12-15 hours
```

Run `quick` first. It goes through every stage on a small subsample, so data or environment problems show up in minutes instead of hours.

**Resuming.** Finished stages are skipped. Inside the long stages, every tuning candidate, ablation set, evaluated model and SNR regime is saved as soon as it finishes. After a crash, reboot or Ctrl+C, run the same command again and it continues where it stopped. To redo a stage, use `--force <stage>`. To restart a stage from nothing, delete its folder under `results/<run>/`.

**Single stages:** `python run_all.py --config configs/full.yaml --stages explore features`

**Before the overnight run:**
- Plug in the laptop and select the Best performance power mode.
- Set sleep to Never and lid close to Do nothing.
- Pause Windows Update.
- Run from a folder that OneDrive doesn't sync.

## What each stage does and where it goes in the report

| Stage | Output folder | Report section |
|---|---|---|
| `explore` | `01_explore/`: counts, power vs SNR, IQ traces, constellations, spectra, envelope histograms | 4.1 Dataset analysis |
| `features` | `02_features/`: feature list, class × SNR medians of key features, ANOVA separability vs SNR, correlation, PCA/LDA/t-SNE at several SNRs | 3.4, 4.1, 4.6 |
| `tune` | `03_tune/<model>/`: every search candidate (`search.csv`), accuracy vs each hyperparameter, learning curve; `best_params.json`, `cv_summary.csv` | 3.7, 4.8 |
| `evaluate` | `04_evaluate/`: test accuracy and macro-F1 (mean ± std over seeds), accuracy vs SNR with 95% CI, confusion matrices (all SNR, SNR ≥ 0, and selected SNRs), per-class F1, fit and inference time | 4.2, 4.4, 4.5, 4.9 |
| `ablation` | `05_ablation/`: 14 feature sets with gradient boosting held fixed, raw IQ vs engineered features, leave-one-group-out | 4.6, Objective 2 |
| `snr` | `06_snr/`: per-class accuracy vs SNR, confusion pairs vs SNR, error examples, confidence vs accuracy, training-SNR regimes, permutation importance per SNR band | 4.7, 5.2, 5.3 |
| `summary` | `SUMMARY.md` (all key numbers), `07_summary/environment.json` (library versions) | 3.1, 3.11 |

Every PNG has a CSV of its numbers next to it. `notebooks/explore_results.ipynb` loads the saved results and predictions, so you can recompute or restyle any figure without retraining.

## Method in brief

- **Split.** 80/20 train/test, stratified jointly by modulation and SNR (seed 42), saved to `data/cache/`. The test set is used only in `evaluate`, `ablation` (one score per feature set) and the SNR regimes. All tuning, model selection and permutation importance use training data only. The model carried into the later analysis is picked by CV score, not test score.
- **Features** (`amc/features.py`). Each record is power-normalized first. Each feature depends on one record only, so computing all features up front cannot leak information between train and test. Scaling and PCA are fitted inside each CV fold through a scikit-learn Pipeline.
  - **amp:** envelope features (γ_max, σ_a, σ_aa, kurtosis, PAPR, ...)
  - **phase:** nonlinear phase and instantaneous frequency (σ_ap, σ_dp, σ_af, ...), plus phase-order coherence R2/R4/R8
  - **cum:** normalized cumulants C20 to C80, made invariant to phase offset by using magnitudes or real parts
  - **spec:** spectral shape, sideband asymmetry, and spectral lines of x, x², x⁴ and |x|²
  - **raw:** the 256 raw I/Q values (with an optional PCA variant), and an amplitude/phase-step sequence version
- **Models** (`amc/models.py`). LDA (reference), decision tree (baseline), random forest, HistGradientBoosting, and RBF SVM, all scikit-learn. They are tuned by random search with 5-fold stratified CV, and each search stops at a time budget set in the config.
- **Repeatability.** The decision tree, random forest and gradient boosting are refit with seeds 42, 43 and 44, and test results are reported as mean ± std. CV results are reported as mean ± std over folds.

## Tuning the run length

All run time is set in `configs/full.yaml`:
- `tune.budget_hours`: a hard stop for each model's search
- `tune.tune_subsample`: how many training records each model's CV uses
- `evaluate.final_train_subsample.svm`: RBF SVM training cost grows roughly as n^2.4
- `ablation.cv_subsample`

If RAM runs short, lower `compute.n_jobs` (up to 14 SVM processes can run in parallel) or `models.rf.n_estimators`.

## Layout

```
run_all.py             entry point
configs/               full.yaml (overnight), quick.yaml (smoke test)
amc/data.py            safe loading, cache, stratified split, subsampling
amc/features.py        feature extraction and feature-set registry
amc/store.py           feature cache (parquet)
amc/models.py          pipelines and search spaces
amc/search.py          resumable, time-budgeted random search
amc/plots.py           plot style and helpers
amc/stages/            one module per stage
notebooks/             explore_results.ipynb
tests/                 unit checks; make_synthetic.py builds fake data in the same format
```

## References for methods and data

- T. O'Shea and N. West, "Radio Machine Learning Dataset Generation with GNU Radio," Proc. GNU Radio Conf., 2016.
- A. Swami and B. M. Sadler, "Hierarchical digital modulation classification using cumulants," IEEE Trans. Commun., vol. 48, no. 3, 2000.
- E. E. Azzouz and A. K. Nandi, *Automatic Modulation Recognition of Communication Signals*, Kluwer, 1996.
- A. Abdelmutalab, K. Assaleh, and M. El-Tarhuni, "Automatic modulation classification based on high order cumulants and hierarchical polynomial classifiers," Physical Communication, vol. 21, 2016.
- F. Pedregosa et al., "Scikit-learn: Machine learning in Python," JMLR, vol. 12, 2011.
