# MCX + XGBoost Spectral Pipeline

This repository simulates optical reflectance, converts spectra into compact features, trains XGBoost models, evaluates simulation predictions, generates pixel-wise maps from 3-band TIFFs, and provides domain-shift analysis tools.

The primary orchestrator is `run.py`.

## Pipeline Overview

1. **Simulation** (`main.py`)
	 - Runs PMCX Monte Carlo transport.
	 - Extracts top-surface integrated return per wavelength.
	 - Optionally applies spectral response integration (illumination proxy, bandpass weighting, QE weighting, exposure/gain).
	 - Writes simulation artifacts.
2. **Feature Extraction** (`extract_features.py`)
	 - Accepts either 3-channel spectra or 63-channel spectra.
	 - For 63-channel spectra, reduces to 3 Gaussian-weighted channels.
	 - Applies: sanitize/clip -> L1 normalize -> `-log` -> L2 normalize.
3. **Training** (`train.py`)
	 - Loads one or more simulation folders.
	 - Trains mode-specific XGBoost model.
4. **Evaluation** (`detect.py`)
	 - Compares predictions to manifest ground truth.
5. **Mapping** (`mapping.py`)
	 - Loads 660/730/850 TIFF triplets.
	 - Applies optional camera preprocessing mode.
	 - Predicts per-pixel maps.
6. **Distribution Analysis** (`distribution_analysis.py`)
	 - Compares simulation and real distributions in raw and transformed spaces.
	 - Computes OOD metrics and saves plots.

## Supported Run Types and Modes

### Modes

- **skin**
	- Simulation: layered skin optical model.
	- Targets: `sto2`.
	- Native simulation wavelengths: 63 samples.
- **phantom**
	- Simulation: homogeneous phantom (`20 x 20 x 10` mm domain).
	- Targets: `mua`, `mus`.
	- Native simulation wavelengths: `[660, 730, 850]`.
	- `mus` wavelength scaling: 660 baseline, 730 = `1.2 * mus660`, 850 = `1.4 * mus660`.

### Simulation Output Type

- **Response enabled (default)**
	- Saved `.npy` shape: `(3,)` (response-weighted bands).
- **Response disabled (`--disable-response`)**
	- Saved `.npy` shape: native wavelength count for mode.
	- Skin: `(63,)`
	- Phantom: `(3,)`

### Mapping / Analysis Camera Mode

- `identity` (default): pass-through real spectra.
- `simulation`: applies shared camera pipeline parameters derived from response config.

## Data Contracts

### Simulation Folder Contract

Each simulation output folder contains:

- `*.npy`: one spectrum vector per sample.
- `manifest.csv`: labels/targets per filename.
- `run_metadata.json`: simulation configuration summary.

`manifest.csv` columns:

- skin mode:
	- `filename, sto2, chb, ublood, mel, pblood, w1, w2, w3, w4, w5`
- phantom mode:
	- `filename, mua, mus`

### Real Image Contract

For sample prefix `X`, required files in `skin_img` (or `--skin-dir`):

- `X_660.tif` or `X_660nm.tif`
- `X_730.tif` or `X_730nm.tif`
- `X_850.tif` or `X_850nm.tif`

All three TIFFs must be 2D grayscale and same shape.

## Environment Setup (Windows PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install numpy scipy pmcx jdata joblib scikit-learn xgboost matplotlib pillow optuna pytest
```

## Command Reference

## 1) Unified CLI: `run.py`

Usage:

```powershell
python run.py <subcommand> [options]
```

### `simulate`

Runs PMCX simulation and writes `.npy`, `manifest.csv`, and `run_metadata.json`.

```powershell
python run.py simulate [options]
```

Options:

- `--output-dir` (default `outputs/simulations/qe_and_shot`)
- `--n-samples` int (default from `SimulationConfig.n_samples`)
- `--nphoton` float (default from `SimulationConfig.nphoton`)
- `--mode` `skin|phantom` (default `skin`)
- `--disable-response` (default off)
- `--disable-qe` (default off)
- `--band-sigma-nm` float override for Gaussian band sigma (default mode preset)

Examples:

```powershell
python run.py simulate --mode skin --n-samples 50 --output-dir outputs/simulations/skin_resp
python run.py simulate --mode phantom --n-samples 100 --disable-response --output-dir outputs/simulations/phantom_raw
python run.py simulate --mode skin --band-sigma-nm 12 --disable-qe --output-dir outputs/simulations/skin_sigma12
```

### `train`

Trains model from one or more simulation folders.

```powershell
python run.py train [options]
```

Options:

- `--input-dir` one or more folders (default `outputs/simulations/qe_and_shot/`)
- `--output-model` (default `outputs/models/qe_and_shot.joblib`)
- `--n-estimators` int
- `--learning-rate` float
- `--max-depth` int
- `--min-child-weight` float
- `--test-size` float
- `--mode` `skin|phantom` (default `skin`)

Examples:

```powershell
python run.py train --mode skin --input-dir outputs/simulations/skin_resp --output-model outputs/models/skin_resp.joblib
python run.py train --mode phantom --input-dir outputs/simulations/phantom_raw --output-model outputs/models/phantom_raw.joblib
```

### `evaluate`

Evaluates model against one or more simulation folders.

```powershell
python run.py evaluate [options]
```

Options:

- `--model` (default `outputs/models/qe_and_shot.joblib`)
- `--data-folders` one or more simulation folders
- `--mode` `skin|phantom` (default `skin`)

Example:

```powershell
python run.py evaluate --mode skin --model outputs/models/skin_resp.joblib --data-folders outputs/simulations/skin_resp
```

### `all`

Runs `simulate -> train -> evaluate` in one command.

```powershell
python run.py all [options]
```

Options:

- `--n-samples` int
- `--nphoton` float
- `--sim-dir` (default `outputs/simulations/qe_and_shot`)
- `--model-path` (default `outputs/models/qe_and_shot.joblib`)
- `--mode` `skin|phantom` (default `skin`)
- `--disable-response`
- `--disable-qe`
- `--band-sigma-nm` float

Example:

```powershell
python run.py all --mode phantom --n-samples 50 --sim-dir outputs/simulations/phantom_all --model-path outputs/models/phantom_all.joblib
```

### `importance`

Defined in `run.py` but depends on `importance.py`.

If `importance.py` is not present, this subcommand is unavailable at runtime.

## 2) Mapping: `mapping.py`

Pixel-wise inference from 3 TIFF channels.

```powershell
python mapping.py [options]
```

Options:

- `--sample` (default `g03`)
- `--skin-dir` (default `skin_img`)
- `--model` (default `outputs/models/not_vary_1850_aligned.joblib`)
- `--mode` `skin|phantom` (default `skin`)
- `--output-dir` (default `outputs/maps`)
- `--batch-size` int (default `4096`)
- `--no-clip` (default off)
- `--no-show` (default off)
- `--camera-mode` `identity|simulation` (default `identity`)

Outputs:

- Always: `<sample>_valid_mask.npy`
- Skin mode:
	- `<sample>_saturation.npy`
	- `<sample>_saturation.png`
- Phantom mode:
	- `<sample>_mua.npy`, `<sample>_mua.png`
	- `<sample>_mus.npy`, `<sample>_mus.png`

Examples:

```powershell
python mapping.py --mode skin --sample g03 --model outputs/models/skin_resp.joblib --camera-mode identity --no-show
python mapping.py --mode phantom --sample drive-download-20250629 --model outputs/models/phantom_all.joblib --camera-mode simulation --no-show
```

## 3) Distribution Analysis: `distribution_analysis.py`

Compares simulation and real-image distributions and exports OOD diagnostics.

```powershell
python distribution_analysis.py [options]
```

Options:

- `--sim-dirs` one or more simulation folders (required)
- `--skin-dir` (default `skin_img`)
- `--sample` (default `g02`)
- `--output-dir` (default `outputs/distribution_analysis`)
- `--real-scatter-step` int (default `20`)
- `--domain-max-samples` int (default `100000`)
- `--seed` int (default `42`)
- `--show` (default off)
- `--mode` `skin|phantom` (response preset only; default `skin`)
- `--camera-mode` `identity|simulation` (default `identity`)

Generated artifacts include histogram/scatter plots and JSON summary metrics.

Example:

```powershell
python distribution_analysis.py --sim-dirs outputs/simulations/skin_resp --skin-dir skin_img --sample g02 --camera-mode simulation --mode skin
```

## 4) Hyperparameter Optimization: `optimize.py`

Optuna search for StO2 model hyperparameters across simulation folders.

```powershell
python optimize.py [options]
```

Options:

- `--sim-root` path (default `outputs/simulations`)
- `--exclude-folders` one or more names (default `qe_and_shot`)
- `--n-trials` int (default `200`)
- `--n-splits` int (default `5`)
- `--timeout` int seconds
- `--max-samples-per-folder` int
- `--seed` int (default `42`)
- `--study-name` (default `xgb_sto2_not_qe_and_shot`)
- `--storage-path` (default `outputs/optuna/xgb_sto2.db`)
- `--best-json` (default `outputs/optuna/best_params_not_qe_and_shot.json`)

Note: current objective expects single-target StO2 labels (skin-style target).

## 5) Direct Script Entry Points

- `python main.py`
	- Runs simulation with internal defaults.
- `python train.py`
	- Runs training with default folders/paths.
- `python detect.py`
	- Runs evaluation with internal defaults.
- `python _test.py`
	- Utility to inspect random `.npy` samples.

## What Each Stage Accepts

- `extract_features.py` supports only input shapes `(3,)` or `(63,)` per spectrum.
- Simulation folders must include both `.npy` files and `manifest.csv`.
- `run.py train` and `run.py evaluate` mode must match the folder manifest target schema.
- Mapping requires exactly 3 TIFF channels (660, 730, 850).

## Run Metadata (`run_metadata.json`)

Each simulation run writes `run_metadata.json` with key fields:

- `mode`
- `wavelengths_nm`, `wavelength_count`
- `response_enabled`, `use_qe`
- `band_centers_nm`, `band_sigma_nm`
- `exposure_scale`, `global_gain`, `band_gains`
- `output_channels`
- `n_samples_requested`, `nphoton`

Use this file to track dataset provenance and avoid mixing incompatible simulation settings.

## Compatibility and Behavior Notes

- The shared extractor remains shape-based:
	- 3 channels: direct preprocessing.
	- 63 channels: Gaussian reduction then preprocessing.
- `--disable-response` changes simulation output format in skin mode from 3-channel to 63-channel raw spectra.
- Mapping output label in skin mode is currently named `saturation` in the script.
- `run.py importance` requires `importance.py` to exist.

## Testing

Run all tests:

```powershell
python -m pytest tests -q
```

Current test suite includes response integration, response config validation, and simulation output contract tests.

## Troubleshooting

- `manifest.csv not found`:
	- Simulation folder is incomplete or wrong path.
- `No .npy files found`:
	- Folder has no simulation outputs.
- `Expected simulation spectra with 3 or 63 channels`:
	- Unsupported sample shape in folder.
- `Model output shape ... does not match mode`:
	- Model and `--mode` mismatch.
- Missing TIFF files:
	- Confirm naming with `_660`/`_660nm`, `_730`/`_730nm`, `_850`/`_850nm`.
