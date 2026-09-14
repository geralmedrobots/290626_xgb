import csv
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from joblib import load
import xgboost as xgb
from extract_features import extract_features
from config.sampling import SamplingConfig
from config.simulation import SimulationMode


def get_target_cols(mode: SimulationMode) -> list[str]:
    if mode == "skin":
        return ["sto2"]
    if mode == "phantom":
        return ["mua", "mus"]
    raise ValueError(f"Unsupported evaluation mode: {mode}")

DEFAULT_MODEL = Path("outputs/models/qe_and_shot.joblib")

DEFAULT_FOLDERS = (
    Path("outputs/simulations/qe_corrected"),
    Path("outputs/simulations/shot_noise"),
)


def load_images(input_path: Path) -> np.ndarray:
    """Load spectrum array with shape (N, C). Accepts .npy file.

    If a single measurement arrives as (C,), we add the batch axis to make
    (N=1, C).
    """
    if not input_path.exists():
        raise FileNotFoundError(f"Input not found: {input_path}")
    if input_path.suffix.lower() != ".npy":
        raise ValueError("Only .npy inputs are supported")
    arr = np.load(input_path)

    if arr.ndim == 1:
        # (C,) -> (1, C)
        arr = arr[np.newaxis, ...]
    elif arr.ndim == 2:
        pass
    else:
        raise ValueError(f"Expected shape (C,) or (N,C), got {arr.shape}")

    if arr.shape[1] == 0:
        raise ValueError("Input spectrum has zero channels")

    return arr.astype(np.float32)


def predict_sto2_chb_blood(
    images: np.ndarray, model_path: Path = DEFAULT_MODEL
) -> np.ndarray:
    """Return predictions with shape (N, T)."""
    model: xgb.XGBRegressor = load(model_path)
    X = np.stack([extract_features(img) for img in images], axis=0)
    X = np.nan_to_num(X, nan=0.0, posinf=1e6, neginf=-1e6)
    preds = model.predict(X)
    if preds.ndim == 1:
        return preds[:, np.newaxis]
    return preds


def load_manifest(folder: Path, target_cols: list[str]) -> dict[str, np.ndarray]:
    """Read manifest.csv and return a dict mapping filename -> target array (1,)."""
    manifest_path = folder / "manifest.csv"
    if not manifest_path.exists():
        raise FileNotFoundError(f"manifest.csv not found in {folder}")
    lookup: dict[str, np.ndarray] = {}
    with open(manifest_path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            targets = np.array([float(row[c]) for c in target_cols], dtype=np.float32)
            lookup[row["filename"]] = targets
    return lookup


def run_evaluate(
    model_path: Path = DEFAULT_MODEL,
    data_folders: tuple[Path, ...] | list[Path] = DEFAULT_FOLDERS,
    mode: SimulationMode = "skin",
):
    """Evaluate a trained model on one or more simulation folders."""
    errors = []
    target_cols = get_target_cols(mode)

    vars = SamplingConfig().bounds

    for folder in data_folders:
        manifest = load_manifest(folder, target_cols=target_cols)
        files = sorted(folder.glob("*.npy"))

        reals = []
        preds = []
        fnames = []
        print(f"Using model: {model_path.name}")
        print(f"Evaluating {len(files)} files in {folder}...\n")
        for f in files:
            if f.name not in manifest:
                continue
            images = load_images(f)
            pred = predict_sto2_chb_blood(images, model_path)[0]
            real = manifest[f.name]
            err = pred - real
            reals.append(real)
            preds.append(pred)
            fnames.append(f.name)

            print(f"File: {f.name}")
            for idx, target_name in enumerate(target_cols):
                print(f"  {target_name} actual:      {real[idx]:.4f}")
                print(f"  {target_name} prediction:  {pred[idx]:.4f}")
                print(f"  {target_name} error:       {err[idx]:.4f}")
            print("")

        reals = np.stack(reals, axis=0)
        preds = np.stack(preds, axis=0)
        # Sort by ground-truth StO2 (ascending) and align predictions/file names
        sort_idx = np.argsort(reals[:, 0])
        reals = reals[sort_idx]
        preds = preds[sort_idx]
        fnames = [fnames[i] for i in sort_idx]
        residuals = preds - reals  # signed difference
        abs_residuals = np.abs(residuals)  # shape (N, 1)
        mean_abs_error = abs_residuals.mean(axis=0)  # shape (1,)
        mean_abs_per_sample = abs_residuals.mean(axis=1)  # shape (N,)
        root_mean_square_error = np.sqrt((residuals**2).mean(axis=0))
        smape = np.mean(
            2 * np.abs(residuals) / (np.abs(reals) + np.abs(preds) + 1e-12), axis=0
        )
        errors.append([folder, mean_abs_error, root_mean_square_error, smape])

        idx_mean = mean_abs_per_sample.argmax()

        for idx, target_name in enumerate(target_cols):
            print(f"MAE ({target_name}):")
            print(mean_abs_error[idx])
            print("")
            print(f"RMSE ({target_name}):")
            print(root_mean_square_error[idx])
            print("")
            print(f"SMAPE ({target_name}):")
            print(smape[idx])
            print("")
            if mode == "skin" and target_name == "sto2":
                print(f"RRMAE ({target_name}):")
                print(mean_abs_error[idx] / (vars[0, 1] - vars[0, 0]))
                print("")

            idx_target = abs_residuals[:, idx].argmax()
            print(
                f"Max {target_name} abs error: {abs_residuals[idx_target, idx]}  file={fnames[idx_target]}  real={reals[idx_target, idx]}  pred={preds[idx_target, idx]}"
            )
        print(
            f"Worst avg abs error: {mean_abs_per_sample[idx_mean]}  file={fnames[idx_mean]}  real={reals[idx_mean,0]}  pred={preds[idx_mean,0]}  residual={residuals[idx_mean,0]}"
        )
        print("\n\n")

    # plot_mae(mae_per_model)
    if len(errors) > 1:
        print("\n\nSummary of errors across folders:")
        base_mae = errors[0][1]
        base_smape = errors[0][3]
        eps = 1e-12  # avoid division by zero when baseline is zero
        for idx, e in enumerate(errors):
            folder, mae, rmse, smape = e
            print("")
            print(f"Folder: {folder}")
            for target_idx, target_name in enumerate(target_cols):
                print(f"  MAE  ({target_name}): {mae[target_idx]:.4f}")
                print(f"  RMSE ({target_name}): {rmse[target_idx]:.4f}")
                print(f"  SMAPE({target_name}): {smape[target_idx]:.4f}")
                if mode == "skin" and target_name == "sto2":
                    print(
                        f"  Range relative error ({target_name}): {mae[target_idx]/(vars[0,1]-vars[0,0]+eps):.2%}"
                    )
                if idx > 0:
                    inc_target = mae[target_idx] / (base_mae[target_idx] + eps)
                    smape_inc_target = smape[target_idx] - base_smape[target_idx]
                    print(f"  MAE increase vs first ({target_name}): {inc_target:.2f}x")
                    print(f"  SMAPE absolute increase vs first ({target_name}): {smape_inc_target:.4f}")
            print("")


# def plot_mae(mae_per_model: dict):
#     """Plot absolute MAE per target vs training sample count using stored MAEs."""

#     ordered = sorted(mae_per_model.items(), key=lambda kv: int(kv[0].split("_")[-1].split(".")[0]))
#     if not ordered:
#         print("No MAE data to plot.")
#         return

#     sample_counts = [int(name.split("_")[-1].split(".")[0]) for name, _ in ordered]
#     mae_mat = np.stack([mae for _, mae in ordered], axis=0)

#     labels = ["StO2", "cHb", "blood", "mel", "p", "w1", "w2", "w3", "w4", "w5"]

#     plt.figure(figsize=(10, 6))
#     for i, label in enumerate(labels):
#         plt.plot(sample_counts, mae_mat[:, i], label=label)

#     plt.xticks(sample_counts, sample_counts)
#     plt.xlabel("Number of training samples")
#     plt.ylabel("MAE")
#     plt.legend()
#     plt.tight_layout()
#     plt.show()

# # cHb MAE per real-value bin (100 to 200 in steps of 5)
# bin_edges = np.arange(70, 200 + 5, 5)  # 70.00-200.00 inclusive, no 205 bin
# bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
# chb_real = reals[:, 1]
# chb_abs_err = abs_residuals[:, 1]
# # right=True assigns value==1.0 to the last bin
# bin_idx = np.digitize(chb_real, bin_edges, right=True) - 1
# mae_per_bin = []
# for b in range(len(bin_edges) - 1):
#     mask = bin_idx == b
#     if mask.any():
#         mae_per_bin.append(chb_abs_err[mask].mean())
#     else:
#         mae_per_bin.append(0.0)

# plt.figure(figsize=(9, 4))
# plt.bar(bin_centers, mae_per_bin, width=5, align="center", edgecolor="black")
# plt.title("cHb MAE by real-value bins")
# plt.xlabel("Real cHb (bin centers, width=5)")
# plt.ylabel("MAE (cHb)")
# plt.xticks(bin_edges)
# plt.tight_layout()
# plt.show()


if __name__ == "__main__":
    run_evaluate()
