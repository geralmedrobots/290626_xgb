import csv
from pathlib import Path
import numpy as np
from joblib import dump
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.multioutput import MultiOutputRegressor
from xgboost import XGBRegressor
from extract_features import extract_features
from config.training import TrainingConfig
from config.simulation import SimulationMode

TRAINING_DATASET_DIRECTORY = Path("outputs/simulations/qe_corrected/")


def get_target_cols(mode: SimulationMode) -> list[str]:
    if mode == "skin":
        return ["sto2"]
    if mode == "phantom":
        return ["mua", "mus"]
    raise ValueError(f"Unsupported training mode: {mode}")


def compute_r2_per_target(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    if y_true.shape[0] < 2:
        return np.full((y_true.shape[1],), np.nan, dtype=np.float64)
    return np.atleast_1d(r2_score(y_true, y_pred, multioutput="raw_values"))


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


def load_folder_dataset(
    folder: Path, n: int | None = None, target_cols: list[str] | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Load simulation dataset from a folder with manifest.csv.

    Each .npy file must contain shape (C,) where C is the number of wavelengths.
    Ground-truth targets are read from manifest.csv.
    Returns spectra (N,C) and targets (N,1).
    """
    if not folder.exists() or not folder.is_dir():
        raise FileNotFoundError(f"Folder not found: {folder}")

    if target_cols is None:
        target_cols = get_target_cols("skin")

    manifest = load_manifest(folder, target_cols=target_cols)
    files = sorted(folder.glob("*.npy"))
    if not files:
        raise FileNotFoundError(f"No .npy files found in {folder}")

    if n is not None and n < len(files):
        files = list(np.random.choice(files, size=n, replace=False))

    images = []
    targets = []

    for f in files:
        if f.name not in manifest:
            raise ValueError(f"File {f.name} not found in manifest.csv")

        arr = np.load(f)
        if arr.ndim != 1:
            raise ValueError(
                f"Expected 1D spectrum array (C,) in {f.name}, got {arr.shape}"
            )
        if arr.shape[0] == 0:
            raise ValueError(f"Spectrum in {f.name} has zero channels")

        images.append(arr.astype(np.float32))
        targets.append(manifest[f.name])

    images_np = np.stack(images, axis=0)
    targets_np = np.stack(targets, axis=0)
    return images_np, targets_np


def train_xgb(
    images: np.ndarray,
    targets: np.ndarray,
    cfg: TrainingConfig | None = None,
    target_cols: list[str] | None = None,
):
    """
    images:  numpy array (N, C)
    targets: numpy array (N, 1)  — StO2 only
    """
    if cfg is None:
        cfg = TrainingConfig()
    if target_cols is None:
        target_cols = get_target_cols("skin")

    assert images.ndim == 2
    assert targets.ndim == 2 and targets.shape[0] == images.shape[0]

    # Build tabular feature matrix
    X = np.stack(
        [extract_features(images[i]) for i in range(images.shape[0])], axis=0
    )
    X = np.nan_to_num(X, nan=0.0, posinf=1e6, neginf=-1e6)
    y = np.nan_to_num(targets.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=cfg.test_size, random_state=cfg.random_state
    )
    base_model = XGBRegressor(
        n_estimators=cfg.n_estimators,
        learning_rate=cfg.learning_rate,
        max_depth=cfg.max_depth,
        min_child_weight=cfg.min_child_weight,
        subsample=cfg.subsample,
        colsample_bytree=cfg.colsample_bytree,
        reg_lambda=cfg.reg_lambda,
        reg_alpha=cfg.reg_alpha,
        objective=cfg.objective,
        tree_method=cfg.tree_method,
        random_state=cfg.random_state,
    )

    if len(target_cols) == 1:
        model: XGBRegressor | MultiOutputRegressor = base_model
        y_train_fit = y_train[:, 0]
        y_test_eval = y_test[:, 0:1]
    else:
        model = MultiOutputRegressor(base_model)
        y_train_fit = y_train
        y_test_eval = y_test

    model.fit(X_train, y_train_fit)

    y_pred_train = model.predict(X_train)
    y_pred_test = model.predict(X_test)

    if y_pred_train.ndim == 1:
        y_pred_train = y_pred_train[:, np.newaxis]
    if y_pred_test.ndim == 1:
        y_pred_test = y_pred_test[:, np.newaxis]

    metrics = {
        "train_mae": mean_absolute_error(y_train, y_pred_train, multioutput="raw_values"),
        "train_rmse": np.sqrt(mean_squared_error(y_train, y_pred_train, multioutput="raw_values")),
        "train_r2": compute_r2_per_target(y_train, y_pred_train),
        "test_mae": mean_absolute_error(y_test_eval, y_pred_test, multioutput="raw_values"),
        "test_rmse": np.sqrt(mean_squared_error(y_test_eval, y_pred_test, multioutput="raw_values")),
        "test_r2": compute_r2_per_target(y_test_eval, y_pred_test),
    }

    return model, (X_test, y_test_eval, y_pred_test, metrics)


def run_training(
    input_dirs: list[Path] | Path = Path("outputs/simulations/qe_corrected/"),
    output_model: Path = Path("outputs/models/qe_and_shot.joblib"),
    cfg: TrainingConfig | None = None,
    mode: SimulationMode = "skin",
):
    """Train an XGBoost model on simulation data and save to *output_model*.

    *input_dirs* can be a single Path or a list of Paths. When multiple
    folders are given their datasets are concatenated before training.
    """
    if isinstance(input_dirs, Path):
        input_dirs = [input_dirs]

    target_cols = get_target_cols(mode)

    all_images = []
    all_targets = []
    for folder in input_dirs:
        imgs, tgts = load_folder_dataset(folder, target_cols=target_cols)
        all_images.append(imgs)
        all_targets.append(tgts)
        print(f"Loaded {len(imgs)} samples from {folder}")

    images = np.concatenate(all_images, axis=0)
    targets = np.concatenate(all_targets, axis=0)

    model, (X_test, y_test, y_pred, metrics) = train_xgb(
        images,
        targets,
        cfg,
        target_cols=target_cols,
    )

    print(f"Train samples: {len(images)}, feature dim: {X_test.shape[1]}")
    print("\nTraining:")
    for idx, target_name in enumerate(target_cols):
        print(f"  {target_name} MAE:  {float(metrics['train_mae'][idx]):.4f}")
        print(f"  {target_name} RMSE: {float(metrics['train_rmse'][idx]):.4f}")
        print(f"  {target_name} R2:   {float(metrics['train_r2'][idx]):.4f}")
    print("\nTesting:")
    for idx, target_name in enumerate(target_cols):
        print(f"  {target_name} MAE:  {float(metrics['test_mae'][idx]):.4f}")
        print(f"  {target_name} RMSE: {float(metrics['test_rmse'][idx]):.4f}")
        print(f"  {target_name} R2:   {float(metrics['test_r2'][idx]):.4f}")

    output_model.parent.mkdir(parents=True, exist_ok=True)
    dump(model, output_model)
    print(f"Joblib bundle saved to {output_model}\n\n")


if __name__ == "__main__":
    run_training()
