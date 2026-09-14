import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import optuna as optuna_pkg
from optuna.samplers import TPESampler
from sklearn.model_selection import KFold, cross_val_score
from xgboost import XGBRegressor

from extract_features import extract_features
from train import load_folder_dataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Optimize XGBoost hyperparameters for StO2 using all simulation "
            "folders except excluded names"
        )
    )
    parser.add_argument(
        "--sim-root",
        type=Path,
        default=Path("outputs/simulations"),
        help="Root folder containing simulation subfolders",
    )
    parser.add_argument(
        "--exclude-folders",
        nargs="+",
        default=["qe_and_shot"],
        help="Simulation subfolder names to exclude",
    )
    parser.add_argument(
        "--n-trials",
        type=int,
        default=200,
        help="Number of Optuna trials",
    )
    parser.add_argument(
        "--n-splits",
        type=int,
        default=5,
        help="Number of CV folds",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=None,
        help="Optional Optuna timeout in seconds",
    )
    parser.add_argument(
        "--max-samples-per-folder",
        type=int,
        default=None,
        help="Optional cap on samples loaded per folder",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for CV and sampler",
    )
    parser.add_argument(
        "--study-name",
        default="xgb_sto2_not_qe_and_shot",
        help="Optuna study name",
    )
    parser.add_argument(
        "--storage-path",
        type=Path,
        default=Path("outputs/optuna/xgb_sto2.db"),
        help="SQLite path for persistent Optuna study",
    )
    parser.add_argument(
        "--best-json",
        type=Path,
        default=Path("outputs/optuna/best_params_not_qe_and_shot.json"),
        help="Path to write best-params JSON summary",
    )
    return parser.parse_args()


def discover_simulation_folders(sim_root: Path, excluded: set[str]) -> list[Path]:
    if not sim_root.exists() or not sim_root.is_dir():
        raise FileNotFoundError(f"Simulation root not found: {sim_root}")

    selected: list[Path] = []
    for child in sorted(sim_root.iterdir()):
        if not child.is_dir():
            continue
        if child.name in excluded:
            continue

        manifest_path = child / "manifest.csv"
        has_npy = any(child.glob("*.npy"))
        if manifest_path.exists() and has_npy:
            selected.append(child)

    if not selected:
        raise RuntimeError(
            "No valid simulation folders found after exclusion. "
            f"Root={sim_root}, excluded={sorted(excluded)}"
        )

    return selected


def load_combined_dataset(
    folders: list[Path],
    max_samples_per_folder: int | None,
) -> tuple[np.ndarray, np.ndarray]:
    all_images: list[np.ndarray] = []
    all_targets: list[np.ndarray] = []

    for folder in folders:
        images, targets = load_folder_dataset(folder, n=max_samples_per_folder)
        if targets.ndim != 2 or targets.shape[1] != 1:
            raise RuntimeError(
                f"Expected StO2 target shape (N,1) in {folder}, got {targets.shape}"
            )
        all_images.append(images)
        all_targets.append(targets)
        print(f"Loaded {len(images)} samples from {folder}")

    images_np = np.concatenate(all_images, axis=0)
    targets_np = np.concatenate(all_targets, axis=0)
    return images_np, targets_np


def build_feature_matrix(images: np.ndarray) -> np.ndarray:
    X = np.stack(
        [extract_features(images[i]) for i in range(images.shape[0])], axis=0
    )
    X = np.nan_to_num(X, nan=0.0, posinf=1e6, neginf=-1e6)
    return X.astype(np.float32)


def make_objective(X: np.ndarray, y: np.ndarray, n_splits: int, seed: int):
    cv = KFold(n_splits=n_splits, shuffle=True, random_state=seed)

    def objective(trial: Any) -> float:
        model = XGBRegressor(
            n_estimators=trial.suggest_int("n_estimators", 50, 1200),
            learning_rate=trial.suggest_float("learning_rate", 1e-3, 0.2, log=True),
            max_depth=trial.suggest_int("max_depth", 1, 8),
            min_child_weight=trial.suggest_float(
                "min_child_weight", 1e-2, 50.0, log=True
            ),
            subsample=trial.suggest_float("subsample", 0.5, 1.0),
            colsample_bytree=trial.suggest_float("colsample_bytree", 0.5, 1.0),
            reg_alpha=trial.suggest_float("reg_alpha", 1e-6, 50.0, log=True),
            reg_lambda=trial.suggest_float("reg_lambda", 1e-4, 200.0, log=True),
            objective="reg:squarederror",
            tree_method="hist",
            random_state=seed,
            n_jobs=1,
        )

        scores = cross_val_score(
            model,
            X,
            y,
            cv=cv,
            scoring="neg_mean_absolute_error",
            n_jobs=-1,
        )
        return float(-scores.mean())

    return objective


def save_best_summary(
    out_json: Path,
    study: Any,
    folders: list[Path],
    n_samples: int,
    n_features: int,
) -> None:
    out_json.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "best_mae": float(study.best_value),
        "best_params": study.best_params,
        "best_trial_number": int(study.best_trial.number),
        "n_trials_total": int(len(study.trials)),
        "n_samples": int(n_samples),
        "n_features": int(n_features),
        "source_folders": [str(p) for p in folders],
    }
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def main() -> None:
    args = parse_args()

    excluded = set(args.exclude_folders)
    folders = discover_simulation_folders(args.sim_root, excluded)

    print("Using simulation folders:")
    for folder in folders:
        print(f"  - {folder}")

    images, targets = load_combined_dataset(folders, args.max_samples_per_folder)
    X = build_feature_matrix(images)
    y = np.nan_to_num(targets[:, 0].astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)

    print(f"Dataset: {X.shape[0]} samples, {X.shape[1]} features")

    args.storage_path.parent.mkdir(parents=True, exist_ok=True)
    storage_url = f"sqlite:///{args.storage_path.as_posix()}"
    study = optuna_pkg.create_study(
        direction="minimize",
        study_name=args.study_name,
        storage=storage_url,
        load_if_exists=True,
        sampler=TPESampler(seed=args.seed),
    )

    objective = make_objective(X, y, n_splits=args.n_splits, seed=args.seed)
    study.optimize(objective, n_trials=args.n_trials, timeout=args.timeout)

    print("\nOptimization complete")
    print(f"Best MAE: {study.best_value:.6f}")
    print("Best parameters:")
    for key, value in study.best_params.items():
        print(f"  {key}: {value}")
    print(f"Trials in study: {len(study.trials)}")

    save_best_summary(
        out_json=args.best_json,
        study=study,
        folders=folders,
        n_samples=X.shape[0],
        n_features=X.shape[1],
    )
    print(f"Best-params JSON saved to {args.best_json}")


if __name__ == "__main__":
    main()