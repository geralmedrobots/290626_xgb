from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from config.response import build_default_response_config
from extract_features import (
    SIMULATION_WAVELENGTHS,
    extract_features,
    reduce_simulation_spectrum_to_bands,
)
from mapping import find_wavelength_files, load_tiff_as_float32
from optics.camera_pipeline import apply_camera_pipeline, camera_config_from_response
from train import load_folder_dataset

EPS = 1e-12


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compare simulation training features vs real-image pixel features "
            "under identical preprocessing"
        )
    )
    parser.add_argument(
        "--sim-dirs",
        nargs="+",
        required=True,
        help="One or more simulation folders containing .npy spectra and manifest.csv",
    )
    parser.add_argument(
        "--skin-dir",
        default="skin_img",
        help="Directory containing real wavelength TIFF images",
    )
    parser.add_argument(
        "--sample",
        default="g02",
        help="Sample prefix for real TIFF files (for example g02 or sample06)",
    )
    parser.add_argument(
        "--output-dir",
        default="outputs/distribution_analysis",
        help="Directory where plots and analysis artifacts are written",
    )
    parser.add_argument(
        "--real-scatter-step",
        type=int,
        default=20,
        help="Subsample step for real-pixel scatter plots",
    )
    parser.add_argument(
        "--domain-max-samples",
        type=int,
        default=100000,
        help="Maximum per-domain samples for domain classifier and pairwise scatter",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for sampling and reproducibility",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Display generated matplotlib windows in addition to saving",
    )
    parser.add_argument(
        "--mode",
        choices=["skin", "phantom"],
        default="skin",
        help="Response preset mode used for optional camera preprocessing",
    )
    parser.add_argument(
        "--camera-mode",
        choices=["identity", "simulation"],
        default="identity",
        help="Camera preprocessing mode applied to real spectra before features",
    )
    return parser.parse_args()


def summarize(name: str, x: np.ndarray) -> dict[str, list[float]]:
    stats = {
        "min": np.min(x, axis=0).tolist(),
        "p01": np.percentile(x, 1, axis=0).tolist(),
        "p50": np.percentile(x, 50, axis=0).tolist(),
        "p99": np.percentile(x, 99, axis=0).tolist(),
        "max": np.max(x, axis=0).tolist(),
        "mean": np.mean(x, axis=0).tolist(),
        "std": np.std(x, axis=0).tolist(),
    }

    print(f"\n{name}")
    print("min: ", np.array(stats["min"]))
    print("p01: ", np.array(stats["p01"]))
    print("p50: ", np.array(stats["p50"]))
    print("p99: ", np.array(stats["p99"]))
    print("max: ", np.array(stats["max"]))
    print("mean:", np.array(stats["mean"]))
    print("std: ", np.array(stats["std"]))
    return stats


def save_histograms(
    x_train: np.ndarray,
    x_real: np.ndarray,
    labels: list[str],
    title_prefix: str,
    out_dir: Path,
    show: bool,
) -> None:
    for i, label in enumerate(labels):
        fig, ax = plt.subplots(figsize=(6, 4), dpi=120)
        ax.hist(
            x_train[:, i],
            bins=50,
            density=True,
            histtype="step",
            label="Simulation",
        )
        ax.hist(
            x_real[:, i],
            bins=50,
            density=True,
            histtype="step",
            label="Real image",
        )
        ax.set_xlabel(label)
        ax.set_ylabel("Density")
        ax.set_title(f"{title_prefix}: {label}")
        ax.legend()
        fig.tight_layout()
        out_path = out_dir / f"{title_prefix.lower().replace(' ', '_')}_hist_f{i}.png"
        fig.savefig(out_path)
        if show:
            plt.show()
        plt.close(fig)


def save_pairwise_scatter(
    x_train: np.ndarray,
    x_real: np.ndarray,
    labels: list[str],
    title_prefix: str,
    out_dir: Path,
    real_step: int,
    show: bool,
) -> None:
    pairs = [(0, 1), (0, 2), (1, 2)]
    x_real_sub = x_real[::real_step]

    for i, j in pairs:
        fig, ax = plt.subplots(figsize=(6, 5), dpi=120)
        ax.scatter(
            x_train[:, i],
            x_train[:, j],
            s=5,
            alpha=0.3,
            label="Simulation",
        )
        ax.scatter(
            x_real_sub[:, i],
            x_real_sub[:, j],
            s=5,
            alpha=0.3,
            label="Real pixels",
        )
        ax.set_xlabel(labels[i])
        ax.set_ylabel(labels[j])
        ax.set_title(f"{title_prefix}: ({labels[i]}, {labels[j]})")
        ax.legend()
        fig.tight_layout()
        out_path = out_dir / f"{title_prefix.lower().replace(' ', '_')}_scatter_{i}_{j}.png"
        fig.savefig(out_path)
        if show:
            plt.show()
        plt.close(fig)


def build_feature_matrix(spectra: np.ndarray) -> np.ndarray:
    return np.stack([extract_features(s) for s in spectra], axis=0)


def reduce_simulation_raw_spectra(spectra: np.ndarray) -> np.ndarray:
    reduced: list[np.ndarray] = []
    for spectrum in spectra:
        if spectrum.ndim != 1:
            raise ValueError(f"Expected simulation spectrum shape (C,), got {spectrum.shape}")
        if spectrum.shape[0] == 3:
            reduced.append(spectrum.astype(np.float32))
        elif spectrum.shape[0] == SIMULATION_WAVELENGTHS.shape[0]:
            reduced.append(reduce_simulation_spectrum_to_bands(spectrum).astype(np.float32))
        else:
            raise ValueError(
                "Expected simulation spectra with 3 or 63 channels, got "
                f"{spectrum.shape[0]}"
            )
    return np.stack(reduced, axis=0)


def normalized_proportions(raw: np.ndarray) -> np.ndarray:
    denom = np.clip(raw.sum(axis=1, keepdims=True), EPS, None)
    return raw / denom


def channel_ratios_to_850(raw: np.ndarray) -> np.ndarray:
    denom = np.clip(raw[:, 2], EPS, None)
    return np.column_stack([
        raw[:, 0] / denom,
        raw[:, 1] / denom,
    ])


def load_real_raw_spectra(
    skin_dir: Path,
    sample: str,
) -> tuple[np.ndarray, np.ndarray, tuple[int, int], dict[int, Path]]:
    wl_files = find_wavelength_files(skin_dir, sample)
    img_660 = load_tiff_as_float32(wl_files[660])
    img_730 = load_tiff_as_float32(wl_files[730])
    img_850 = load_tiff_as_float32(wl_files[850])

    if not (img_660.shape == img_730.shape == img_850.shape):
        raise ValueError(
            "Input TIFF shapes do not match: "
            f"660={img_660.shape}, 730={img_730.shape}, 850={img_850.shape}"
        )

    h, w = img_660.shape
    stacked = np.stack([img_660, img_730, img_850], axis=-1)

    finite_mask = np.all(np.isfinite(stacked), axis=-1)
    positive_sum_mask = np.sum(np.clip(stacked, 0.0, None), axis=-1) > 0
    valid_mask = finite_mask & positive_sum_mask

    spectra = stacked.reshape(-1, 3)
    valid_flat = valid_mask.reshape(-1)
    spectra_valid = spectra[valid_flat]
    if spectra_valid.shape[0] == 0:
        raise RuntimeError("No valid real pixels found after masking")

    return spectra_valid.astype(np.float32), valid_mask, (h, w), wl_files


def load_simulation_raw_spectra(sim_dirs: list[Path]) -> np.ndarray:
    all_spectra: list[np.ndarray] = []
    for sim_dir in sim_dirs:
        spectra, _ = load_folder_dataset(sim_dir)
        all_spectra.append(spectra.astype(np.float32))
        print(f"Loaded {len(spectra)} simulation spectra from {sim_dir}")

    sim = np.concatenate(all_spectra, axis=0)
    if sim.ndim != 2:
        raise ValueError(f"Expected simulation spectra shape (N,C), got {sim.shape}")
    return reduce_simulation_raw_spectra(sim)


def percentile_ood(
    x_train: np.ndarray,
    x_real: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    lower = np.percentile(x_train, 0.5, axis=0)
    upper = np.percentile(x_train, 99.5, axis=0)

    inside = np.all((x_real >= lower) & (x_real <= upper), axis=1)
    inside_fraction = float(np.mean(inside))
    ood_fraction = 1.0 - inside_fraction

    print("\nPercentile support OOD (transformed space)")
    print("lower (0.5th):", lower)
    print("upper (99.5th):", upper)
    print("Real pixels inside training range:", inside_fraction)
    print("Out-of-distribution fraction:", ood_fraction)

    return lower, upper, inside, inside_fraction, ood_fraction


def nearest_neighbor_ood(
    x_train: np.ndarray,
    x_real: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float, float, float, float]:
    if x_train.shape[0] < 2:
        raise ValueError("Need at least two simulation samples for NN OOD analysis")

    scaler = StandardScaler()
    x_train_scaled = scaler.fit_transform(x_train)
    x_real_scaled = scaler.transform(x_real)

    nn = NearestNeighbors(n_neighbors=1)
    nn.fit(x_train_scaled)
    distances, _ = nn.kneighbors(x_real_scaled)
    distances = distances[:, 0]

    median_distance = float(np.median(distances))
    p95_distance = float(np.percentile(distances, 95))

    print("\nNearest-neighbor distances (real -> simulation)")
    print("Median nearest distance:", median_distance)
    print("95th percentile distance:", p95_distance)

    nn_train = NearestNeighbors(n_neighbors=2)
    nn_train.fit(x_train_scaled)
    train_distances, _ = nn_train.kneighbors(x_train_scaled)
    train_reference = train_distances[:, 1]

    threshold = float(np.percentile(train_reference, 99))
    real_ood = distances > threshold
    ood_fraction = float(np.mean(real_ood))

    print("Threshold from train self-distance (99th):", threshold)
    print("OOD pixel fraction:", ood_fraction)

    return distances, real_ood, threshold, ood_fraction, median_distance, p95_distance


def domain_classifier_auc(
    x_train: np.ndarray,
    x_real: np.ndarray,
    max_samples: int,
    seed: int,
) -> tuple[float, float, int]:
    rng = np.random.default_rng(seed)
    n = min(len(x_train), len(x_real), max_samples)
    if n < 10:
        raise ValueError(
            "Not enough samples for stable domain classifier AUC. "
            f"Need at least 10 per class, got {n}."
        )

    sim_idx = rng.choice(len(x_train), n, replace=False)
    real_idx = rng.choice(len(x_real), n, replace=False)

    x_domain = np.vstack([x_train[sim_idx], x_real[real_idx]])
    y_domain = np.concatenate([np.zeros(n), np.ones(n)])

    classifier = RandomForestClassifier(
        n_estimators=200,
        max_depth=4,
        random_state=seed,
        n_jobs=-1,
    )

    n_splits = min(5, n)
    if n_splits < 2:
        raise ValueError("Need at least 2 folds for StratifiedKFold")

    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    auc = cross_val_score(
        classifier,
        x_domain,
        y_domain,
        scoring="roc_auc",
        cv=cv,
        n_jobs=-1,
    )
    auc_mean = float(np.mean(auc))
    auc_std = float(np.std(auc))
    print(f"\nDomain classifier AUC: {auc_mean:.4f} +/- {auc_std:.4f}")
    if auc_mean < 0.6:
        print("Interpretation: near-overlapping domains")
    elif auc_mean < 0.85:
        print("Interpretation: noticeable domain shift")
    else:
        print("Interpretation: strong domain shift")

    return auc_mean, auc_std, int(n)


def main() -> None:
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    sim_dirs = [Path(p) for p in args.sim_dirs]
    for sim_dir in sim_dirs:
        if not sim_dir.exists() or not sim_dir.is_dir():
            raise FileNotFoundError(f"Simulation directory not found: {sim_dir}")

    skin_dir = Path(args.skin_dir)
    if not skin_dir.exists() or not skin_dir.is_dir():
        raise FileNotFoundError(f"Skin image directory not found: {skin_dir}")

    if args.real_scatter_step <= 0:
        raise ValueError("--real-scatter-step must be positive")
    if args.domain_max_samples <= 0:
        raise ValueError("--domain-max-samples must be positive")

    print("=" * 60)
    print("Distribution analysis: simulation vs real")
    print("=" * 60)
    print("Simulation folders:")
    for sdir in sim_dirs:
        print(f"  - {sdir}")
    print(f"Real sample: {args.sample}")
    print(f"Camera mode: {args.camera_mode}")

    x_train_raw = load_simulation_raw_spectra(sim_dirs)
    x_real_raw, valid_mask, (h, w), wl_files = load_real_raw_spectra(
        skin_dir, args.sample
    )
    response_cfg = build_default_response_config(mode=args.mode)
    camera_cfg = camera_config_from_response(response_cfg)
    x_real_raw = apply_camera_pipeline(
        spectra=x_real_raw,
        cfg=camera_cfg,
        mode=args.camera_mode,
    ).astype(np.float32)

    print("\nReal image files:")
    print(f"  660nm: {wl_files[660]}")
    print(f"  730nm: {wl_files[730]}")
    print(f"  850nm: {wl_files[850]}")
    print(f"Image shape: {h}x{w}")
    print(
        f"Valid real pixels: {int(np.count_nonzero(valid_mask))}/{int(valid_mask.size)} "
        f"({100.0 * np.count_nonzero(valid_mask) / valid_mask.size:.2f}%)"
    )
    print(f"Simulation matrix: {x_train_raw.shape}")
    print(f"Real matrix: {x_real_raw.shape}")

    x_train = build_feature_matrix(x_train_raw)
    x_real = build_feature_matrix(x_real_raw)
    p_sim = normalized_proportions(x_train_raw)
    p_real = normalized_proportions(x_real_raw)
    ratios_sim = channel_ratios_to_850(x_train_raw)
    ratios_real = channel_ratios_to_850(x_real_raw)

    raw_labels = ["R660 raw", "R730 raw", "R850 raw"]
    feat_labels = ["660 feature", "730 feature", "850 feature"]
    proportion_labels = ["P660", "P730", "P850"]
    ratio_labels = ["R660/R850", "R730/R850"]

    stats = {
        "raw": {
            "simulation": summarize("Simulation raw reflectance", x_train_raw),
            "real": summarize("Real pixels raw reflectance", x_real_raw),
        },
        "post_calibration": {
            "proportions": {
                "simulation": summarize("Simulation proportions (R/sum)", p_sim),
                "real": summarize("Real proportions (R/sum)", p_real),
            },
            "ratios_to_850": {
                "simulation": summarize(
                    "Simulation ratios (R660/R850, R730/R850)", ratios_sim
                ),
                "real": summarize("Real ratios (R660/R850, R730/R850)", ratios_real),
            },
        },
        "transformed": {
            "simulation": summarize("Simulation transformed features", x_train),
            "real": summarize("Real pixels transformed features", x_real),
        },
    }

    save_histograms(
        x_train_raw,
        x_real_raw,
        labels=raw_labels,
        title_prefix="Raw Reflectance",
        out_dir=out_dir,
        show=args.show,
    )
    save_histograms(
        x_train,
        x_real,
        labels=feat_labels,
        title_prefix="Transformed Features",
        out_dir=out_dir,
        show=args.show,
    )
    save_histograms(
        p_sim,
        p_real,
        labels=proportion_labels,
        title_prefix="Proportion Features",
        out_dir=out_dir,
        show=args.show,
    )
    save_histograms(
        ratios_sim,
        ratios_real,
        labels=ratio_labels,
        title_prefix="Channel Ratios",
        out_dir=out_dir,
        show=args.show,
    )
    save_pairwise_scatter(
        x_train_raw,
        x_real_raw,
        labels=raw_labels,
        title_prefix="Raw Reflectance",
        out_dir=out_dir,
        real_step=args.real_scatter_step,
        show=args.show,
    )
    save_pairwise_scatter(
        x_train,
        x_real,
        labels=feat_labels,
        title_prefix="Transformed Features",
        out_dir=out_dir,
        real_step=args.real_scatter_step,
        show=args.show,
    )

    lower, upper, inside, inside_fraction, percentile_ood_fraction = percentile_ood(
        x_train, x_real
    )
    percentile_ood_map = np.ones((h * w,), dtype=bool)
    valid_flat = valid_mask.reshape(-1)
    percentile_ood_map[valid_flat] = ~inside
    percentile_ood_map = percentile_ood_map.reshape(h, w)

    (
        distances,
        real_ood,
        distance_threshold,
        distance_ood_fraction,
        median_distance,
        p95_distance,
    ) = nearest_neighbor_ood(x_train, x_real)
    distance_map = np.full((h * w,), np.nan, dtype=np.float32)
    distance_map[valid_flat] = distances.astype(np.float32)
    distance_map = distance_map.reshape(h, w)
    nn_ood_map = np.ones((h * w,), dtype=bool)
    nn_ood_map[valid_flat] = real_ood
    nn_ood_map = nn_ood_map.reshape(h, w)

    auc_mean, auc_std, n_domain = domain_classifier_auc(
        x_train,
        x_real,
        max_samples=args.domain_max_samples,
        seed=args.seed,
    )

    np.save(out_dir / f"{args.sample}_valid_mask.npy", valid_mask)
    np.save(out_dir / f"{args.sample}_percentile_ood_map.npy", percentile_ood_map)
    np.save(out_dir / f"{args.sample}_nn_distance_map.npy", distance_map)
    np.save(out_dir / f"{args.sample}_nn_ood_map.npy", nn_ood_map)

    summary = {
        "sample": args.sample,
        "sim_dirs": [str(p) for p in sim_dirs],
        "image_shape": [h, w],
        "valid_pixels": int(np.count_nonzero(valid_mask)),
        "total_pixels": int(valid_mask.size),
        "stats": stats,
        "percentile_support": {
            "lower_0p5": lower.tolist(),
            "upper_99p5": upper.tolist(),
            "inside_fraction": inside_fraction,
            "ood_fraction": percentile_ood_fraction,
        },
        "nearest_neighbor": {
            "median_distance": median_distance,
            "p95_distance": p95_distance,
            "threshold_99p_train_ref": distance_threshold,
            "ood_fraction": distance_ood_fraction,
        },
        "domain_classifier": {
            "auc_mean": auc_mean,
            "auc_std": auc_std,
            "samples_per_domain": n_domain,
        },
    }

    summary_path = out_dir / f"{args.sample}_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\nSaved outputs:")
    print(f"  Summary JSON: {summary_path}")
    print(f"  Valid mask: {out_dir / f'{args.sample}_valid_mask.npy'}")
    print(f"  Percentile OOD map: {out_dir / f'{args.sample}_percentile_ood_map.npy'}")
    print(f"  NN distance map: {out_dir / f'{args.sample}_nn_distance_map.npy'}")
    print(f"  NN OOD map: {out_dir / f'{args.sample}_nn_ood_map.npy'}")
    print(f"  Plot directory: {out_dir}")


if __name__ == "__main__":
    main()
