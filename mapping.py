from __future__ import annotations

import argparse
from pathlib import Path
from typing import Literal

import matplotlib.pyplot as plt
import numpy as np
from joblib import load

from config.response import build_default_response_config
from extract_features import extract_features
from optics.camera_pipeline import apply_camera_pipeline, camera_config_from_response

try:
	from PIL import Image
except ImportError as exc:  # pragma: no cover - import-time guard
	raise ImportError(
		"Pillow is required to read TIFF images. Install it with: pip install pillow"
	) from exc


MappingMode = Literal["skin", "phantom"]


def get_target_names(mode: MappingMode) -> list[str]:
	if mode == "skin":
		return ["saturation"]
	if mode == "phantom":
		return ["mua", "mus"]
	raise ValueError(f"Unsupported mapping mode: {mode}")


def get_clip_ranges(mode: MappingMode) -> list[tuple[float, float]]:
	if mode == "skin":
		return [(0.0, 1.0)]
	if mode == "phantom":
		return [(0.0, 1.0), (1.0, 3.0)]
	raise ValueError(f"Unsupported mapping mode: {mode}")


def parse_args() -> argparse.Namespace:
	parser = argparse.ArgumentParser(
		description="Generate a pixel-wise StO2 map from 3 wavelength TIFF images"
	)
	parser.add_argument(
		"--sample",
		default="g03",
		help="Sample prefix used in file names, e.g. sample06 or g02",
	)
	parser.add_argument(
		"--skin-dir",
		default="skin_img",
		help="Directory containing wavelength TIFF files",
	)
	parser.add_argument(
		"--model",
		default="outputs/models/not_vary_1850_aligned.joblib",
		help="Path to trained XGBoost .joblib model",
	)
	parser.add_argument(
		"--mode",
		choices=["skin", "phantom"],
		default="skin",
		help="Model/output mode",
	)
	parser.add_argument(
		"--output-dir",
		default="outputs/maps",
		help="Directory where map outputs are saved",
	)
	parser.add_argument(
		"--batch-size",
		type=int,
		default=4096,
		help="Batch size for feature extraction and model inference",
	)
	parser.add_argument(
		"--no-clip",
		action="store_true",
		help="Do not clip predictions to the mode-specific target ranges",
	)
	parser.add_argument(
		"--no-show",
		action="store_true",
		help="Do not display the matplotlib saturation map window",
	)
	parser.add_argument(
		"--camera-mode",
		choices=["identity", "simulation"],
		default="identity",
		help="Camera preprocessing mode applied before feature extraction",
	)
	return parser.parse_args()


def find_wavelength_files(skin_dir: Path, sample: str) -> dict[int, Path]:
	resolved: dict[int, Path] = {}
	missing_desc: list[str] = []
	for wl in (660, 730, 850):
		candidates = [
			skin_dir / f"{sample}_{wl}.tif",
			skin_dir / f"{sample}_{wl}nm.tif",
		]
		found = next((p for p in candidates if p.exists()), None)
		if found is None:
			missing_desc.append(
				f"{sample}_{wl}.tif or {sample}_{wl}nm.tif"
			)
		else:
			resolved[wl] = found

	if missing_desc:
		raise FileNotFoundError(
			"Missing required wavelength files for sample "
			f"'{sample}' in {skin_dir}:\n"
			+ "\n".join(missing_desc)
		)

	return resolved


def load_tiff_as_float32(path: Path) -> np.ndarray:
	arr = np.asarray(Image.open(path), dtype=np.float32)
	if arr.ndim != 2:
		raise ValueError(f"Expected 2D grayscale TIFF at {path}, got shape {arr.shape}")
	return arr


def build_features(
	spectra_valid: np.ndarray,
	batch_size: int,
) -> np.ndarray:
	if batch_size <= 0:
		raise ValueError(f"batch_size must be positive, got {batch_size}")

	feature_batches: list[np.ndarray] = []
	for start in range(0, spectra_valid.shape[0], batch_size):
		stop = min(start + batch_size, spectra_valid.shape[0])
		batch = spectra_valid[start:stop]
		batch_feats = np.stack([extract_features(s) for s in batch], axis=0)
		feature_batches.append(batch_feats)
	return np.concatenate(feature_batches, axis=0)


def save_visualization(
	value_map: np.ndarray,
	valid_mask: np.ndarray,
	out_png: Path,
	title: str,
	colorbar_label: str,
	vmin: float,
	vmax: float,
	show: bool,
) -> None:
	# Show invalid pixels in black.
	vis_map = np.ma.array(value_map, mask=~valid_mask)
	cmap = plt.cm.viridis.copy()
	cmap.set_bad(color="black")

	fig, ax = plt.subplots(figsize=(8, 6), dpi=120)
	im = ax.imshow(vis_map, cmap=cmap, vmin=vmin, vmax=vmax)
	ax.set_title(title)
	ax.axis("off")
	cbar = plt.colorbar(im, ax=ax)
	cbar.set_label(colorbar_label)
	fig.tight_layout()
	fig.savefig(out_png)
	if show:
		plt.show()
	plt.close(fig)


def main() -> None:
	args = parse_args()

	skin_dir = Path(args.skin_dir)
	model_path = Path(args.model)
	out_dir = Path(args.output_dir)
	out_dir.mkdir(parents=True, exist_ok=True)

	if not skin_dir.exists() or not skin_dir.is_dir():
		raise FileNotFoundError(f"Skin image directory not found: {skin_dir}")
	if not model_path.exists():
		raise FileNotFoundError(f"Model file not found: {model_path}")

	wl_files = find_wavelength_files(skin_dir, args.sample)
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
		raise RuntimeError("No valid pixels found for mapping")

	response_cfg = build_default_response_config(mode=args.mode)
	camera_cfg = camera_config_from_response(response_cfg)
	spectra_valid = apply_camera_pipeline(
		spectra=spectra_valid,
		cfg=camera_cfg,
		mode=args.camera_mode,
	).astype(np.float32)

	features = build_features(spectra_valid, batch_size=args.batch_size)

	model = load(model_path)
	pred_valid = model.predict(features).astype(np.float32)
	if pred_valid.ndim == 1:
		pred_valid = pred_valid[:, np.newaxis]

	target_names = get_target_names(args.mode)
	clip_ranges = get_clip_ranges(args.mode)
	if pred_valid.shape[1] != len(target_names):
		raise ValueError(
			f"Model output shape {pred_valid.shape} does not match mode '{args.mode}' "
			f"with {len(target_names)} target(s)"
		)

	clipped_counts: dict[str, int] = {}
	if not args.no_clip:
		for idx, target_name in enumerate(target_names):
			pred_before = pred_valid[:, idx].copy()
			clip_min, clip_max = clip_ranges[idx]
			pred_valid[:, idx] = np.clip(pred_valid[:, idx], clip_min, clip_max)
			clipped_counts[target_name] = int(
				np.count_nonzero(pred_before != pred_valid[:, idx])
			)

	out_mask = out_dir / f"{args.sample}_valid_mask.npy"
	np.save(out_mask, valid_mask)

	valid_count = int(np.count_nonzero(valid_mask))
	total_count = int(valid_mask.size)
	valid_pct = 100.0 * valid_count / total_count

	print("Input files:")
	print(f"  660nm: {wl_files[660]}")
	print(f"  730nm: {wl_files[730]}")
	print(f"  850nm: {wl_files[850]}")
	print(f"Image shape: {h}x{w}")
	print(f"Valid pixels: {valid_count}/{total_count} ({valid_pct:.2f}%)")
	print(f"Mode: {args.mode}")
	print(f"Camera mode: {args.camera_mode}")
	print("Saved outputs:")
	print(f"  mask: {out_mask}")

	for idx, target_name in enumerate(target_names):
		value_flat = np.full((h * w,), np.nan, dtype=np.float32)
		value_flat[valid_flat] = pred_valid[:, idx]
		value_map = value_flat.reshape(h, w)

		out_map = out_dir / f"{args.sample}_{target_name}.npy"
		out_png = out_dir / f"{args.sample}_{target_name}.png"
		np.save(out_map, value_map)

		clip_min, clip_max = clip_ranges[idx]
		save_visualization(
			value_map,
			valid_mask,
			out_png,
			title=f"{target_name.upper()} Map - {args.sample}",
			colorbar_label=f"Predicted {target_name}",
			vmin=clip_min,
			vmax=clip_max,
			show=not args.no_show,
		)

		valid_vals = value_map[valid_mask]
		print(
			f"  {target_name} stats: "
			f"min={float(np.min(valid_vals)):.4f}, "
			f"max={float(np.max(valid_vals)):.4f}, "
			f"mean={float(np.mean(valid_vals)):.4f}"
		)
		if not args.no_clip:
			print(f"  {target_name} clipped: {clipped_counts.get(target_name, 0)}")
		print(f"  {target_name} map: {out_map}")
		print(f"  {target_name} png: {out_png}")


if __name__ == "__main__":
	main()

