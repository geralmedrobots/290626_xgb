from dataclasses import dataclass, field
from typing import Literal

import numpy as np

from config.response import ResponseConfig

CameraMode = Literal["identity", "simulation"]


@dataclass
class CameraPipelineConfig:
    exposure_scale: float = 1.0
    global_gain: float = 1.0
    band_gains: list[float] = field(default_factory=lambda: [1.0, 1.0, 1.0])
    offset: float = 0.0
    clip_min: float = 0.0
    clip_max: float | None = None

    def validate(self) -> None:
        if self.exposure_scale <= 0:
            raise ValueError("exposure_scale must be positive")
        if self.global_gain <= 0:
            raise ValueError("global_gain must be positive")
        if len(self.band_gains) != 3:
            raise ValueError("band_gains must contain exactly 3 values")
        if self.clip_max is not None and self.clip_max < self.clip_min:
            raise ValueError("clip_max must be >= clip_min")


def camera_config_from_response(response_cfg: ResponseConfig) -> CameraPipelineConfig:
    cfg = CameraPipelineConfig(
        exposure_scale=float(response_cfg.exposure_scale),
        global_gain=float(response_cfg.global_gain),
        band_gains=[float(x) for x in response_cfg.band_gains],
    )
    cfg.validate()
    return cfg


def apply_camera_pipeline(
    spectra: np.ndarray,
    cfg: CameraPipelineConfig,
    mode: CameraMode = "identity",
) -> np.ndarray:
    """Apply shared camera-domain transform to spectra shaped (..., 3)."""
    arr = np.asarray(spectra, dtype=np.float64)
    if arr.shape[-1] != 3:
        raise ValueError(f"Expected last dimension to be 3 channels, got {arr.shape}")

    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    arr = np.clip(arr, 0.0, None)

    if mode == "identity":
        return arr
    if mode != "simulation":
        raise ValueError(f"Unsupported camera mode: {mode}")

    cfg.validate()
    gain = float(cfg.exposure_scale) * float(cfg.global_gain)
    gain_vec = gain * np.asarray(cfg.band_gains, dtype=np.float64)
    out = arr * gain_vec + float(cfg.offset)
    clip_max = cfg.clip_max
    if clip_max is None:
        out = np.clip(out, cfg.clip_min, None)
    else:
        out = np.clip(out, cfg.clip_min, clip_max)

    return out